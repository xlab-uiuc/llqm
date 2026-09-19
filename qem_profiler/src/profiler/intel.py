"""
Components for profiling Intel hardware

Two collectors live here:

  * IntelPcmCollector runs 'pcm' for core/socket metrics (IPC, cache misses,
    energy, ...).  pcm itself reports no memory bandwidth on client CPUs.
  * IntelMemBandwidthCollector reports DRAM read/write bandwidth entirely
    through perf on client CPUs (Core, Core Ultra) and on Xeon (both the
    free-running and the classic per-channel iMC PMU variants); it only
    falls back to 'pcm-memory' when neither PMU variant is exposed.
"""

import glob
import logging
import os
import shutil
import subprocess
import threading
import time

from pathlib import Path

from .utils import perf_binary, resolve_tool_binary
from .base import BaseProfiler

logger = logging.getLogger(__name__)


class _CsvTail:
    """
    Incrementally reads the complete lines appended to a file.

    The pcm tools append one row per interval for the whole run (~90 MB/hour
    for pcm), so re-reading the entire file every tick would get steadily
    more expensive and perturb the workload being profiled.
    """

    def __init__(self, path: Path):
        self._path = path
        self._fh = None
        self._partial = ""

    def read_new_lines(self) -> list[str]:
        if self._fh is None:
            try:
                self._fh = open(self._path, errors="replace")
            except FileNotFoundError:
                return []
        chunk = self._fh.read()
        if not chunk:
            return []
        lines = (self._partial + chunk).split("\n")
        # The last element is an unfinished line ("" after a trailing newline).
        self._partial = lines.pop()
        return [ln.rstrip("\r") for ln in lines if ln.strip()]

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def _remove_stale(path: Path):
    """Delete a raw CSV left behind by an earlier run so we don't tail old rows."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


class IntelPcmCollector(BaseProfiler):
    """
    Runs Intel 'pcm' in CSV mode.  pcm writes its own CSV file; we tail it
    and expose the most recent row via get().

    pcm reports its own IPC (system-wide, from the core PMCs) alongside the
    uncore metrics, which is kept here as 'pcm_ipc'.  It is an independent
    cross-check of PerfStatCollector's PID-scoped 'perf_ipc', not a replacement:
    pcm cannot scope to a process, so the two disagree whenever the machine is
    doing anything besides the profiled workload.

    Install: https://github.com/intel/pcm  (package: intel-pcm or pcm)
    Typical path: /usr/local/bin/pcm  or  /opt/pcm/bin/pcm
    """

    _PCM_KEEP_KEYWORDS = (
        "IPC", "Exec", "L3", "DRAM", "MEM", "PCIe", "Bandwidth", "Read", "Write"
    )

    # How long start() waits for pcm's CSV header.  pcm only writes the header
    # together with its first sample, after programming the PMU.  The profile
    # CSV fixes its columns from the first row, so any PCM column unknown at
    # that point would be dropped for the whole run.
    _HEADER_TIMEOUT_S = 15.0

    # pcm binary locations seen in the wild; the package installs to sbin on
    # Debian/Ubuntu, to /usr/local when built from source.
    _PCM_CANDIDATES = [
        "/usr/sbin/pcm",
        "/usr/local/sbin/pcm",
        "/usr/local/bin/pcm",
        "/opt/pcm/bin/pcm",
    ]

    def __init__(self, interval_s: float, output_dir: str = "."):
        self._interval_s = interval_s
        self._output_dir = Path(output_dir)
        self._csv_path = self._output_dir / "_pcm_raw.csv"
        self._log_path = self._output_dir / "_pcm.log"
        self._lock = threading.Lock()
        self._latest: dict = {}
        self._headers: list[str] = []
        self._headers_ready = threading.Event()
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._log = None
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        # pcm has no --version flag and starts a measurement if invoked bare, so
        # accept any executable file rather than probing it.  The install path
        # differs by distro (sbin on Debian/Ubuntu, /usr/local from source), so
        # search rather than hard-code one.
        pcm_path = resolve_tool_binary(
            "pcm",
            env_var="QEM_PCM_BIN",
            candidates=self._PCM_CANDIDATES,
            probe_args=(),
        )
        if pcm_path is None:
            logger.warning("  [!] pcm (Intel PCM) not found — Intel core/socket metrics and pcm_ipc disabled.")
            logger.warning("      Install: https://github.com/intel/pcm")
            return False

        logger.debug(f"Using pcm binary: {pcm_path}")

        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        _remove_stale(self._csv_path)

        cmd = [
            pcm_path,
            str(self._interval_s),
            f"-csv={self._csv_path}",
        ]
        try:
            # Keep pcm's output in a log rather than DEVNULL: it explains its own
            # refusals ("PMU is occupied by other application", MSR access,
            # unsupported uncore), and those messages are the only way to tell a
            # fixable failure from an unsupported machine.
            self._output_dir.mkdir(parents=True, exist_ok=True)
            self._log = open(self._log_path, "w")
            self._proc = subprocess.Popen(
                cmd,
                stdout=self._log,
                stderr=subprocess.STDOUT,
            )
        except (FileNotFoundError, PermissionError, OSError) as e:
            logger.warning(f"  [!] Failed to start pcm: {e}")
            return False

        time.sleep(1.5)
        if self._proc.poll() is not None:
            log = self._read_log()
            if any(s in log.lower() for s in ("occupied", "is in use")):
                # pcm falls back to programming the PMU directly when the kernel
                # rejects its events (common on hybrid client parts), and then
                # collides with perf, which already holds the core PMCs.  perf
                # wins on purpose: it is the only per-process IPC source, while
                # pcm's IPC is a system-wide cross-check.  So this is a
                # degradation, not a failure, and pcm_ipc is simply absent.
                # load_defaults() keeps use_pcm_core off by default to avoid
                # reaching here at all; this is the net for when it is enabled.
                logger.warning(
                    "  [!] pcm could not claim the PMU — it is held by perf, which cannot "
                    "share counters with pcm's direct-PMU fallback on this CPU.\n"
                    "      perf_ipc and Intel memory bandwidth are unaffected. Only pcm's "
                    "core/socket columns are lost; drop use_perf for that run to get them."
                )
            else:
                logger.warning(
                    f"  [!] pcm exited unexpectedly (may need sudo) — "
                    f"see {self._log_path}.{self._format_tail(log)}"
                )
            return False

        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

        if not self._headers_ready.wait(timeout=self._HEADER_TIMEOUT_S):
            logger.warning(
                f"  [!] pcm wrote no CSV header within {self._HEADER_TIMEOUT_S:.0f}s "
                "— PCM columns will be missing from this profile."
            )
        return True

    def _read_log(self) -> str:
        """pcm's captured output, used to tell its failure modes apart."""
        if self._log is not None:
            self._log.flush()
        try:
            return self._log_path.read_text(errors="replace")
        except OSError:
            return ""

    @staticmethod
    def _format_tail(log: str, lines: int = 4) -> str:
        """The last few log lines, indented for inlining into a warning."""
        tail = [ln.strip() for ln in log.splitlines() if ln.strip()][-lines:]
        return ("\n      " + "\n      ".join(tail)) if tail else ""

    def _reader(self):
        tail = _CsvTail(self._csv_path)
        header_rows: list[list[str]] = []
        delim = ","
        while not self._stop_event.wait(max(0.1, self._interval_s * 0.5)):
            for line in tail.read_new_lines():
                # PCM emits two header rows (group names, then metric names)
                # before the data rows.
                if len(header_rows) < 2:
                    if not header_rows:
                        delim = ";" if ";" in line else ","
                    header_rows.append([c.strip() for c in line.split(delim)])
                    if len(header_rows) == 2:
                        # Combine the two header rows into "<group>_<metric>" names
                        self._headers = [
                            f"{a}_{b}" if b else a
                            for a, b in zip(*header_rows)
                        ]
                        self._headers_ready.set()
                    continue

                row = {}
                for h, v in zip(self._headers, line.split(delim)):
                    if not h:
                        continue
                    try:
                        row[h] = float(v.strip())
                    except ValueError:
                        row[h] = v.strip()
                with self._lock:
                    self._latest = row
        tail.close()

    def get(self) -> dict:
        with self._lock:
            latest = self._latest

        # Emit every kept header, even before the first data row arrives, so
        # the profile CSV includes the PCM columns from row 1.
        out = {
            f"pcm_{h}": latest.get(h)
            for h in self._headers
            if h and any(kw.lower() in h.lower() for kw in self._PCM_KEEP_KEYWORDS)
        }

        # pcm_ipc is chosen by column NAME rather than by value, for the same
        # reason: picking it from the values would leave the key missing until
        # the first sample landed, and the profile CSV would then drop it for the
        # whole run.  Selecting by name also keeps the alias pinned to one column
        # for the entire run instead of drifting between rows.
        ipc_key = self._canonical_ipc_key(out)
        if ipc_key is not None:
            out["pcm_ipc"] = out[ipc_key]
        return out

    @staticmethod
    def _canonical_ipc_key(row: dict) -> str | None:
        """
        Picks the column holding pcm's system-wide IPC.

        pcm's column names are version- and topology-dependent
        ('System_IPC', 'Socket0_IPC', ...), and it also emits 'PhysIPC' /
        'PhysIPC%', which are per-physical-core figures rather than IPC.  Match
        on the trailing name segment so only true IPC columns qualify, and
        prefer the widest scope available.

        Args:
            row (dict): Already-prefixed pcm columns.

        Returns:
            str | None: The chosen key, or None if pcm reported no IPC column.
        """
        candidates = [
            k for k in row
            if k.rsplit("_", 1)[-1].lower() == "ipc" and k != "pcm_ipc"
        ]
        if not candidates:
            return None

        for key in candidates:
            if "system" in key.lower():
                return key
        # pcm emits per-core columns too ('Core0 (Socket 0)_IPC'), which name
        # their socket, so socket-level matching has to exclude them explicitly.
        for key in candidates:
            low = key.lower()
            if "socket" in low and "core" not in low:
                return key
        return candidates[0]

    def stop(self) -> bool:
        self._stop_event.set()
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._log is not None:
            self._log.close()
        _remove_stale(self._csv_path)

        return True


class IntelMemBandwidthCollector(BaseProfiler):
    """
    Reports system-wide DRAM read/write bandwidth (MB/s) on Intel CPUs.

    The backend is picked in start(), trying perf variants in this order
    before falling back to pcm-memory:

      * perf (free-running)  Client CPUs (Core, Core Ultra) and newer server
                    parts expose the integrated memory controller's
                    free-running 'data_read' / 'data_write' counters as
                    uncore_imc_free_running_<n>.  perf scales them to MiB.
                    There is one PMU instance per memory controller, and
                    their counts are summed.  Needs root or
                    perf_event_paranoid <= 0.
      * perf (classic)      Older Xeon parts (Broadwell, Haswell, Skylake-SP,
                    ...) have no free-running iMC PMU but do expose the
                    classic per-channel iMC PMUs (uncore_imc_<n>) with
                    'cas_count_read' / 'cas_count_write' counters, which perf
                    also scales to MiB and are summed the same way. Needs
                    root or perf_event_paranoid <= 0.
      * pcm-memory  Used only when neither iMC PMU variant above is exposed.
                    pcm-memory reads the server iMC uncore counters and
                    reports per-socket 'Mem Read (MB/s)' / 'Mem Write (MB/s)',
                    which are summed across sockets.  Needs root.

    Like the AMD uProf and Grace SCF collectors this is an uncore measurement,
    so it is system-wide and cannot be scoped to a PID.
    """

    PREFIX = "intel_mem_"

    # (glob, {perf event name -> output key}), tried in order. The
    # free-running PMU is preferred where present; the classic per-channel
    # PMU is the fallback perf path on older Xeon parts.
    _IMC_PERF_VARIANTS = [
        (
            "/sys/bus/event_source/devices/uncore_imc_free_running_*",
            {"data_read": "rd", "data_write": "wr"},
        ),
        (
            "/sys/bus/event_source/devices/uncore_imc_[0-9]*",
            {"cas_count_read": "rd", "cas_count_write": "wr"},
        ),
    ]

    _MIB_TO_MB = 1.048576

    # pcm-memory per-socket column name -> output key
    _PCM_MEMORY_COLS = {"Mem Read (MB/s)": "rd", "Mem Write (MB/s)": "wr"}

    def __init__(self, interval_s: float, output_dir: str = "."):
        self._interval_s = interval_s
        self._output_dir = Path(output_dir)
        self._csv_path = self._output_dir / "_pcm_memory_raw.csv"
        self._log_path = self._output_dir / "_pcm_memory.log"
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._instances: list[str] = []
        self._perf_events: dict[str, str] = {}
        self._proc: subprocess.Popen | None = None
        self._log = None
        self._thread: threading.Thread | None = None

        # Pre-populate so the CSV schema includes these columns from row 1.
        self._latest: dict = self._row(None, None)

    @classmethod
    def _row(cls, rd: float | None, wr: float | None) -> dict:
        total = round(rd + wr, 1) if rd is not None and wr is not None else None
        return {
            cls.PREFIX + "rd_mbs":    rd,
            cls.PREFIX + "wr_mbs":    wr,
            cls.PREFIX + "total_mbs": total,
        }

    @classmethod
    def _discover_imc_instances(cls) -> tuple[list[str], dict[str, str]]:
        """
        Finds the iMC PMU instances to read memory bandwidth from, trying
        each entry in _IMC_PERF_VARIANTS in order and returning the first
        one with matching instances, along with its perf event name -> output
        key mapping. Returns ([], {}) if neither PMU variant is present.
        """
        for pattern, events in cls._IMC_PERF_VARIANTS:
            instances = sorted(
                os.path.basename(p)
                for p in glob.glob(pattern)
                if all(os.path.exists(f"{p}/events/{ev}") for ev in events)
            )
            if instances:
                return instances, events
        return [], {}

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> bool:
        self._instances, self._perf_events = self._discover_imc_instances()
        if self._instances:
            return self._start_perf()

        pcm_memory = shutil.which("pcm-memory") or shutil.which("/usr/local/sbin/pcm-memory")
        if pcm_memory is not None:
            return self._start_pcm_memory(pcm_memory)

        logger.warning(
            "  [!] No iMC free-running PMU and no pcm-memory found — Intel memory bandwidth disabled."
        )
        return False

    def _start_perf(self) -> bool:
        interval_ms = max(10, int(self._interval_s * 1000))
        events = ",".join(
            f"{inst}/{ev}/" for inst in self._instances for ev in self._perf_events
        )
        # Resolve perf the same way PerfStatCollector does: a bare 'perf' on
        # Debian/Ubuntu is a wrapper that exits non-zero when the matching
        # linux-tools-<release> package is missing, so PATH alone is not enough.
        perf_bin = perf_binary()
        if perf_bin is None:
            logger.warning("  [!] perf not found — Intel memory bandwidth disabled.")
            return False

        cmd = [
            perf_bin, "stat",
            "-I", str(interval_ms),
            "-a",
            "-x", ",",
            "-e", events,
            "sleep", "infinity",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except FileNotFoundError:
            logger.warning("  [!] perf not found — Intel memory bandwidth disabled.")
            return False

        # Give perf a moment to fail on permissions.
        time.sleep(0.5)
        if self._proc.poll() is not None:
            logger.warning(
                "  [!] perf (iMC) exited early; system-wide counters need root or "
                f"perf_event_paranoid <= 0:\n{self._proc.stderr.read()[:300]}"
            )
            return False

        self._thread = threading.Thread(target=self._perf_reader, daemon=True)
        self._thread.start()
        return True

    def _start_pcm_memory(self, pcm_memory: str) -> bool:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        _remove_stale(self._csv_path)

        # '-nc'     : per-socket totals only, no per-channel columns
        # '-silent' : no banner in the log
        cmd = [
            pcm_memory,
            str(self._interval_s),
            "-nc",
            "-silent",
            f"-csv={self._csv_path}",
        ]
        try:
            self._log = open(self._log_path, "w")
            self._proc = subprocess.Popen(
                cmd,
                stdout=self._log,
                stderr=subprocess.STDOUT,
            )
        except (FileNotFoundError, PermissionError) as e:
            logger.warning(f"  [!] Failed to start pcm-memory: {e}")
            return False

        time.sleep(1.5)
        if self._proc.poll() is not None:
            logger.warning(
                f"  [!] pcm-memory exited immediately (needs root) — see {self._log_path}."
            )
            return False

        self._thread = threading.Thread(target=self._pcm_memory_reader, daemon=True)
        self._thread.start()
        return True

    # -- reading -----------------------------------------------------------

    def _store(self, rd: float | None, wr: float | None):
        row = self._row(
            round(rd, 1) if rd is not None else None,
            round(wr, 1) if wr is not None else None,
        )
        with self._lock:
            self._latest = row

    def _perf_reader(self):
        # 'perf stat -x,' interval lines look like
        #   "1.000995402,3163.97,MiB,uncore_imc_free_running_0/data_read/,..."
        # (or "uncore_imc_0/cas_count_read/,..." for the classic PMU variant).
        # Every interval prints one line per (instance, event), including
        # '<not counted>' ones, so the interval is complete after that many.
        expected = len(self._instances) * len(self._perf_events)
        pending: dict[str, float] = {}
        seen = 0
        prev_ts = 0.0
        for line in self._proc.stderr:
            parts = line.strip().split(",")
            if len(parts) < 4 or parts[3].count("/") < 2:
                continue
            event = parts[3].split("/")[1]
            if event not in self._perf_events:
                continue

            try:
                key = self._perf_events[event]
                pending[key] = pending.get(key, 0.0) + float(parts[1])
            except ValueError:
                pass
            seen += 1

            if seen == expected:
                try:
                    ts = float(parts[0])
                except ValueError:
                    ts = prev_ts + self._interval_s
                interval_s = ts - prev_ts
                if interval_s > 0:
                    self._store(*(
                        pending[k] * self._MIB_TO_MB / interval_s if k in pending else None
                        for k in ("rd", "wr")
                    ))
                prev_ts, pending, seen = ts, {}, 0

    def _pcm_memory_reader(self):
        # pcm-memory writes two header rows ("SKT<n>" group names, then metric
        # names) followed by one data row per interval.  Only the per-socket
        # columns are used so that no system-level total is double counted.
        tail = _CsvTail(self._csv_path)
        header_rows: list[list[str]] = []
        cols: list[tuple[int, str]] = []
        while not self._stop_event.wait(max(0.1, self._interval_s * 0.5)):
            for line in tail.read_new_lines():
                cells = [c.strip() for c in line.split(",")]
                if len(header_rows) < 2:
                    header_rows.append(cells)
                    if len(header_rows) == 2:
                        groups, names = header_rows
                        cols = [
                            (i, self._PCM_MEMORY_COLS[name])
                            for i, (group, name) in enumerate(zip(groups, names))
                            if group.startswith("SKT") and name in self._PCM_MEMORY_COLS
                        ]
                        if not cols:
                            logger.warning(
                                f"  [!] pcm-memory CSV has no per-socket Mem Read/Write columns — see {self._csv_path}."
                            )
                    continue

                sums: dict[str, float] = {}
                for i, key in cols:
                    try:
                        sums[key] = sums.get(key, 0.0) + float(cells[i])
                    except (IndexError, ValueError):
                        pass
                self._store(sums.get("rd"), sums.get("wr"))
        tail.close()

    # -- output ------------------------------------------------------------

    def get(self) -> dict:
        with self._lock:
            return dict(self._latest)

    def stop(self) -> bool:
        self._stop_event.set()
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._log is not None:
            self._log.close()
        _remove_stale(self._csv_path)
        return True
