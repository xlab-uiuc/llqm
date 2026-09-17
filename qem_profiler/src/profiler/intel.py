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

from .utils import cmd_exists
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

    def __init__(self, interval_s: float, output_dir: str = "."):
        self._interval_s = interval_s
        self._csv_path = Path(output_dir) / "_pcm_raw.csv"
        self._lock = threading.Lock()
        self._latest: dict = {}
        self._headers: list[str] = []
        self._headers_ready = threading.Event()
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        # Check if pcm command exists without running it
        pcm_path = "/usr/local/sbin/pcm"
        if not cmd_exists(pcm_path):
            logger.warning("  [!] pcm (Intel PCM) not found — Intel uncore metrics disabled.")
            logger.warning("      Install: https://github.com/intel/pcm")
            return False

        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        _remove_stale(self._csv_path)

        cmd = [
            pcm_path,
            str(self._interval_s),
            f"-csv={self._csv_path}",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (FileNotFoundError, PermissionError) as e:
            logger.warning(f"  [!] Failed to start pcm: {e}")
            return False

        time.sleep(1.5)
        if self._proc.poll() is not None:
            logger.warning("  [!] pcm exited unexpectedly (may need sudo).")
            return False

        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

        if not self._headers_ready.wait(timeout=self._HEADER_TIMEOUT_S):
            logger.warning(
                f"  [!] pcm wrote no CSV header within {self._HEADER_TIMEOUT_S:.0f}s "
                "— PCM columns will be missing from this profile."
            )
        return True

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
        return {
            f"pcm_{h}": latest.get(h)
            for h in self._headers
            if h and any(kw.lower() in h.lower() for kw in self._PCM_KEEP_KEYWORDS)
        }

    def stop(self) -> bool:
        self._stop_event.set()
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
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
        cmd = [
            "perf", "stat",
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
