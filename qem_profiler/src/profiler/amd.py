"""
Components for profiling AMD hardware.

Memory bandwidth on AMD comes from the Data Fabric (DF) / Unified Memory
Controller uncore counters, which are *not* exposed through the per-core PMCs
that perf scopes to a PID.  AMD ships a dedicated PCM-style tool, AMDuProfPcm,
that reads those counters and reports system-wide memory bandwidth.

This collector therefore mirrors IntelPcmCollector rather than the core-event
PerfStatCollector:

  * It is system-wide (per-socket / per-channel), NOT per-process.  Like the
    Grace SCF collector, that is an inherent property of the uncore counters.
  * Per-process core events (IPC, cache misses, ...) are left to perf, which
    reads the core PMCs.  perf (core PMCs) and AMDuProfPcm (DF counters) live
    in different counter domains, so they can run concurrently without
    contending for the limited per-core counter registers.

Install: https://www.amd.com/en/developer/uprof.html
"""

import threading
import time

from pathlib import Path

from .utils import cmd_exists
from .base import BaseProfiler


class AmdUProfCollector(BaseProfiler):
    """
    Runs AMDuProfPcm with the 'memory' metric group and exposes the most recent
    interval's memory-bandwidth figures via get().

    AMDuProfPcm samples the Data Fabric counters at a fixed interval and writes
    one CSV row per interval.  We launch it once writing to a CSV, then tail
    that file for the latest row (same strategy as IntelPcmCollector).  A small
    supervisor in the reader thread relaunches the tool if it exits (e.g. when
    its '-d' duration expires), so the collector survives arbitrarily long runs.

    Note: reading DF counters requires elevated privileges; AMDuProfPcm
    typically needs to be run as root.  The exact metric-group and column names
    vary across uProf versions and Zen generations, so column extraction here
    is keyword-based (see _BW_KEYWORDS) rather than hard-coded.
    """

    PREFIX = "uprof_"

    # Substrings (case-insensitive) that mark a CSV column as a memory-bandwidth
    # value.  AMDuProfPcm's 'memory' group emits per-channel/per-socket read and
    # write bandwidth plus a total; names differ by version, so we match loosely.
    _BW_KEYWORDS = ("mem", "bw", "bandwidth", "dram")

    # A column is only kept if it ALSO looks like a bandwidth number and not,
    # say, a timestamp or core id.  These are the unit hints AMDuProfPcm uses.
    _UNIT_HINTS = ("gb/s", "mb/s", "bw")

    def __init__(self, interval_s: float, output_dir: str = "."):
        self._interval_s = max(1.0, float(interval_s))
        self._output_dir = Path(output_dir)
        self._csv_path = self._output_dir / "_uprof_pcm_raw.csv"
        self._log_path = self._output_dir / "_uprof_pcm.log"
        self._lock = threading.Lock()
        self._latest: dict = {}
        self._headers: list[str] = []
        self._stop_event = threading.Event()
        self._proc = None
        self._log = None
        self._thread: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> bool:
        if not cmd_exists("AMDuProfPcm", "-h"):
            print("  [!] AMDuProfPcm (AMD uProf) not found — AMD memory bandwidth disabled.")
            print("      Install: https://www.amd.com/en/developer/uprof.html")
            return False

        self._output_dir.mkdir(parents=True, exist_ok=True)
        if not self._launch():
            return False

        # Give the tool a moment to fail (e.g. MSR access, unsupported counters).
        time.sleep(1.5)
        if self._proc is not None and self._proc.poll() is not None:
            print(f"  [!] AMDuProfPcm exited immediately — see {self._log_path} for the error.")
            return False

        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return True

    def _launch(self) -> bool:
        """(Re)spawn AMDuProfPcm writing interval rows to our CSV."""
        import subprocess

        # '-m memory'  : Data Fabric memory-bandwidth metric group
        # '-a'         : collect from all cores (required for DF/memory metrics)
        # '-A system'  : aggregate to a single system-wide bandwidth row
        # '-I <ms>'    : reporting interval (defaults to 1000ms otherwise)
        # '-d <sec>'   : run duration; set huge so one launch covers most runs.
        #                The supervisor relaunches if it ever exits.
        # '-o <file>'  : CSV output
        #
        # Uses the default '-X' perf backend, which reads the amd_df (Data
        # Fabric) counters via the kernel.  This requires the 'amd_uncore'
        # module to be loaded and a kernel that exposes amd_df for this CPU;
        # otherwise AMDuProfPcm errors with "kernel ... does not support amd_df
        # counters" (see _uprof_pcm.log).  The MSR backend (--msr, root) is the
        # fallback for kernels lacking that support.
        interval_ms = max(100, int(self._interval_s * 1000))
        cmd = [
            "AMDuProfPcm",
            "-m", "memory",
            "-a",
            "-A", "system",
            "-I", str(interval_ms),
            "-d", "31536000",        # effectively "until terminated"
            "-o", str(self._csv_path),
        ]
        try:
            # Keep stderr/stdout in a log so launch failures are diagnosable
            # instead of vanishing into DEVNULL.  Close any prior handle first
            # (the supervisor may relaunch).
            if self._log is not None:
                self._log.close()
            self._log = open(self._log_path, "w")
            self._proc = subprocess.Popen(
                cmd,
                stdout=self._log,
                stderr=subprocess.STDOUT,
            )
            return True
        except FileNotFoundError:
            print("  [!] AMDuProfPcm not found — AMD memory bandwidth disabled.")
            return False

    # -- reading -----------------------------------------------------------

    def _reader(self):
        while not self._stop_event.is_set():
            self._stop_event.wait(self._interval_s * 0.8)
            if self._stop_event.is_set():
                break

            # Supervisor: relaunch if AMDuProfPcm died (e.g. -d expired).
            if self._proc is None or self._proc.poll() is not None:
                self._launch()
                continue

            self._scrape_latest()

    def _scrape_latest(self):
        """Parse the newest data row of the CSV into _latest (numeric only)."""
        try:
            lines = self._csv_path.read_text(errors="replace").splitlines()
        except FileNotFoundError:
            return
        if not lines:
            return

        # AMDuProfPcm prepends profile metadata before the table, so locate the
        # header dynamically: the first delimited line that names a BW column.
        delim = ";" if any(";" in ln for ln in lines[:20]) else ","
        if not self._headers:
            for ln in lines:
                cells = [c.strip() for c in ln.split(delim)]
                if len(cells) > 1 and any(self._is_bw_col(c) for c in cells):
                    self._headers = cells
                    break
        if not self._headers:
            return

        # Walk from the end for the last line whose field count matches the
        # header and that parses as data.
        ncols = len(self._headers)
        for ln in reversed(lines):
            parts = [c.strip() for c in ln.split(delim)]
            if len(parts) != ncols or parts == self._headers:
                continue
            row: dict = {}
            for h, v in zip(self._headers, parts):
                if not h:
                    continue
                try:
                    row[h] = float(v)
                except ValueError:
                    row[h] = v
            # Only accept a row that produced at least one numeric value.
            if any(isinstance(v, float) for v in row.values()):
                with self._lock:
                    self._latest = row
                return

    @classmethod
    def _is_bw_col(cls, name: str) -> bool:
        low = name.lower()
        return any(k in low for k in cls._BW_KEYWORDS) and any(
            u in low for u in cls._UNIT_HINTS
        )

    # -- output ------------------------------------------------------------

    def get(self) -> dict:
        with self._lock:
            latest = dict(self._latest)

        out: dict = {}
        total = 0.0
        have_total = False
        for key, val in latest.items():
            if not (self._is_bw_col(key) and isinstance(val, float)):
                continue
            out[self.PREFIX + self._slug(key)] = round(val, 3)
            # Sum read+write per-channel/socket columns into a system total,
            # but never double-count a pre-aggregated "total" column.
            if "total" not in key.lower():
                total += val
                have_total = True

        # Prefer an explicit total column if the tool reports one.
        for key, val in latest.items():
            low = key.lower()
            if "total" in low and self._is_bw_col(key) and isinstance(val, float):
                out[self.PREFIX + "mem_total"] = round(val, 3)
                break
        else:
            if have_total:
                out[self.PREFIX + "mem_total"] = round(total, 3)

        return out

    @staticmethod
    def _slug(name: str) -> str:
        """Normalize a CSV column name into a clean metric key."""
        s = name.lower()
        for ch in " /()%":
            s = s.replace(ch, "_")
        return "_".join(filter(None, s.split("_")))

    def stop(self) -> bool:
        self._stop_event.set()
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
        if self._log is not None:
            self._log.close()
        if self._csv_path.exists():
            try:
                self._csv_path.unlink()
            except OSError:
                pass
        return True
