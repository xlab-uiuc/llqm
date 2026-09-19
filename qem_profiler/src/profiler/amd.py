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
  * Per-process core events (cache misses, ...) are left to perf, which reads
    the core PMCs.  perf (core PMCs) and AMDuProfPcm's memory group (DF
    counters) live in different counter domains, so they can run concurrently
    without contending for the limited per-core counter registers.

IPC is the exception, and is collected from both tools on purpose: uProf's 'ipc'
metric group (IPC, CPI, utilization, effective frequency) does read core PMCs,
so it is redundant with perf_ipc.  It is kept anyway because it is a
name-independent cross-check — uProf asks for the counters by metric, while perf
needs model-specific event names that have already proven fragile across Zen
generations (see the EPYC casing split in PerfStatCollector).  The cost is two
more core PMCs under multiplexing; pass collect_ipc=False to a construct that
needs perf's counters undisturbed.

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

    # Slugified column names emitted by the 'ipc' metric group.  Matched exactly
    # rather than by substring, so 'IPC' is not confused with a derived column
    # that merely mentions it.
    _IPC_COLUMNS = {
        "ipc": "ipc",
        "cpi": "cpi",
        "utilization": "utilization_pct",
        "eff_freq": "eff_freq",
        "cef": "eff_freq",
    }

    def __init__(self, interval_s: float, output_dir: str = ".", collect_ipc: bool = True):
        self._interval_s = max(1.0, float(interval_s))
        self._output_dir = Path(output_dir)
        self._csv_path = self._output_dir / "_uprof_pcm_raw.csv"
        self._log_path = self._output_dir / "_uprof_pcm.log"
        self._collect_ipc = collect_ipc
        # Metric groups to request.  'ipc' is uProf's default group; 'memory' is
        # the Data Fabric bandwidth group.  If a launch asking for both fails,
        # _launch() retries with memory alone so a uProf build or kernel that
        # rejects the combination still yields bandwidth.
        self._metric_groups = ["ipc", "memory"] if collect_ipc else ["memory"]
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
            # An immediate exit may be down to the metric-group combination
            # rather than privileges, so drop the optional 'ipc' group and retry
            # once before giving up on bandwidth too.
            if len(self._metric_groups) > 1:
                print(
                    f"  [!] AMDuProfPcm rejected metric groups "
                    f"'{','.join(self._metric_groups)}' — retrying with 'memory' only "
                    f"(uprof_ipc unavailable; see {self._log_path})."
                )
                self._metric_groups = ["memory"]
                self._collect_ipc = False
                if not self._launch():
                    return False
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

        # '-m ipc,memory' : core-PMC IPC/CPI group plus the Data Fabric
        #                memory-bandwidth group ('ipc' dropped by the caller or
        #                by start()'s retry if the combination is rejected)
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
            "-m", ",".join(self._metric_groups),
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
        # header dynamically: a delimited line naming a column we care about.
        # With more than one metric group requested, uProf may lay the groups out
        # as separate tables with different widths, so every distinct header gets
        # its own newest row and the results are merged.
        delim = ";" if any(";" in ln for ln in lines[:20]) else ","
        tables = self._find_tables(lines, delim)
        if not tables:
            return

        # Retained for debugging; the widest header is the most informative.
        self._headers = max(tables, key=lambda t: len(t[0]))[0]

        row: dict = {}
        for headers, segments in tables:
            parsed = self._newest_row(lines, headers, segments, delim)
            if parsed:
                row.update(parsed)

        if row:
            with self._lock:
                self._latest = row

    @classmethod
    def _find_tables(
        cls, lines: list[str], delim: str
    ) -> list[tuple[list[str], list[tuple[int, int]]]]:
        """
        Locates each table in the CSV by its header line.

        Args:
            lines (list[str]): Whole file, split into lines.
            delim (str): Field delimiter in use.

        Returns:
            list: One (headers, segments) pair per distinct header, where
            segments are the (start, end) line ranges holding that table's rows.
            A header repeated per interval yields several segments rather than
            several tables.
        """
        marks: list[tuple[int, list[str]]] = []
        for i, ln in enumerate(lines):
            cells = [c.strip() for c in ln.split(delim)]
            if len(cells) > 1 and any(cls._is_kept_col(c) for c in cells):
                marks.append((i, cells))

        tables: dict[tuple[str, ...], list[tuple[int, int]]] = {}
        order: list[tuple[str, ...]] = []
        for pos, (idx, cells) in enumerate(marks):
            end = marks[pos + 1][0] if pos + 1 < len(marks) else len(lines)
            key = tuple(cells)
            if key not in tables:
                tables[key] = []
                order.append(key)
            tables[key].append((idx + 1, end))

        return [(list(key), tables[key]) for key in order]

    @staticmethod
    def _newest_row(
        lines: list[str],
        headers: list[str],
        segments: list[tuple[int, int]],
        delim: str,
    ) -> dict:
        """
        Returns the last parseable data row belonging to one table.

        Search is bounded to that table's own line ranges, walked newest-first,
        so a second metric group's rows are never mistaken for this one's even
        when the two tables happen to have the same width.

        Args:
            lines (list[str]): Whole file, split into lines.
            headers (list[str]): This table's column names.
            segments (list[tuple[int, int]]): Its (start, end) line ranges.
            delim (str): Field delimiter in use.

        Returns:
            dict: Column name to value, or {} if no row parsed.
        """
        ncols = len(headers)
        for start, end in reversed(segments):
            for ln in reversed(lines[start:end]):
                parts = [c.strip() for c in ln.split(delim)]
                if len(parts) != ncols or parts == headers:
                    continue
                row: dict = {}
                for h, v in zip(headers, parts):
                    if not h:
                        continue
                    try:
                        row[h] = float(v)
                    except ValueError:
                        row[h] = v
                # Only accept a row that produced at least one numeric value.
                if any(isinstance(v, float) for v in row.values()):
                    return row
        return {}

    @classmethod
    def _is_kept_col(cls, name: str) -> bool:
        """True for any column this collector reports, and so for any column
        whose presence marks a line as a table header."""
        return cls._is_bw_col(name) or cls._is_ipc_col(name)

    @classmethod
    def _is_bw_col(cls, name: str) -> bool:
        low = name.lower()
        return any(k in low for k in cls._BW_KEYWORDS) and any(
            u in low for u in cls._UNIT_HINTS
        )

    @classmethod
    def _is_ipc_col(cls, name: str) -> bool:
        """True for the 'ipc' metric group's columns, matched on the exact
        slugified name so unrelated columns mentioning them are not swept in."""
        return cls._slug(name) in cls._IPC_COLUMNS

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

        # 'ipc' metric group: IPC/CPI plus the utilization and effective
        # frequency that make an IPC figure interpretable (a high IPC on an idle,
        # downclocked core means something different from one under load).
        # Column names vary by uProf version, so map them to fixed keys.
        for key, val in latest.items():
            canonical = self._IPC_COLUMNS.get(self._slug(key))
            if canonical is None or not isinstance(val, float):
                continue
            out[self.PREFIX + canonical] = round(val, 4)

        return out

    @staticmethod
    def _slug(name: str) -> str:
        """Normalize a CSV column name into a clean metric key."""
        s = name.lower()
        for ch in " /()%-":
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
