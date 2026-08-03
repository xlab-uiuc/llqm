"""
Profiler that integrates NVIDIA Nsight Systems (nsys) for deep GPU
profiling of CUDA-heavy workflows.

Unlike nvidia-smi/dmon, Nsight Systems produces a post-hoc trace report
rather than streaming per-interval samples. The collector therefore:

  * spawns 'nsys profile' in the background at start()
  * exposes a small 'active' status via get() during the run, so the
    per-interval CSV schema stays stable
  * on stop(), gracefully terminates nsys (SIGINT — the documented way
    to flush an in-progress report) and runs 'nsys stats' to produce
    summary CSVs in the output directory
  * after stop(), get() returns aggregate metrics (top kernel time,
    total memcpy bytes, …) parsed from those summary CSVs
"""

import csv
import os
import signal
import subprocess
import threading
import time

from pathlib import Path

from .utils import cmd_exists
from .base import BaseProfiler


class NsightSystemsCollector(BaseProfiler):
    """
    Wraps NVIDIA Nsight Systems ('nsys') for system-wide GPU/CUDA tracing.

    Args:
        interval_s: sampling interval in seconds; controls GPU metrics
            sampling frequency given to nsys.
        output_dir: directory where the .nsys-rep trace and the post-stop
            summary CSVs are written.
        pid: optional PID to attach to. If None, GPU hardware metrics are
            sampled system-wide against a 'sleep infinity' victim.
        report_name: basename (no extension) for the .nsys-rep report and
            the stats CSV prefix.
        trace: comma-separated list of nsys trace domains.
        gpu_metrics: enable '--gpu-metrics-devices=all' sampling.
        stats_reports: which 'nsys stats' reports to generate on stop.
        export_sqlite: also export the report to .sqlite so downstream
            tooling can query the trace database directly.
        cuda_memory_usage: enable CUDA memory-usage tracking (helps the
            Nsight Systems GUI render memory timelines).
        cuda_graph_trace: granularity for CUDA graph tracing ('node',
            'graph', or '' to disable).

    Requires nsys on PATH (Nsight Systems CLI). System-wide tracing may
    require elevated privileges depending on the kernel/driver config.

    The .nsys-rep file written to output_dir is the artifact loaded by
    the Nsight Systems frontend ('nsys-ui'). It is kept after stop().
    """

    PREFIX = "nsight_"

    _DEFAULT_TRACE = "cuda,nvtx,osrt,cublas,cudnn"
    # No default stats reports: in the system-wide config the launched
    # target is 'sleep', which never makes CUDA calls — so the CUDA-API
    # and kernel summaries would always be empty. Callers that launch
    # the workload under nsys can pass their own report list.
    _DEFAULT_STATS_REPORTS: tuple[str, ...] = ()

    def __init__(
        self,
        interval_s: float,
        output_dir: str = ".",
        pid: int | None = None,
        report_name: str = "nsight_trace",
        trace: str = _DEFAULT_TRACE,
        gpu_metrics: bool = True,
        stats_reports: tuple[str, ...] = _DEFAULT_STATS_REPORTS,
        export_sqlite: bool = False,
        cuda_memory_usage: bool = True,
        cuda_graph_trace: str = "node",
    ):
        self._interval_s       = max(1, int(interval_s))
        self._output_dir       = Path(output_dir)
        self._pid              = pid
        self._report_name      = report_name
        self._trace            = trace
        self._gpu_metrics      = gpu_metrics
        self._stats            = stats_reports
        self._export_sqlite    = export_sqlite
        self._cuda_memory      = cuda_memory_usage
        self._cuda_graph_trace = cuda_graph_trace

        self._report_path  = self._output_dir / f"{report_name}.nsys-rep"
        self._sqlite_path  = self._output_dir / f"{report_name}.sqlite"
        self._stats_prefix = self._output_dir / f"{report_name}_stats"
        self._stderr_log   = self._output_dir / f"{report_name}.nsys.log"

        self._proc: subprocess.Popen | None = None
        self._stderr_fh = None

        self._lock = threading.Lock()
        self._latest: dict = {
            f"{self.PREFIX}active": 0,
            f"{self.PREFIX}report_path": None,
        }

    # ── lifecycle ────────────────────────────────────────────────────────

    def start(self) -> bool:
        if not cmd_exists("nsys", "--version"):
            print("  [!] nsys (Nsight Systems) not found — Nsight metrics disabled.")
            print("      Install: https://developer.nvidia.com/nsight-systems")
            return False

        self._output_dir.mkdir(parents=True, exist_ok=True)

        if self._pid is not None:
            print(
                "  [!] Nsight Systems cannot attach to an existing PID — "
                "'nsys profile' must launch its target.\n"
                "      Capturing system-wide GPU hardware metrics instead. "
                "To trace CUDA API/kernels for a specific process,\n"
                "      launch the workload via 'nsys profile <cmd>' directly."
            )

        cmd = [
            "nsys", "profile",
            "--trace", self._trace,
            "--sample", "cpu",
            "--output", str(self._report_path),
            "--force-overwrite", "true",
        ]
        if self._cuda_memory:
            cmd += ["--cuda-memory-usage", "true"]
        if self._cuda_graph_trace:
            cmd += ["--cuda-graph-trace", self._cuda_graph_trace]
        if self._export_sqlite:
            cmd += ["--export", "sqlite"]
        if self._gpu_metrics:
            cmd += [
                "--gpu-metrics-devices", "all",
                "--gpu-metrics-frequency", str(max(10, int(1000 / self._interval_s))),
            ]
        # nsys profile takes the target application as positional args.
        # We use 'sleep infinity' as a passive victim and rely on
        # --gpu-metrics-devices to capture system-wide GPU activity.
        cmd += ["sleep", "infinity"]

        # Open a real log file for nsys's stderr. Two reasons:
        #  (a) anything nsys says after start-up — flag rejections, GPU
        #      metric warnings, finalize errors — is preserved for the
        #      user instead of being eaten by an unread pipe.
        #  (b) avoids the classic deadlock where nsys blocks writing to
        #      a full PIPE that nobody is draining.
        self._stderr_fh = open(self._stderr_log, "w")

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_fh,
                text=True,
                # Put nsys in its own session/process group so terminal
                # signals (Ctrl+C) don't co-signal it, and so we can send
                # one signal to the whole group at stop().
                start_new_session=True,
            )
        except FileNotFoundError:
            self._close_stderr()
            return False

        # Give nsys a moment to fail on permissions / unsupported flags.
        time.sleep(1.0)
        if self._proc.poll() is not None:
            err = self._read_stderr_log()
            if "permission" in err.lower() or "privileg" in err.lower():
                print(
                    "  [!] nsys requires elevated privileges for GPU metrics.\n"
                    "      Try running as root or grant CAP_SYS_ADMIN."
                )
            else:
                print(f"  [!] nsys exited early (see {self._stderr_log}):\n{err[:600]}")
            self._close_stderr()
            return False

        with self._lock:
            self._latest[f"{self.PREFIX}active"]      = 1
            self._latest[f"{self.PREFIX}report_path"] = str(self._report_path)

        return True

    def stop(self) -> bool:
        if self._proc is not None:
            # SIGINT to the whole process group: hits both nsys and its
            # 'sleep' child. sleep dies (default SIGINT handler), nsys
            # detects target exit and finalizes its .nsys-rep cleanly.
            try:
                pgid = os.getpgid(self._proc.pid)
                os.killpg(pgid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                # Finalization can be slow on large traces.
                self._proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                print("  [!] nsys did not finalize within 120s — escalating.")
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()

        self._close_stderr()

        with self._lock:
            self._latest[f"{self.PREFIX}active"] = 0

        # Run nsys stats to extract summary CSVs from the trace
        # (skipped when no reports are configured).
        if self._report_path.exists():
            if self._stats:
                self._run_stats()
                self._load_aggregates()
            self._announce_artifacts()
        else:
            print("  [!] Nsight Systems report was not produced.")
            err_tail = self._read_stderr_log(tail=2000)
            if err_tail.strip():
                print(f"      nsys stderr ({self._stderr_log}):")
                for line in err_tail.splitlines()[-30:]:
                    print(f"        {line}")
            else:
                print(f"      (no stderr captured at {self._stderr_log})")

        return True

    def _close_stderr(self):
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except OSError:
                pass
            self._stderr_fh = None

    def _read_stderr_log(self, tail: int | None = None) -> str:
        try:
            data = self._stderr_log.read_text(errors="replace")
        except OSError:
            return ""
        if tail is not None and len(data) > tail:
            return data[-tail:]
        return data

    def _announce_artifacts(self):
        print(f"  [+] Nsight report : {self._report_path} (open in nsys-ui)")
        if self._export_sqlite and self._sqlite_path.exists():
            print(f"  [+] Nsight sqlite : {self._sqlite_path}")
        for report in self._stats:
            csv_path = self._find_stats_csv(report)
            if csv_path is not None:
                print(f"  [+] Nsight stats  : {csv_path}")

    # ── stats post-processing ────────────────────────────────────────────

    def _run_stats(self):
        cmd = [
            "nsys", "stats",
            "--report", ",".join(self._stats),
            "--format", "csv",
            "--output", str(self._stats_prefix),
            str(self._report_path),
        ]
        try:
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    def _load_aggregates(self):
        """Parse summary CSVs and populate self._latest with aggregates."""
        agg: dict = {}

        kern_csv = self._find_stats_csv("cuda_gpu_kern_sum")
        if kern_csv is not None:
            top_kernel, total_ns = self._summarize_kernels(kern_csv)
            if top_kernel is not None:
                agg[f"{self.PREFIX}top_kernel"]      = top_kernel
                agg[f"{self.PREFIX}top_kernel_ns"]   = total_ns
            agg[f"{self.PREFIX}gpu_kernel_total_ns"] = (
                self._sum_column(kern_csv, "Total Time (ns)")
            )

        memtime_csv = self._find_stats_csv("cuda_gpu_mem_time_sum")
        if memtime_csv is not None:
            agg[f"{self.PREFIX}gpu_memcpy_total_ns"] = (
                self._sum_column(memtime_csv, "Total Time (ns)")
            )

        memsize_csv = self._find_stats_csv("cuda_gpu_mem_size_sum")
        if memsize_csv is not None:
            agg[f"{self.PREFIX}gpu_memcpy_total_mb"] = (
                self._sum_column(memsize_csv, "Total (MB)")
            )

        api_csv = self._find_stats_csv("cuda_api_sum")
        if api_csv is not None:
            agg[f"{self.PREFIX}cuda_api_total_ns"] = (
                self._sum_column(api_csv, "Total Time (ns)")
            )

        with self._lock:
            self._latest.update(agg)

    def _find_stats_csv(self, report: str) -> Path | None:
        # nsys stats writes files like '<prefix>_<report>.csv'.
        candidate = self._stats_prefix.with_name(
            f"{self._stats_prefix.name}_{report}.csv"
        )
        if candidate.exists():
            return candidate
        # Fallback: any file in the dir matching the report name.
        for p in self._output_dir.glob(f"*{report}*.csv"):
            return p
        return None

    @staticmethod
    def _summarize_kernels(csv_path: Path) -> tuple[str | None, float | None]:
        try:
            with csv_path.open() as f:
                reader = csv.DictReader(f)
                top_name: str | None = None
                top_total: float = -1.0
                for row in reader:
                    name = row.get("Name") or row.get("Kernel Name")
                    raw  = row.get("Total Time (ns)") or row.get("Time (ns)")
                    if not name or not raw:
                        continue
                    try:
                        v = float(raw.replace(",", ""))
                    except ValueError:
                        continue
                    if v > top_total:
                        top_total = v
                        top_name  = name
                if top_name is None:
                    return None, None
                return top_name, top_total
        except (OSError, csv.Error):
            return None, None

    @staticmethod
    def _sum_column(csv_path: Path, column: str) -> float | None:
        try:
            with csv_path.open() as f:
                reader = csv.DictReader(f)
                total = 0.0
                seen  = False
                for row in reader:
                    raw = row.get(column)
                    if raw is None:
                        continue
                    try:
                        total += float(raw.replace(",", ""))
                        seen   = True
                    except ValueError:
                        continue
                return total if seen else None
        except (OSError, csv.Error):
            return None

    # ── reporting ────────────────────────────────────────────────────────

    def get(self) -> dict:
        with self._lock:
            return dict(self._latest)
