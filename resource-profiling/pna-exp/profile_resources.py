#!/usr/bin/env python3
"""
Resource profiler — samples CPU, RAM, GPU, and PCIe metrics at a configurable
interval and writes results to a CSV file.

Tools used:
  - psutil         : CPU utilization, frequency, RAM  (always active)
  - perf stat -I   : CPU hardware counters (IPC, cache misses, branches)
                     Requires perf_event_paranoid <= 1  OR  sudo.
                     Set temporarily:  echo 1 | sudo tee /proc/sys/kernel/perf_event_paranoid
  - nvidia-smi dmon: GPU utilization, memory, power, temperature, PCIe bandwidth
  - Intel PCM      : Uncore metrics, memory bandwidth, L3 occupancy  (Intel only)
  - AMD uProf      : CPU/memory metrics  (AMD only, via AMDuProfCLI)

Usage:
  python profile_resources.py
  python profile_resources.py --interval 5 --output my_run.csv
  python profile_resources.py --duration 600
  sudo python profile_resources.py          # enables perf hardware counters
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    psutil = None  # type: ignore[assignment]
    HAS_PSUTIL = False


# ── CPU vendor detection ─────────────────────────────────────────────────────

def detect_cpu_vendor() -> str:
    """Return 'intel', 'amd', or 'unknown'."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("vendor_id"):
                    if "GenuineIntel" in line:
                        return "intel"
                    if "AuthenticAMD" in line:
                        return "amd"
    except OSError:
        pass
    return "unknown"


def _cmd_exists(name: str) -> bool:
    try:
        subprocess.run(
            [name, "--version"], capture_output=True, timeout=3
        )
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired, PermissionError):
        return False


# ── perf stat background collector ──────────────────────────────────────────

class PerfStatCollector:
    """
    Runs 'perf stat -I <ms> -a' in the background and exposes the latest
    interval's hardware counters via get().

    Note: system-wide (-a) requires perf_event_paranoid <= 1 or root.
    """

    # Common events supported on both Intel and AMD
    _BASE_EVENTS = [
        "instructions",
        "cycles",
        "cache-misses",
        "cache-references",
        "branch-misses",
        "branches",
    ]

    # Intel-only LLC events (not supported on AMD)
    _INTEL_EVENTS = [
        "LLC-load-misses",
        "LLC-store-misses",
    ]

    # AMD L1 data-cache events (useful complement on AMD where LLC-* is absent)
    _AMD_EVENTS = [
        "l1-dcache-load-misses",
        "l1-dcache-loads",
    ]

    @classmethod
    def _build_events(cls) -> list[str]:
        vendor = detect_cpu_vendor()
        events = list(cls._BASE_EVENTS)
        if vendor == "intel":
            events += cls._INTEL_EVENTS
        elif vendor == "amd":
            events += cls._AMD_EVENTS
        return events

    EVENTS: list[str] = []  # populated in __init__

    # Matches lines like:
    #   "     2.001234567      1,234,567,890      instructions"
    # or hybrid-CPU lines like:
    #   "     2.001234567      1,234,567,890      cpu_core/instructions/u"
    _LINE_RE = re.compile(
        r"^\s*([\d.]+)\s+([\d,]+|<not counted>|<not supported>)\s+(\S+)"
    )

    def __init__(self, interval_ms: int, pid: int | None = None):
        self._interval_ms = interval_ms
        self._pid = pid
        # Build the event list once per instance based on CPU vendor
        self.EVENTS = self._build_events()
        self._lock = threading.Lock()
        self._latest: dict = {}
        self._pending: dict = {}
        self._pending_ts: str | None = None
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    @staticmethod
    def _normalize_event(raw: str) -> str:
        """'cpu_core/instructions/u'  →  'instructions'."""
        if "/" in raw:
            return raw.split("/")[1]
        return raw.split(":")[0]

    def start(self) -> bool:
        if self._pid is not None:
            scope_args = ["-p", str(self._pid)]
        else:
            scope_args = ["-a"]
        cmd = [
            "perf", "stat",
            "-I", str(self._interval_ms),
            *scope_args,
            "-e", ",".join(self.EVENTS),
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
            print("  [!] perf not found — CPU hardware counters disabled.")
            return False

        # Give perf a moment to fail on permissions
        time.sleep(0.5)
        if self._proc.poll() is not None:
            stderr_out = self._proc.stderr.read()
            if "Access" in stderr_out or "permission" in stderr_out.lower():
                print(
                    "  [!] perf requires elevated privileges (perf_event_paranoid > 1).\n"
                    "      Run with sudo, or: echo 1 | sudo tee /proc/sys/kernel/perf_event_paranoid"
                )
            else:
                print(f"  [!] perf exited early:\n{stderr_out[:300]}")
            return False

        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return True

    def _flush(self):
        """Move _pending into _latest, computing derived metrics."""
        data = dict(self._pending)
        instr  = data.get("instructions")
        cycles = data.get("cycles")
        if instr and cycles and cycles > 0:
            data["ipc"] = round(instr / cycles, 4)
        else:
            data["ipc"] = None

        cache_m = data.get("cache-misses")
        cache_r = data.get("cache-references")
        if cache_m is not None and cache_r and cache_r > 0:
            data["cache_miss_pct"] = round(cache_m / cache_r * 100, 3)
        else:
            data["cache_miss_pct"] = None

        branch_m = data.get("branch-misses")
        branches = data.get("branches")
        if branch_m is not None and branches and branches > 0:
            data["branch_miss_pct"] = round(branch_m / branches * 100, 3)
        else:
            data["branch_miss_pct"] = None

        with self._lock:
            self._latest = data

    def _reader(self):
        for line in self._proc.stderr:
            m = self._LINE_RE.match(line)
            if not m:
                continue
            ts, raw_val, raw_event = m.group(1), m.group(2), m.group(3)
            event = self._normalize_event(raw_event)
            if event not in self.EVENTS:
                continue

            # New timestamp → flush the previous interval
            if self._pending_ts is not None and ts != self._pending_ts:
                self._flush()
                self._pending = {}

            self._pending_ts = ts
            try:
                val = int(raw_val.replace(",", ""))
            except ValueError:
                val = None

            # Accumulate across CPU clusters (hybrid CPUs emit one line per cluster)
            if event in self._pending and self._pending[event] is not None:
                if val is not None:
                    self._pending[event] += val
            else:
                self._pending[event] = val

    def get(self) -> dict:
        with self._lock:
            return dict(self._latest)

    def stop(self):
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()


# ── nvidia-smi dmon collector ────────────────────────────────────────────────

class NvidiaSmiCollector:
    """
    Runs 'nvidia-smi dmon' continuously and exposes the latest per-GPU
    metrics via get().

    Columns collected:
      u  – GPU/mem utilization (sm, mem, enc, dec, …)
      p  – power & temperature (pwr, gtemp, mtemp)
      m  – framebuffer memory (fb, bar1, ccpm)
      t  – PCIe throughput (rxpci, txpci)
    """

    def __init__(self, interval_s: int):
        self._interval_s = max(1, interval_s)
        self._lock = threading.Lock()
        self._latest: dict[int, dict] = {}
        self._gpu_total_mib: dict[int, float] = {}
        self._headers: list[str] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def _query_totals(self):
        """One-time query for total GPU memory per device."""
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            )
            for line in out.strip().splitlines():
                parts = line.split(",")
                if len(parts) == 2:
                    self._gpu_total_mib[int(parts[0].strip())] = float(parts[1].strip())
        except Exception:
            pass

    def start(self) -> bool:
        try:
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                timeout=5,
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            print("  [!] nvidia-smi not found or no NVIDIA GPU detected — GPU metrics disabled.")
            return False

        self._query_totals()

        cmd = [
            "nvidia-smi", "dmon",
            "-s", "upmt",
            "-d", str(self._interval_s),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return True

    def _reader(self):
        header_lines_seen = 0
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                parts = line.lstrip("# ").split()
                # First header row has column names (starts with 'gpu')
                if parts and parts[0].lower() == "gpu":
                    self._headers = parts[1:]  # drop 'gpu' itself
                header_lines_seen += 1
                continue
            if not self._headers:
                continue
            parts = line.split()
            try:
                gpu_idx = int(parts[0])
            except (ValueError, IndexError):
                continue
            row: dict = {}
            for i, h in enumerate(self._headers):
                try:
                    v = parts[i + 1]
                    row[h] = float(v) if v not in ("-", "N/A", "[N/A]") else None
                except (IndexError, ValueError):
                    row[h] = None

            # Inject total memory so callers can compute utilisation %
            total = self._gpu_total_mib.get(gpu_idx)
            if total is not None:
                row["mem_total_mib"] = total

            with self._lock:
                self._latest[gpu_idx] = row

    def get(self) -> dict[int, dict]:
        with self._lock:
            return {k: dict(v) for k, v in self._latest.items()}

    def stop(self):
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()


# ── Intel PCM collector ──────────────────────────────────────────────────────

class IntelPcmCollector:
    """
    Runs Intel 'pcm' in CSV mode.  pcm writes its own CSV file; we tail it
    and expose the most recent row via get().

    Install: https://github.com/intel/pcm  (package: intel-pcm or pcm)
    Typical path: /usr/local/bin/pcm  or  /opt/pcm/bin/pcm
    """

    def __init__(self, interval_s: int, output_dir: str = "."):
        self._interval_s = interval_s
        self._csv_path = Path(output_dir) / "_pcm_raw.csv"
        self._lock = threading.Lock()
        self._latest: dict = {}
        self._headers: list[str] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        if not _cmd_exists("pcm"):
            print("  [!] pcm (Intel PCM) not found — Intel uncore metrics disabled.")
            print("      Install: https://github.com/intel/pcm")
            return False
        cmd = [
            "pcm",
            str(self._interval_s),
            f"-csv={self._csv_path}",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            return False

        time.sleep(1.5)
        if self._proc.poll() is not None:
            print("  [!] pcm exited unexpectedly (may need sudo).")
            return False

        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return True

    def _reader(self):
        last_seen = 0
        while True:
            time.sleep(self._interval_s * 0.8)
            try:
                lines = self._csv_path.read_text(errors="replace").splitlines()
            except FileNotFoundError:
                continue
            if len(lines) < 3:
                continue

            # PCM emits two header rows (unit labels + metric names) then data.
            # Row 0: blank/datetime,  row 1: units,  row 2: column names typically.
            # Detect delimiter from first data-like line.
            delim = ";" if ";" in lines[0] else ","

            if not self._headers and len(lines) >= 3:
                # Combine the two header rows into "<metric>_<unit>" names
                row1 = lines[0].split(delim)
                row2 = lines[1].split(delim)
                self._headers = [
                    f"{a.strip()}_{b.strip()}" if b.strip() else a.strip()
                    for a, b in zip(row1, row2)
                ]

            if len(lines) > last_seen and self._headers:
                last_seen = len(lines)
                last_data = lines[-1]
                parts = last_data.split(delim)
                row = {}
                for h, v in zip(self._headers, parts):
                    h = h.strip()
                    if not h:
                        continue
                    try:
                        row[h] = float(v.strip())
                    except ValueError:
                        row[h] = v.strip()
                with self._lock:
                    self._latest = row

    def get(self) -> dict:
        with self._lock:
            return dict(self._latest)

    def stop(self):
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._csv_path.exists():
            try:
                self._csv_path.unlink()
            except OSError:
                pass


# ── AMD uProf (AMDuProfCLI) collector ────────────────────────────────────────

class AmdUProfCollector:
    """
    Collects AMD CPU hardware metrics via AMDuProfCLI.

    AMDuProfCLI does not support a streaming daemon mode; we run it in a
    tight loop with short collection windows and stitch the results together.

    Install: https://www.amd.com/en/developer/uprof.html
    """

    def __init__(self, interval_s: float, output_dir: str = "."):
        self._interval_s = interval_s
        self._output_dir = Path(output_dir)
        self._lock = threading.Lock()
        self._latest: dict = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        try:
            result = subprocess.run(
                ["AMDuProfCLI", "version"],
                capture_output=True,
                timeout=5,
            )
            if result.returncode != 0:
                raise FileNotFoundError
        except (FileNotFoundError, subprocess.TimeoutExpired):
            print("  [!] AMDuProfCLI (AMD uProf) not found — AMD CPU metrics disabled.")
            print("      Install: https://www.amd.com/en/developer/uprof.html")
            return False

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        return True

    def _worker(self):
        import shutil
        idx = 0
        while not self._stop_event.is_set():
            out_dir = self._output_dir / f"_uprof_tmp_{idx}"
            out_dir.mkdir(parents=True, exist_ok=True)
            duration_ms = max(100, int(self._interval_s * 1000))
            cmd = [
                "AMDuProfCLI", "collect",
                "--config", "tbp",          # top-down breakdown profiling
                "-d", str(duration_ms),
                "--output-dir", str(out_dir),
                "--output-file", "result",
            ]
            try:
                subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self._interval_s * 4,
                )
                metrics = self._parse_csv(out_dir)
                if metrics:
                    with self._lock:
                        self._latest = metrics
            except Exception:
                pass
            finally:
                shutil.rmtree(out_dir, ignore_errors=True)
            idx += 1

    def _parse_csv(self, out_dir: Path) -> dict:
        metrics: dict = {}
        csvs = list(out_dir.glob("*.csv"))
        if not csvs:
            return metrics
        try:
            with open(csvs[0], newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if not rows:
                    return metrics
                # Average numeric columns across all sampled rows
                accum: dict[str, list] = {}
                for row in rows:
                    for key, val in row.items():
                        try:
                            accum.setdefault(key, []).append(float(val))
                        except (ValueError, TypeError):
                            pass
                for key, vals in accum.items():
                    metrics[f"uprof_{key}"] = round(sum(vals) / len(vals), 4)
        except Exception:
            pass
        return metrics

    def get(self) -> dict:
        with self._lock:
            return dict(self._latest)

    def stop(self):
        self._stop_event.set()


# ── Main profiler ─────────────────────────────────────────────────────────────

_GPU_COL_MAP = {
    # dmon column  →  friendly CSV name
    "sm":          "util_pct",
    "mem":         "mem_util_pct",
    "enc":         "enc_pct",
    "dec":         "dec_pct",
    "pwr":         "power_w",
    "gtemp":       "temp_c",
    "mtemp":       "mem_temp_c",
    "fb":          "mem_used_mib",
    "bar1":        "bar1_used_mib",
    "rxpci":       "pcie_rx_mbs",
    "txpci":       "pcie_tx_mbs",
    "mem_total_mib": "mem_total_mib",
}

_PCM_KEEP_KEYWORDS = (
    "IPC", "Exec", "L3", "DRAM", "MEM", "PCIe", "Bandwidth", "Read", "Write"
)


class ResourceProfiler:

    def __init__(
        self,
        interval_s: float = 2.0,
        output: str = "resource_profile.csv",
        duration: float | None = None,
        use_perf: bool = True,
        use_gpu: bool = True,
        use_pcm: bool = True,
        use_uprof: bool = True,
        output_dir: str = ".",
        pid: int | None = None,
        include_children: bool = False,
    ):
        self.interval_s       = interval_s
        self.output_path      = output
        self.duration         = duration
        self.use_perf         = use_perf
        self.use_gpu          = use_gpu
        self.use_pcm          = use_pcm
        self.use_uprof        = use_uprof
        self.output_dir       = output_dir
        self.pid              = pid
        self.include_children = include_children

        self.cpu_vendor = detect_cpu_vendor()

        self._perf:   PerfStatCollector  | None = None
        self._nvidia: NvidiaSmiCollector | None = None
        self._pcm:    IntelPcmCollector  | None = None
        self._uprof:  AmdUProfCollector  | None = None

        self._process: psutil.Process | None = None  # type: ignore[union-attr]
        self._child_procs: dict[int, psutil.Process] = {}  # type: ignore[union-attr]

        self._stop_event = threading.Event()
        self._bg_thread: threading.Thread | None = None

    # ── collector setup ──────────────────────────────────────────────────────

    def _setup_collectors(self):
        interval_ms = int(self.interval_s * 1000)

        if self.use_perf:
            self._perf = PerfStatCollector(interval_ms, pid=self.pid)
            if not self._perf.start():
                self._perf = None
            else:
                print(f"  [+] perf stat: hardware counters every {self.interval_s}s")

        if self.use_gpu:
            self._nvidia = NvidiaSmiCollector(int(self.interval_s))
            if not self._nvidia.start():
                self._nvidia = None
            else:
                print(f"  [+] nvidia-smi dmon: GPU + PCIe every {self.interval_s}s")

        if self.cpu_vendor == "intel" and self.use_pcm:
            self._pcm = IntelPcmCollector(int(self.interval_s), self.output_dir)
            if not self._pcm.start():
                self._pcm = None
            else:
                print(f"  [+] Intel PCM: uncore metrics every {self.interval_s}s")

        elif self.cpu_vendor == "amd" and self.use_uprof:
            self._uprof = AmdUProfCollector(self.interval_s, self.output_dir)
            if not self._uprof.start():
                self._uprof = None
            else:
                print(f"  [+] AMD uProf: CPU metrics every {self.interval_s}s")

    # ── per-sample collection ────────────────────────────────────────────────

    def _collect_psutil(self) -> dict:
        if not HAS_PSUTIL:
            return {}
        assert psutil is not None
        row: dict = {}
        freq = psutil.cpu_freq()
        row["cpu_freq_mhz"]       = round(freq.current, 1) if freq else None
        row["cpu_count_logical"]  = psutil.cpu_count(logical=True)
        row["cpu_count_physical"] = psutil.cpu_count(logical=False)

        if self.pid is not None:
            try:
                # Reuse persistent Process objects so cpu_percent() deltas work
                if self._process is None:
                    self._process = psutil.Process(self.pid)

                procs = [self._process]
                if self.include_children:
                    try:
                        live_children = {c.pid: c for c in self._process.children(recursive=True)}
                    except psutil.NoSuchProcess:
                        live_children = {}
                    # Add new children, keep existing objects for delta tracking
                    for cpid, cproc in live_children.items():
                        if cpid not in self._child_procs:
                            self._child_procs[cpid] = cproc
                    # Remove dead children
                    self._child_procs = {
                        cpid: p for cpid, p in self._child_procs.items()
                        if cpid in live_children
                    }
                    procs += list(self._child_procs.values())

                cpu_total = 0.0
                rss_total = 0
                for p in procs:
                    try:
                        cpu_total += p.cpu_percent(interval=None)
                        rss_total += p.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass

                total_ram = psutil.virtual_memory().total
                row["cpu_util_pct"] = cpu_total
                row["ram_used_gb"]  = round(rss_total / 1e9, 3)
                row["ram_util_pct"] = round(rss_total / total_ram * 100, 3)
            except psutil.NoSuchProcess:
                row["cpu_util_pct"] = None
                row["ram_used_gb"]  = None
                row["ram_util_pct"] = None
        else:
            row["cpu_util_pct"]     = psutil.cpu_percent(interval=None)
            mem = psutil.virtual_memory()
            row["ram_used_gb"]      = round(mem.used / 1e9, 3)
            row["ram_total_gb"]     = round(mem.total / 1e9, 3)
            row["ram_util_pct"]     = mem.percent
            row["ram_available_gb"] = round(mem.available / 1e9, 3)
            swap = psutil.swap_memory()
            row["swap_used_gb"]     = round(swap.used / 1e9, 3)
            row["swap_util_pct"]    = swap.percent

        return row

    def _collect_perf(self) -> dict:
        if not self._perf:
            return {}
        data = self._perf.get()
        row = {
            "perf_instructions":    data.get("instructions"),
            "perf_cycles":          data.get("cycles"),
            "perf_ipc":             data.get("ipc"),
            "perf_cache_misses":    data.get("cache-misses"),
            "perf_cache_refs":      data.get("cache-references"),
            "perf_cache_miss_pct":  data.get("cache_miss_pct"),
            "perf_branch_misses":   data.get("branch-misses"),
            "perf_branches":        data.get("branches"),
            "perf_branch_miss_pct": data.get("branch_miss_pct"),
        }
        # Vendor-specific cache columns
        if self.cpu_vendor == "intel":
            row["perf_llc_load_misses"]  = data.get("LLC-load-misses")
            row["perf_llc_store_misses"] = data.get("LLC-store-misses")
        elif self.cpu_vendor == "amd":
            row["perf_l1d_load_misses"] = data.get("l1-dcache-load-misses")
            row["perf_l1d_loads"]       = data.get("l1-dcache-loads")
            l1_misses = data.get("l1-dcache-load-misses")
            l1_loads  = data.get("l1-dcache-loads")
            if l1_misses is not None and l1_loads and l1_loads > 0:
                row["perf_l1d_miss_pct"] = round(l1_misses / l1_loads * 100, 3)
            else:
                row["perf_l1d_miss_pct"] = None
        return row

    def _collect_gpu(self) -> dict:
        if not self._nvidia:
            return {}
        row: dict = {}
        for gpu_idx, metrics in self._nvidia.get().items():
            prefix = f"gpu{gpu_idx}_"
            for dmon_col, friendly in _GPU_COL_MAP.items():
                if dmon_col in metrics:
                    row[prefix + friendly] = metrics[dmon_col]
        return row

    def _collect_pcm(self) -> dict:
        if not self._pcm:
            return {}
        return {
            f"pcm_{k}": v
            for k, v in self._pcm.get().items()
            if any(kw.lower() in k.lower() for kw in _PCM_KEEP_KEYWORDS)
        }

    def _collect_uprof(self) -> dict:
        if not self._uprof:
            return {}
        return dict(self._uprof.get())

    # ── main loop ────────────────────────────────────────────────────────────

    def run(self):
        print("\nResource Profiler")
        print(f"  CPU vendor : {self.cpu_vendor}")
        print(f"  Interval   : {self.interval_s}s")
        print(f"  Output     : {self.output_path}")
        print(f"  Duration   : {'until Ctrl+C' if self.duration is None else f'{self.duration}s'}")
        if self.pid is not None:
            children_note = " (+ children)" if self.include_children else ""
            print(f"  Target PID : {self.pid}{children_note}")
        print("\nStarting collectors ...")
        self._setup_collectors()

        # Prime psutil (first call returns 0 by design)
        if HAS_PSUTIL:
            assert psutil is not None
            if self.pid is not None:
                try:
                    proc = psutil.Process(self.pid)
                    self._process = proc
                    proc.cpu_percent(interval=None)
                except psutil.NoSuchProcess:
                    pass
            else:
                psutil.cpu_percent(interval=None)

        # Brief pause so background collectors have their first sample ready
        time.sleep(min(self.interval_s, 2.0))

        print(f"\nProfiling started. Output: {self.output_path}")
        print("Press Ctrl+C to stop.\n")

        writer: csv.DictWriter | None = None
        fieldnames: list[str] | None  = None
        start_time = time.monotonic()

        try:
            with open(self.output_path, "w", newline="") as csvfile:
                while not self._stop_event.is_set():
                    elapsed = time.monotonic() - start_time
                    if self.duration is not None and elapsed >= self.duration:
                        break

                    t0 = time.monotonic()
                    ts = datetime.now().isoformat(timespec="milliseconds")

                    row: dict = {"timestamp": ts, "elapsed_s": round(elapsed, 3)}
                    row.update(self._collect_psutil())
                    row.update(self._collect_perf())
                    row.update(self._collect_gpu())
                    row.update(self._collect_pcm())
                    row.update(self._collect_uprof())

                    # First row sets the schema
                    if writer is None:
                        fieldnames = list(row.keys())
                        writer = csv.DictWriter(
                            csvfile,
                            fieldnames=fieldnames,
                            extrasaction="ignore",
                        )
                        writer.writeheader()

                    writer.writerow(row)
                    csvfile.flush()

                    # Status line
                    cpu   = row.get("cpu_util_pct", "?")
                    ram   = row.get("ram_util_pct", "?")
                    gpu   = row.get("gpu0_util_pct", "—")
                    rx    = row.get("gpu0_pcie_rx_mbs", "—")
                    tx    = row.get("gpu0_pcie_tx_mbs", "—")
                    ipc   = row.get("perf_ipc", "—")
                    print(
                        f"[{ts}]  "
                        f"CPU {cpu:>5}%  RAM {ram:>5}%  "
                        f"GPU {gpu:>5}%  "
                        f"PCIe RX {rx:>6} MB/s  TX {tx:>6} MB/s  "
                        f"IPC {ipc}",
                        flush=True,
                    )

                    sleep_for = max(0.0, self.interval_s - (time.monotonic() - t0))
                    self._stop_event.wait(timeout=sleep_for)

        except KeyboardInterrupt:
            print("\n\nInterrupted by user.")
        finally:
            self._stop_all()
            print(f"Results saved to: {self.output_path}")

    def _stop_all(self):
        for collector in (self._perf, self._nvidia, self._pcm, self._uprof):
            if collector is not None:
                try:
                    collector.stop()
                except Exception:
                    pass

    def start_background(self):
        """Start profiling in a background thread. Call stop() to finish."""
        self._stop_event.clear()
        self._bg_thread = threading.Thread(target=self.run, daemon=True)
        self._bg_thread.start()

    def stop(self):
        """Signal the profiler to stop and wait for the background thread."""
        self._stop_event.set()
        if self._bg_thread is not None:
            self._bg_thread.join(timeout=10)
            self._bg_thread = None


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Profile CPU, RAM, GPU, and PCIe resources at a configurable interval.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python profile_resources.py
  python profile_resources.py --interval 5 --output my_run.csv
  python profile_resources.py --duration 600
  sudo python profile_resources.py          # enables perf hardware counters

perf hardware counters require:
  echo 1 | sudo tee /proc/sys/kernel/perf_event_paranoid
  (set back to 2 afterwards for security)
        """,
    )
    parser.add_argument(
        "--interval", type=float, default=2.0,
        help="Sampling interval in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--output", default="resource_profile.csv",
        help="Output CSV file path (default: resource_profile.csv)",
    )
    parser.add_argument(
        "--duration", type=float, default=None,
        help="Stop after this many seconds (default: run until Ctrl+C)",
    )
    parser.add_argument(
        "--no-perf", action="store_true",
        help="Disable perf stat CPU hardware counters",
    )
    parser.add_argument(
        "--no-gpu", action="store_true",
        help="Disable nvidia-smi GPU and PCIe metrics",
    )
    parser.add_argument(
        "--no-pcm", action="store_true",
        help="Disable Intel PCM (Intel CPUs only)",
    )
    parser.add_argument(
        "--no-uprof", action="store_true",
        help="Disable AMD uProf / AMDuProfCLI (AMD CPUs only)",
    )
    parser.add_argument(
        "--output-dir", default=".",
        help="Directory for temporary tool output files (default: current dir)",
    )
    parser.add_argument(
        "--pid", type=int, default=None,
        help="Limit CPU and memory metrics to a specific process ID (default: system-wide)",
    )
    parser.add_argument(
        "--include-children", action="store_true",
        help="Aggregate metrics across the target PID and all its child processes (requires --pid)",
    )
    args = parser.parse_args()

    if not HAS_PSUTIL:
        print("Error: psutil is required.  pip install psutil")
        sys.exit(1)

    profiler = ResourceProfiler(
        interval_s=args.interval,
        output=args.output,
        duration=args.duration,
        use_perf=not args.no_perf,
        use_gpu=not args.no_gpu,
        use_pcm=not args.no_pcm,
        use_uprof=not args.no_uprof,
        output_dir=args.output_dir,
        pid=args.pid,
        include_children=args.include_children,
    )
    profiler.run()


if __name__ == "__main__":
    main()
