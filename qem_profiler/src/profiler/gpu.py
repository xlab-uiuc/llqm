"""
Profilers for measuring various GPU metrics
"""

import threading
import subprocess

from .base import BaseProfiler


class NvidiaSmiCollector(BaseProfiler):
    """
    Runs 'nvidia-smi dmon' continuously and exposes the latest per-GPU
    metrics via get().

    Columns collected:
      u  – GPU/mem utilization (sm, mem, enc, dec, …)
      p  – power & temperature (pwr, gtemp, mtemp)
      m  – framebuffer memory (fb, bar1, ccpm)
      t  – PCIe throughput (rxpci, txpci)
    """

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

            tdict = {k: dict(v) for k, v in self._latest.items()}

            row: dict = {}
            for gpu_idx, metrics in tdict.items():
                prefix = f"gpu{gpu_idx}_"
                for dmon_col, friendly in self._GPU_COL_MAP.items():
                    if dmon_col in metrics:
                        row[prefix + friendly] = metrics[dmon_col]
            return row

    def stop(self) -> bool:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()

        return True
