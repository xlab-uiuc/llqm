"""
Components for profiling AMD hardware
"""

import csv
import threading
import subprocess

from pathlib import Path

from .utils import cmd_exists
from .base import BaseProfiler


class AmdUProfCollector(BaseProfiler):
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

        if not cmd_exists("AMDuProfCLI", "version"):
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

    def stop(self) -> bool:
        self._stop_event.set()
        return True
