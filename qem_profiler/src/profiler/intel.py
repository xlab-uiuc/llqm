"""
Components for profiling Intel hardware    
"""

import logging
import subprocess
import threading
import time

from pathlib import Path

from .utils import cmd_exists
from.base import BaseProfiler

logger = logging.getLogger(__name__)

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

    def __init__(self, interval_s: int, output_dir: str = "."):
        self._interval_s = interval_s
        self._csv_path = Path(output_dir) / "_pcm_raw.csv"
        self._lock = threading.Lock()
        self._latest: dict = {}
        self._headers: list[str] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        # Check if pcm command exists without running it
        pcm_path = "/usr/sbin/pcm"
        if not cmd_exists(pcm_path):
            logger.warning("  [!] pcm (Intel PCM) not found — Intel uncore metrics disabled.")
            logger.warning("      Install: https://github.com/intel/pcm")
            return False
        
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

            return {
                f"pcm_{k}": v
                for k, v in self._latest.items()
                if any(kw.lower() in k.lower() for kw in self._PCM_KEEP_KEYWORDS)
            }

    def stop(self) -> bool:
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

        return True
