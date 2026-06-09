"""
Components for profiling ARM hardware.

Currently this targets the NVIDIA Grace CPU, whose System Cache and Fabric
(SCF) exposes uncore PMUs (``nvidia_scf_pmu_<n>``) that count all traffic to
the memory controllers.  Unlike the core PMU events in PerfStatCollector,
these give *true* total DRAM bandwidth rather than a cache-refill proxy.

The SCF PMU is an uncore PMU: it is always system-wide and cannot be scoped
to a single PID.  That is why this lives in its own collector rather than
inside PerfStatCollector (which supports -p <pid>).
"""

import glob
import os
import re
import subprocess
import threading
import time

from .base import BaseProfiler


class GraceScfCollector(BaseProfiler):
    """
    Runs 'perf stat -I <ms> -a' against the NVIDIA Grace SCF uncore PMUs and
    exposes memory bandwidth (MB/s) for the latest interval via get().

    Reports local (CMEM / LPDDR5X) and remote-socket read/write bandwidth,
    summed across every SCF PMU instance present on the node.

    Byte conversion follows the NVIDIA Grace Performance Tuning Guide:
      * '*_rd_data'      counts are in 32-byte units  -> multiply by 32
      * '*_wr_total_bytes' counts are already in bytes -> use as-is

    Note: system-wide (-a) requires perf_event_paranoid <= 0 or root, and the
    SCF PMU has a limited number of hardware counters, so grouped events may
    report '<not counted>' if the group is too large for the device.
    """

    PREFIX = "scf_"

    # Where the kernel exposes the SCF uncore PMUs.
    _PMU_GLOB = "/sys/bus/event_source/devices/nvidia_scf_pmu_*"

    # Logical events we read from each PMU instance, with the multiplier that
    # converts a raw count into bytes.
    _EVENTS: dict[str, int] = {
        "cmem_rd_data": 32,                  # local DRAM reads (32B units)
        "cmem_wr_total_bytes": 1,            # local DRAM writes (bytes)
        "remote_socket_rd_data": 32,         # cross-socket reads (32B units)
        "remote_socket_wr_total_bytes": 1,   # cross-socket writes (bytes)
    }

    # Matches a perf -I line, e.g.:
    #   "     1.001234567        123,456      nvidia_scf_pmu_0/cmem_rd_data/"
    _LINE_RE = re.compile(
        r"^\s*([\d.]+)\s+([\d,]+|<not counted>|<not supported>)\s+(\S+)"
    )

    def __init__(self, interval_ms: int):
        self._interval_ms = interval_ms
        self._instances = self._discover_instances()
        self._lock = threading.Lock()
        self._pending: dict = {}
        self._pending_ts: str | None = None
        self._prev_ts: float | None = None
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

        # Pre-populate so the CSV schema includes these columns from row 1.
        self._latest: dict = {
            self.PREFIX + k: None
            for k in (
                "local_rd_mbs", "local_wr_mbs",
                "remote_rd_mbs", "remote_wr_mbs",
                "total_mbs",
            )
        }

    @classmethod
    def _discover_instances(cls) -> list[str]:
        """Return the SCF PMU instance names present (e.g. ['nvidia_scf_pmu_0', ...])."""
        return sorted(os.path.basename(p) for p in glob.glob(cls._PMU_GLOB))

    @classmethod
    def available(cls) -> bool:
        """True if any Grace SCF PMU is exposed on this node."""
        return bool(cls._discover_instances())

    def _build_event_arg(self) -> str:
        """Build the '-e' argument: one '{...}' counter group per PMU instance."""
        groups = []
        for inst in self._instances:
            members = ",".join(f"{inst}/{ev}/" for ev in self._EVENTS)
            groups.append("{" + members + "}")
        return ",".join(groups)

    @classmethod
    def _normalize_event(cls, raw: str) -> str:
        """'nvidia_scf_pmu_0/cmem_rd_data/' -> 'cmem_rd_data'."""
        return raw.split("/")[1] if "/" in raw else raw

    def start(self) -> bool:
        if not self._instances:
            print("  [!] No NVIDIA Grace SCF PMU found — memory bandwidth disabled.")
            return False

        cmd = [
            "perf", "stat",
            "-I", str(self._interval_ms),
            "-a",
            "-e", self._build_event_arg(),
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
            print("  [!] perf not found — Grace SCF memory bandwidth disabled.")
            return False

        # Give perf a moment to fail on permissions/counter limits.
        time.sleep(0.5)
        if self._proc.poll() is not None:
            stderr_out = self._proc.stderr.read()
            if "Access" in stderr_out or "permission" in stderr_out.lower():
                print(
                    "  [!] SCF PMU requires elevated privileges (perf_event_paranoid > 0).\n"
                    "      Run with sudo, or: echo 0 | sudo tee /proc/sys/kernel/perf_event_paranoid"
                )
            else:
                print(f"  [!] perf (SCF) exited early:\n{stderr_out[:300]}")
            return False

        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return True

    def _flush(self, interval_s: float):
        """Convert the pending interval's counts into MB/s and store in _latest."""
        data = self._pending

        def mbs(event: str) -> float | None:
            count = data.get(event)
            if count is None or interval_s <= 0:
                return None
            return round(count * self._EVENTS[event] / interval_s / 1e6, 1)

        local_rd  = mbs("cmem_rd_data")
        local_wr  = mbs("cmem_wr_total_bytes")
        remote_rd = mbs("remote_socket_rd_data")
        remote_wr = mbs("remote_socket_wr_total_bytes")

        parts = [p for p in (local_rd, local_wr, remote_rd, remote_wr) if p is not None]
        total = round(sum(parts), 1) if parts else None

        with self._lock:
            self._latest = {
                self.PREFIX + "local_rd_mbs":  local_rd,
                self.PREFIX + "local_wr_mbs":  local_wr,
                self.PREFIX + "remote_rd_mbs": remote_rd,
                self.PREFIX + "remote_wr_mbs": remote_wr,
                self.PREFIX + "total_mbs":     total,
            }

    def _reader(self):
        for line in self._proc.stderr:
            m = self._LINE_RE.match(line)
            if not m:
                continue
            ts, raw_val, raw_event = m.group(1), m.group(2), m.group(3)
            event = self._normalize_event(raw_event)
            if event not in self._EVENTS:
                continue

            # New timestamp -> flush the previous interval using the real
            # elapsed time between perf samples (more accurate than nominal).
            if self._pending_ts is not None and ts != self._pending_ts:
                prev = self._prev_ts
                cur = float(self._pending_ts)
                interval_s = (cur - prev) if prev is not None else self._interval_ms / 1000
                self._flush(interval_s)
                self._prev_ts = cur
                self._pending = {}

            self._pending_ts = ts
            try:
                val = int(raw_val.replace(",", ""))
            except ValueError:
                val = None

            # Sum across PMU instances (each instance emits its own line, but
            # they normalize to the same event name -> node-wide total).
            if event in self._pending and self._pending[event] is not None:
                if val is not None:
                    self._pending[event] += val
            else:
                self._pending[event] = val

    def get(self) -> dict:
        with self._lock:
            return dict(self._latest)

    def stop(self) -> bool:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        return True
