"""
Profiler that utilizes metrics from the linux perf program. 
"""

import logging
import subprocess
import re
import threading
import time

from .utils import CPUVendor, detect_cpu_vendor
from .base import BaseProfiler

logger = logging.getLogger(__name__)
class PerfStatCollector(BaseProfiler):
    """
    Runs 'perf stat -I <ms> -a' in the background and exposes the latest
    interval's hardware counters via get().
    The goal is to be relatively vendor agnostic,
    so if you want something specific you should look at the profilers
    that hook into vendor specific tools.

    Note: system-wide (-a) requires perf_event_paranoid <= 1 or root.
    """

    # Prefix for all collected metrics
    PREFIX = "perf_"

    # Common events supported on both Intel and AMD
    _BASE_EVENTS = [
        "instructions",
        "cycles",
        "cache-misses",
        "cache-references",
        "branch-misses",
        "branches",
    ]

    # Intel-only cache events (not supported on AMD).
    # LLC-* are last-level (L3) cache events.  L1-dcache-* are the generic
    # L1 data-cache events.  L2 has no generic perf alias, so we use Intel's
    # model-specific 'l2_rqsts.*' named events (visible in `perf list`).
    _INTEL_EVENTS = [
        # L1 data cache
        "L1-dcache-loads",
        "L1-dcache-load-misses",
        # L2 cache (Intel-specific named events)
        "l2_rqsts.references",
        "l2_rqsts.miss",
        # L3 / last-level cache
        "LLC-load-misses",
        "LLC-store-misses",
    ]

    # AMD cache events (LLC-* is absent on AMD, so we use the generic L1 data
    # aliases plus AMD's model-specific 'l2_cache_req_stat.*' L2 events).  The
    # L2 events are named events (not generic aliases), so they are the same on
    # both desktop Zen parts and EPYC.
    _AMD_EVENTS = [
        # L1 data cache
        "l1-dcache-load-misses",
        "l1-dcache-loads",
        # L2 cache (AMD-specific named events)
        "l2_cache_req_stat.ic_dc_hit_in_l2",
        "l2_cache_req_stat.ic_dc_miss_in_l2",
    ]

    # Some machines (such as cloudlab EPYC CPUs) the L1 events have different
    # (uppercase) names; the L2 events stay the same.
    _AMD_EVENTS_EPYC = [
        # L1 data cache
        "L1-dcache-load-misses",
        "L1-dcache-loads",
        # L2 cache (AMD-specific named events)
        "l2_cache_req_stat.ic_dc_hit_in_l2",
        "l2_cache_req_stat.ic_dc_miss_in_l2",
    ]

    # ARM (ARMv8+) architectural PMU events.  ARM has no generic perf cache
    # aliases that reliably map across PMUs, so we use the architectural event
    # names directly: a '*_refill' is a cache miss, '*_cache' is an access.
    _ARM_EVENTS = [
        # L1 data cache
        "l1d_cache",
        "l1d_cache_refill",
        # L2 cache
        "l2d_cache",
        "l2d_cache_refill",
    ]

    @classmethod
    def _build_events(cls) -> list[str]:
        vendor = detect_cpu_vendor()
        events = list(cls._BASE_EVENTS)
        if vendor == CPUVendor.INTEL:
            events += cls._INTEL_EVENTS
        elif vendor == CPUVendor.AMD:

            # Determine if this is an EPYC CPU

            skip = False

            with open("/proc/cpuinfo") as f:
                for line in f:
                    if "EPYC" in line:
                        # We have an EPYC CPU, use special events
                        events += cls._AMD_EVENTS_EPYC
                        skip = True
                        break

            if not skip:
                # Otherwise, just load default events
                events += cls._AMD_EVENTS
        elif vendor == CPUVendor.ARM:
            events += cls._ARM_EVENTS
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
        self._pending: dict = {}
        self._pending_ts: str | None = None
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self.cpu_vendor = detect_cpu_vendor()

        # Pre-populate _latest with the expected output keys so that get()
        # returns a properly-keyed dict before the first _flush().  This
        # ensures the CSV DictWriter schema includes perf columns from the
        # very first row.
        self._latest: dict = {self.PREFIX + e: None for e in self._BASE_EVENTS}
        self._latest.update({"perf_ipc": None, "perf_cache_miss_pct": None, "perf_branch_miss_pct": None})
        if self.cpu_vendor == CPUVendor.INTEL:
            self._latest["perf_l1d_loads"] = None
            self._latest["perf_l1d_load_misses"] = None
            self._latest["perf_l1d_miss_pct"] = None
            self._latest["perf_l2_references"] = None
            self._latest["perf_l2_misses"] = None
            self._latest["perf_l2_miss_pct"] = None
            self._latest["perf_llc_load_misses"] = None
            self._latest["perf_llc_store_misses"] = None
        elif self.cpu_vendor == CPUVendor.AMD:
            self._latest["perf_l1d_load_misses"] = None
            self._latest["perf_l1d_loads"] = None
            self._latest["perf_l1d_miss_pct"] = None
            self._latest["perf_l2_hits"] = None
            self._latest["perf_l2_misses"] = None
            self._latest["perf_l2_miss_pct"] = None
        elif self.cpu_vendor == CPUVendor.ARM:
            self._latest["perf_l1d_accesses"] = None
            self._latest["perf_l1d_refills"] = None
            self._latest["perf_l1d_miss_pct"] = None
            self._latest["perf_l2d_accesses"] = None
            self._latest["perf_l2d_refills"] = None
            self._latest["perf_l2d_miss_pct"] = None

    @staticmethod
    def _normalize_event(raw: str) -> str:
        """'cpu_core/instructions/u'  →  'instructions'."""
        if "/" in raw:
            return PerfStatCollector.PREFIX + raw.split("/")[1]
        return PerfStatCollector.PREFIX + raw.split(":")[0]

    def start(self) -> bool:

        if self._pid is not None:
            scope_args = ["-p", str(self._pid)]
        else:
            scope_args = ["-a"]
        cmd = [
            "/usr/lib/linux-tools/6.8.0-124-generic/perf", "stat",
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
            logging.error("  [!] perf not found — CPU hardware counters disabled.")
            return False

        # Give perf a moment to fail on permissions
        time.sleep(0.5)
        if self._proc.poll() is not None:
            stderr_out = ""
            if self._proc.stderr:
                stderr_out = self._proc.stderr.read()
            if "Access" in stderr_out or "permission" in stderr_out.lower():
                logging.error(
                    "  [!] perf requires elevated privileges (perf_event_paranoid > 1).\n"
                    "      Run with sudo, or: echo 1 | sudo tee /proc/sys/kernel/perf_event_paranoid"
                )
            else:
                logging.error(f"  [!] perf exited early:\n{stderr_out[:300]}")
            return False

        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return True

    def _flush(self):
        """Move _pending into _latest, computing derived metrics."""
        data = dict(self._pending)
        instr  = data.get("perf_instructions")
        cycles = data.get("perf_cycles")
        if instr and cycles and cycles > 0:
            data["perf_ipc"] = round(instr / cycles, 4)
        else:
            data["perf_ipc"] = None

        cache_m = data.get("perf_cache-misses")
        cache_r = data.get("perf_cache-references")
        if cache_m is not None and cache_r and cache_r > 0:
            data["perf_cache_miss_pct"] = round(cache_m / cache_r * 100, 3)
        else:
            data["perf_cache_miss_pct"] = None

        branch_m = data.get("perf_branch-misses")
        branches = data.get("perf_branches")
        if branch_m is not None and branches and branches > 0:
            data["perf_branch_miss_pct"] = round(branch_m / branches * 100, 3)
        else:
            data["perf_branch_miss_pct"] = None

        # Vendor-specific cache columns
        if self.cpu_vendor == CPUVendor.INTEL:
            # L1 data cache
            data["perf_l1d_loads"]        = data.pop("perf_L1-dcache-loads", None)
            data["perf_l1d_load_misses"]  = data.pop("perf_L1-dcache-load-misses", None)

            l1_misses = data.get("perf_l1d_load_misses")
            l1_loads  = data.get("perf_l1d_loads")
            if l1_misses is not None and l1_loads and l1_loads > 0:
                data["perf_l1d_miss_pct"] = round(l1_misses / l1_loads * 100, 3)
            else:
                data["perf_l1d_miss_pct"] = None

            # L2 cache
            data["perf_l2_references"] = data.pop("perf_l2_rqsts.references", None)
            data["perf_l2_misses"]     = data.pop("perf_l2_rqsts.miss", None)

            l2_misses = data.get("perf_l2_misses")
            l2_refs   = data.get("perf_l2_references")
            if l2_misses is not None and l2_refs and l2_refs > 0:
                data["perf_l2_miss_pct"] = round(l2_misses / l2_refs * 100, 3)
            else:
                data["perf_l2_miss_pct"] = None

            # L3 / last-level cache
            data["perf_llc_load_misses"]  = data.pop("perf_LLC-load-misses", None)
            data["perf_llc_store_misses"] = data.pop("perf_LLC-store-misses", None)

        elif self.cpu_vendor == CPUVendor.AMD:

            if "perf_l1-dcache-load-misses" not in data:

                # This is the EPYC variant

                data["perf_l1d_load_misses"] = data.get("perf_L1-dcache-load-misses")
                data["perf_l1d_loads"]       = data.get("perf_L1-dcache-loads")

                del data["perf_L1-dcache-load-misses"]
                del data["perf_L1-dcache-loads"]

            else:

                data["perf_l1d_load_misses"] = data.get("perf_l1-dcache-load-misses")
                data["perf_l1d_loads"]       = data.get("perf_l1-dcache-loads")

                del data["perf_l1-dcache-load-misses"]
                del data["perf_l1-dcache-loads"]

            l1_misses = data.get("perf_l1d_load_misses")
            l1_loads  = data.get("perf_l1d_loads")

            if l1_misses is not None and l1_loads and l1_loads > 0:
                data["perf_l1d_miss_pct"] = round(l1_misses / l1_loads * 100, 3)
            else:
                data["perf_l1d_miss_pct"] = None

            # L2 cache.  AMD reports hits and misses separately, so total
            # accesses are derived as hits + misses.
            data["perf_l2_hits"]   = data.pop("perf_l2_cache_req_stat.ic_dc_hit_in_l2", None)
            data["perf_l2_misses"] = data.pop("perf_l2_cache_req_stat.ic_dc_miss_in_l2", None)

            l2_hits   = data.get("perf_l2_hits")
            l2_misses = data.get("perf_l2_misses")
            if l2_hits is not None and l2_misses is not None and (l2_hits + l2_misses) > 0:
                data["perf_l2_miss_pct"] = round(l2_misses / (l2_hits + l2_misses) * 100, 3)
            else:
                data["perf_l2_miss_pct"] = None

        elif self.cpu_vendor == CPUVendor.ARM:
            # L1 data cache ('refill' == miss, 'cache' == access)
            data["perf_l1d_accesses"] = data.pop("perf_l1d_cache", None)
            data["perf_l1d_refills"]  = data.pop("perf_l1d_cache_refill", None)

            l1_refills  = data.get("perf_l1d_refills")
            l1_accesses = data.get("perf_l1d_accesses")
            if l1_refills is not None and l1_accesses and l1_accesses > 0:
                data["perf_l1d_miss_pct"] = round(l1_refills / l1_accesses * 100, 3)
            else:
                data["perf_l1d_miss_pct"] = None

            # L2 cache
            data["perf_l2d_accesses"] = data.pop("perf_l2d_cache", None)
            data["perf_l2d_refills"]  = data.pop("perf_l2d_cache_refill", None)

            l2_refills  = data.get("perf_l2d_refills")
            l2_accesses = data.get("perf_l2d_accesses")
            if l2_refills is not None and l2_accesses and l2_accesses > 0:
                data["perf_l2d_miss_pct"] = round(l2_refills / l2_accesses * 100, 3)
            else:
                data["perf_l2d_miss_pct"] = None

        with self._lock:
            self._latest = data

    def _reader(self):
        if not self._proc or not self._proc.stderr:
            logging.error("No stderr stream from perf")
            return
        
        # perf reports problems (unsupported events, read errors, ...) on the
        # same stream as the counts, so surface them instead of dropping them.
        warned_events: set[str] = set()
        unparsed_logged = 0

        try:
            for line in self._proc.stderr:
                m = self._LINE_RE.match(line)
                if not m:
                    if line.strip() and not line.lstrip().startswith("#") and unparsed_logged < 20:
                        logger.warning(f"  [!] perf: {line.rstrip()}")
                        unparsed_logged += 1
                    continue
                ts, raw_val, raw_event = m.group(1), m.group(2), m.group(3)
                if raw_val.startswith("<") and raw_event not in warned_events:
                    logger.warning(f"  [!] perf event '{raw_event}' is {raw_val}")
                    warned_events.add(raw_event)
                event = self._normalize_event(raw_event)
                if event.removeprefix(self.PREFIX) not in self.EVENTS:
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
        except (ValueError, AttributeError) as e:
            logging.error(f"No stderr stream from perf, error: {e}")
            # Handle cases where stderr is closed or process terminated

    def get(self) -> dict:
        with self._lock:
            return dict(self._latest)

    def stop(self) -> bool:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
                return True
            except subprocess.TimeoutExpired:
                self._proc.kill()
        return False
