"""
Profiler that utilizes metrics from the linux perf program. 
"""

import logging
import subprocess
import re
import threading
import time

from .utils import CPUVendor, detect_cpu_vendor, hybrid_cpu_pmus, perf_binary
from .base import BaseProfiler

logger = logging.getLogger(__name__)
class PerfStatCollector(BaseProfiler):
    """
    Runs 'perf stat -I <ms> -a' in the background and exposes the latest
    interval's hardware counters via get().
    The goal is to be relatively vendor agnostic,
    so if you want something specific you should look at the profilers
    that hook into vendor specific tools.

    IPC is the headline metric here: it is derived in _flush() from the
    'instructions' and 'cycles' core PMCs, which are architectural on every
    vendor, so perf is the portable IPC source (PCM and uProf provide their own,
    system-wide, as a cross-check).  Because it is load-bearing, start() probes
    those two events before trusting the run and _flush() complains if IPC stays
    null, rather than letting an empty column pass unnoticed.

    Note: system-wide (-a) requires perf_event_paranoid <= 1 or root.
    """

    # Prefix for all collected metrics
    PREFIX = "perf_"

    # The two events IPC is derived from.  Architectural on Intel, AMD and ARM,
    # and listed first so they get counter slots before the optional cache
    # events if the kernel has to multiplex.
    _IPC_EVENTS = ("instructions", "cycles")

    # Common events supported on both Intel and AMD
    _BASE_EVENTS = [
        *_IPC_EVENTS,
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
        # instructions/cycles kept split per core-type PMU, for per-PMU IPC.
        self._pending_pmu: dict[str, dict[str, int]] = {}
        self._pending_ts: str | None = None
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self.cpu_vendor = detect_cpu_vendor()
        self._perf_bin = perf_binary()

        # Hybrid CPUs report every event once per core type.  perf_ipc stays the
        # aggregate (total instructions / total cycles) so existing plots keep
        # working, but that figure spans different clock domains, so each PMU
        # also gets its own IPC column.
        self._pmus = hybrid_cpu_pmus()

        # Tracks whether IPC is actually landing, so a silently-empty column
        # gets reported once instead of never.
        self._ipc_null_streak = 0
        self._ipc_warned = False
        self._ipc_seen = False

        # Pre-populate _latest with the expected output keys so that get()
        # returns a properly-keyed dict before the first _flush().  This
        # ensures the CSV DictWriter schema includes perf columns from the
        # very first row.
        self._latest: dict = {self.PREFIX + e: None for e in self._BASE_EVENTS}
        self._latest.update({"perf_ipc": None, "perf_cache_miss_pct": None, "perf_branch_miss_pct": None})
        for pmu in self._pmus:
            self._latest[f"perf_ipc_{pmu}"] = None
            self._latest[f"perf_instructions_{pmu}"] = None
            self._latest[f"perf_cycles_{pmu}"] = None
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
    def _split_event(raw: str) -> tuple[str | None, str]:
        """
        'cpu_core/instructions/u'  →  ('cpu_core', 'perf_instructions')
        'instructions:u'           →  (None, 'perf_instructions')
        """
        if "/" in raw:
            parts = raw.split("/")
            return parts[0], PerfStatCollector.PREFIX + parts[1]
        return None, PerfStatCollector.PREFIX + raw.split(":")[0]

    def _scope_args(self) -> list[str]:
        """perf's target selection: a single PID (plus its future children,
        which perf_event inherits) or the whole system."""
        if self._pid is not None:
            return ["-p", str(self._pid)]
        return ["-a"]

    def _probe_ipc_events(self) -> bool:
        """
        Checks that this machine can count 'instructions' and 'cycles' at all.

        Runs a throwaway 'perf stat' over a trivial command (own-process scope,
        which needs no privileges) and looks for both event names in the output.
        A '<not counted>' result still counts as supported — that only means the
        target was idle — whereas '<not supported>' or a missing line means the
        PMU is unavailable, which is what we want to shout about.  Kernels in
        VMs and containers frequently withhold the core PMCs entirely.

        Returns:
            bool: True if both IPC events are supported.
        """
        if not self._perf_bin:
            return False
        try:
            proc = subprocess.run(
                [self._perf_bin, "stat", "-e", ",".join(self._IPC_EVENTS),
                 "--", "sh", "-c", ":"],
                capture_output=True,
                timeout=10,
                check=False,
                text=True,
            )
        except (OSError, subprocess.SubprocessError) as e:
            logger.warning(f"  [!] Could not probe perf IPC events: {e}")
            return False

        out = proc.stdout + proc.stderr
        missing = [
            ev for ev in self._IPC_EVENTS
            if not re.search(rf"\b{re.escape(ev)}\b", out)
               or re.search(rf"<not supported>\s+\S*{re.escape(ev)}", out)
        ]
        if missing:
            logger.error(
                f"  [!] perf cannot count {', '.join(missing)} on this machine — "
                "IPC will be unavailable.\n"
                "      Hardware PMCs are commonly hidden inside VMs/containers; "
                "on a VM the host must expose a vPMU."
            )
            return False
        return True

    def start(self) -> bool:

        if not self._perf_bin:
            logger.error(
                "  [!] perf not found — CPU hardware counters (including IPC) disabled.\n"
                "      Install it (Debian/Ubuntu: linux-tools-$(uname -r), Arch: perf), "
                "or point QEM_PERF_BIN at the binary."
            )
            return False

        logger.debug(f"Using perf binary: {self._perf_bin}")

        # Report a missing PMU up front; keep going regardless, since the other
        # counters are still worth having.
        self._probe_ipc_events()

        scope_args = self._scope_args()
        cmd = [
            self._perf_bin, "stat",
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
            logger.error(
                f"  [!] perf vanished at {self._perf_bin} — CPU hardware counters disabled."
            )
            return False

        # Give perf a moment to fail on permissions
        time.sleep(0.5)
        if self._proc.poll() is not None:
            stderr_out = ""
            if self._proc.stderr:
                stderr_out = self._proc.stderr.read()
            if "Access" in stderr_out or "permission" in stderr_out.lower():
                scope = "system-wide (-a)" if self._pid is None else f"PID {self._pid}"
                logger.error(
                    f"  [!] perf cannot profile {scope} — elevated privileges required "
                    "(perf_event_paranoid > 1). IPC and all other counters are disabled.\n"
                    "      Run with sudo, or: echo 1 | sudo tee /proc/sys/kernel/perf_event_paranoid"
                )
            else:
                logger.error(f"  [!] perf exited early:\n{stderr_out[:300]}")
            return False

        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return True

    # Consecutive null-IPC intervals tolerated before saying something.  An idle
    # target legitimately reports nothing, so a couple of blanks are normal.
    _IPC_NULL_TOLERANCE = 5

    def _check_ipc_health(self, ipc: float | None):
        """
        Warns once if IPC never materialises.

        IPC is the metric these runs are built around, and an absent counter
        looks exactly like an idle workload in the CSV: a column of blanks.  A
        single warning distinguishes them while the run is still going, instead
        of at analysis time.
        """
        if ipc is not None:
            self._ipc_seen = True
            self._ipc_null_streak = 0
            return

        self._ipc_null_streak += 1
        if self._ipc_warned or self._ipc_null_streak < self._IPC_NULL_TOLERANCE:
            return

        self._ipc_warned = True
        if self._ipc_seen:
            logger.warning(
                f"  [!] perf_ipc has been empty for {self._ipc_null_streak} intervals "
                "— the target may be idle or no longer scheduled."
            )
        else:
            target = "the system" if self._pid is None else f"PID {self._pid}"
            logger.error(
                f"  [!] perf_ipc has never been populated after "
                f"{self._ipc_null_streak} intervals: instructions/cycles are not "
                f"counting for {target}.\n"
                "      Check that the profiled PID is alive and doing work, and that "
                "perf_event_paranoid allows counting it."
            )

    def _flush(self):
        """Move _pending into _latest, computing derived metrics."""
        data = dict(self._pending)
        instr  = data.get("perf_instructions")
        cycles = data.get("perf_cycles")
        if instr and cycles and cycles > 0:
            data["perf_ipc"] = round(instr / cycles, 4)
        else:
            data["perf_ipc"] = None

        # Per-core-type IPC on hybrid CPUs.  The aggregate above divides summed
        # instructions by summed cycles across P/E/LP cores, which is the usual
        # definition but blends core types running at different frequencies;
        # these columns let a run be attributed to the core type that did the work.
        for pmu in self._pmus:
            per = self._pending_pmu.get(pmu, {})
            p_instr  = per.get("perf_instructions")
            p_cycles = per.get("perf_cycles")
            data[f"perf_instructions_{pmu}"] = p_instr
            data[f"perf_cycles_{pmu}"] = p_cycles
            if p_instr and p_cycles and p_cycles > 0:
                data[f"perf_ipc_{pmu}"] = round(p_instr / p_cycles, 4)
            else:
                data[f"perf_ipc_{pmu}"] = None

        self._check_ipc_health(data["perf_ipc"])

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
            logger.error("No stderr stream from perf")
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

                # '<not supported>' means the PMU lacks the event and it will
                # never arrive, which is worth a warning.  '<not counted>' only
                # means nothing ran on that PMU this interval — routine for a
                # PID-scoped run on a hybrid CPU, where most core types sit idle,
                # so it stays at debug level.  IPC specifically is tracked by
                # _check_ipc_health(), which can tell a dead counter from an idle
                # target by whether IPC ever appeared.
                if raw_val.startswith("<") and raw_event not in warned_events:
                    warned_events.add(raw_event)
                    if "not supported" in raw_val:
                        logger.warning(f"  [!] perf event '{raw_event}' is {raw_val}")
                    else:
                        logger.debug(f"perf event '{raw_event}' is {raw_val}")

                pmu, event = self._split_event(raw_event)
                if event.removeprefix(self.PREFIX) not in self.EVENTS:
                    continue

                # New timestamp → flush the previous interval
                if self._pending_ts is not None and ts != self._pending_ts:
                    self._flush()
                    self._pending = {}
                    self._pending_pmu = {}

                self._pending_ts = ts
                try:
                    val = int(raw_val.replace(",", ""))
                except ValueError:
                    val = None

                # Keep the IPC inputs split per core type before they are summed.
                if (
                    val is not None
                    and pmu in self._pmus
                    and event.removeprefix(self.PREFIX) in self._IPC_EVENTS
                ):
                    per = self._pending_pmu.setdefault(pmu, {})
                    per[event] = per.get(event, 0) + val

                # Accumulate across CPU clusters (hybrid CPUs emit one line per cluster)
                if event in self._pending and self._pending[event] is not None:
                    if val is not None:
                        self._pending[event] += val
                else:
                    self._pending[event] = val
        except (ValueError, AttributeError) as e:
            logger.error(f"No stderr stream from perf, error: {e}")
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
