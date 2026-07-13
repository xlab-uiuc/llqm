"""
Gathers stats on a specific process via psutil
"""

import os

import psutil

from .base import BaseProfiler

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class PSUtilCollector(BaseProfiler):
    """
    Collects stats on the given process via the psutil module.
    """

    def __init__(self, pid: int | None, include_children: bool) -> None:

        assert(pid is not None), "The PID value for PSUTIL can't be none"
        # PID of the process to collect stats of        
        self.pid: int = pid

        # Determines if we should collect stats on child processes
        self.include_children: bool = include_children

        # Persistent process instance to utilize
        self._process: psutil.Process | None  = None

        # Dictionary of child processes to manage 
        self._child_procs: dict[int, psutil.Process] = {}

    def start(self) -> bool:
        """We ensure psutil is found and we can attach to the process"""
        if HAS_PSUTIL:
            assert psutil is not None
            if self.pid is not None:
                try:
                    proc = psutil.Process(self.pid)
                    self._process = proc
                    proc.cpu_percent(interval=None)
                except psutil.NoSuchProcess:
                    return False
            else:
                psutil.cpu_percent(interval=None)

            # Prime per-core sampling — psutil keeps separate internal state
            # for percpu=True vs the aggregate call above, so it must be
            # initialized independently for the first delta to be meaningful.
            psutil.cpu_percent(interval=None, percpu=True)

            return True

        return False

    def stop(self) -> bool:
        """Stub function for compatibility, we always stop correctly"""
        return True

    def get(self) -> dict:
        """
        Gets the current stats from the process we are focused on

        Returns:
            dict: Dictionary of process stats
        """

        row: dict = {}
        freq = psutil.cpu_freq()
        row["cpu_freq_mhz"]       = round(freq.current, 1) if freq else None
        row["cpu_count_logical"]  = psutil.cpu_count(logical=True)
        row["cpu_count_physical"] = psutil.cpu_count(logical=False)

        # Per-core utilization (system-wide, regardless of PID targeting)
        per_core = psutil.cpu_percent(interval=None, percpu=True)
        for idx, util in enumerate(per_core):
            row[f"cpu{idx}_util_pct"] = util

        if self.pid is not None:
            try:
                # Reuse persistent Process objects so cpu_percent() deltas work
                if self._process is None:
                    self._process = psutil.Process(self.pid)

                procs = [self._process]
                if self.include_children:
                    # When sampling from a separate process (the profiler is
                    # forked as a child of the target), the target's process
                    # tree contains the sampler itself plus the perf/pcm
                    # subprocesses it owns. Exclude that subtree so we don't
                    # attribute the profiler's own CPU/RAM to the workload.
                    excluded: set[int] = set()
                    if os.getpid() != self.pid:
                        own = psutil.Process()
                        excluded.add(own.pid)
                        try:
                            excluded.update(c.pid for c in own.children(recursive=True))
                        except psutil.NoSuchProcess:
                            pass
                    try:
                        live_children = {
                            c.pid: c for c in self._process.children(recursive=True)
                            if c.pid not in excluded
                        }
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
