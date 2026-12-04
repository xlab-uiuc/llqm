"""Logging setup and run-level resource telemetry.

``configure_logging`` sets up the runtime's logging once. ``RunTelemetry``
samples resource usage for a whole experiment run on a background thread.
Its samples describe the run, never an individual task: the LLQM process
runs many tasks and handlers concurrently, so process-wide totals cannot be
charged to any one of them. Per-task CPU time and memory come only from
process-isolated tasks (``backends.process``).

Every metric carries its scope:

- ``process_tree``: this process and its descendants (psutil CPU percent
  summed over the tree, resident memory summed, so shared pages can be
  counted more than once), or perf counters with inheritance;
- ``system``: the whole host (per-core utilisation, memory);
- ``device``: a GPU, from ``nvidia-smi``.

A collector that cannot run (missing tool, insufficient permission) is
reported as unavailable with its reason instead of producing empty or zero
values. Each sample carries a UTC timestamp and the elapsed monotonic time
since the run started, so it can be joined with task timings, and covers the
interval ending at its timestamp.
"""

from __future__ import annotations

import csv
import logging
import math
import multiprocessing
import os
import shutil
import subprocess
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import UTC, datetime
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from time import monotonic
from types import ModuleType
from typing import Any

from llqm.common.types import JSONObject

__all__ = ["configure_logging", "RunTelemetry", "PsutilCollector", "PerfCollector", "NvidiaSmiCollector",
           "telemetry_stats"]


def configure_logging(level: str = "WARNING") -> None:
    """Configure root logging once with LLQM's message format."""
    logging.basicConfig(level=level.upper(), format="%(levelname)s %(name)s: %(message)s")


def telemetry_stats(samples: Sequence[JSONObject]) -> JSONObject:
    """Summarise samples as legacy ``plot_profiles`` did, with missing data left as None.

    Returns the duration, peak and mean process-tree RSS and CPU percent,
    and, when perf counted them, total instructions, cache misses, and
    misses per thousand instructions.
    """
    def column(name):
        return [s[name] for s in samples if s.get(name) is not None]

    rss, cpu = column("process_tree.rss_bytes"), column("process_tree.cpu_percent")
    ins, misses = column("process_tree.perf_instructions"), column("process_tree.perf_cache-misses")
    stats = {"num_samples": len(samples), "duration_s": samples[-1]["elapsed_s"] if samples else None,
             "peak_rss_bytes": max(rss) if rss else None, "mean_rss_bytes": sum(rss) / len(rss) if rss else None,
             "mean_cpu_percent": sum(cpu) / len(cpu) if cpu else None,
             "instructions": sum(ins) if ins else None, "cache_misses": sum(misses) if misses else None}
    stats["mpki"] = (1000 * stats["cache_misses"] / stats["instructions"]
                     if stats["instructions"] and stats["cache_misses"] is not None else None)
    return stats


def _sampler(collectors: list[_Collector], pid: int, interval: float, started: float, connection: Connection) -> None:
    """
    Runs a number of collectors and sends data over a connection.

    We continuously iterate over a number of collectors and continuously
    update a record of the collected data.
    Once we have received a stop signal then we finish and send the collected data over the connection.

    Args:
        collectors (list[_Collector]): List of collectors to run
        pid (int): The process id of the process to collect data from
        interval (float): The interval in seconds between each collection
        started (float): The time the collection started, used to calculate elapsed time
        connection (Connection): The connection to send the collected data over
    """

    status, active = {}, []
    for collector in collectors:
        try:
            reason = collector.start(pid, interval)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        status[collector.name] = {"scope": collector.scope, "available": reason is None, "reason": reason}
        if reason is None:
            active.append(collector)
    connection.send(("ready", status))
    samples = []
    while not connection.poll(interval):
        record = {"timestamp": datetime.now(UTC).isoformat(), "elapsed_s": monotonic() - started}
        for collector in active:
            try:
                record.update(collector.sample())
            except Exception:
                pass
        samples.append(record)
    for collector in active:
        reason = collector.stop()
        if reason is not None:
            status[collector.name].update(available=False, reason=reason)
    connection.send(("samples", samples, status))


class _Collector(ABC):
    """A source of scoped metrics; ``start`` returns None or the reason it is unavailable."""

    name = "collector"
    scope = "process_tree"

    @abstractmethod
    def start(self, pid: int, interval_s: float) -> str | None:
        return None

    @abstractmethod
    def sample(self) -> dict[str, float | None]:
        return {}

    @abstractmethod
    def stop(self) -> str | None:
        """Stop the collector and return a reason if it could not collect data."""
        return None


class PsutilCollector(_Collector):
    """Process-tree CPU percent and RSS, plus system per-core utilization and memory."""

    name = "psutil"

    def stop(self) -> str | None:
        self._procs.clear()
        return None

    def start(self, pid: int, interval_s: float) -> str | None:
        try:
            import psutil
        except ImportError:
            return "psutil is not installed"
        self._psutil: ModuleType = psutil
        self._root = psutil.Process(pid)
        self._procs: dict[int, Any] = {}
        self._root.cpu_percent(None)
        psutil.cpu_percent(None, percpu=True)
        return None

    def sample(self) -> dict[str, float | None]:
        psutil = self._psutil
        try:
            own = {os.getpid(), *(c.pid for c in psutil.Process().children(recursive=True))}
            # The sampler (and the perf process it owns) are not part of the measured run.
            tree = [p for p in (self._root, *self._root.children(recursive=True)) if p.pid not in own]
        except psutil.NoSuchProcess:
            return {}
        cpu = rss = 0.0
        alive = {}
        for proc in tree:
            known = self._procs.get(proc.pid, proc)
            try:
                value = known.cpu_percent(None)
                rss += known.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            # A process's first reading has no interval; it is not counted as zero use.
            if proc.pid in self._procs or proc is self._root:
                cpu += value
            alive[proc.pid] = known
        self._procs = alive
        memory = psutil.virtual_memory()
        cores = psutil.cpu_percent(None, percpu=True)
        data = {"process_tree.cpu_percent": cpu, "process_tree.rss_bytes": rss,
                "process_tree.num_processes": float(len(alive)),
                "system.cpu_percent": sum(cores) / len(cores), "system.memory_used_bytes": float(memory.used)}
        data.update({f"system.core{i}_percent": value for i, value in enumerate(cores)})
        return data


class PerfCollector(_Collector):
    """``perf stat`` counters for the process tree (counters are inherited by children).

    Counts are per perf interval and, when perf multiplexes events, are
    perf's scaled estimates; the multiplexing fraction is recorded. A run
    with no usable counters is reported as unavailable when collection stops.
    """

    PERF_EVENTS = ("instructions", "cycles", "cache-references", "cache-misses", "branches", "branch-misses")
    name = "perf"

    def __init__(self, events: Sequence[str] = PERF_EVENTS, executable: str | None = None) -> None:
        self._events = tuple(events)
        self._executable = executable or shutil.which("perf")
        self._latest: dict[str, float | None] = {}

    def start(self, pid: int, interval_s: float) -> str | None:
        self._lock = threading.Lock()
        self._latest = {}
        self._counted = False
        self._diagnostics: list[str] = []
        if self._executable is None:
            return "perf is not on PATH"
        command = [self._executable, "stat", "--no-big-num",
                   "-I", str(max(10, int(interval_s * 1000))), "-x", ",",
                   "-p", str(pid), "-e", ",".join(self._events)]
        self._proc = subprocess.Popen(command, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                      text=True, env={**os.environ, "LC_ALL": "C"})
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        try:
            self._proc.wait(0.5)
        except subprocess.TimeoutExpired:
            return None
        self.stop()
        return f"perf exited: {'; '.join(self._diagnostics) or self._proc.returncode}"

    def _read(self) -> None:

        if self._proc.stderr is None:
            # Just do nothing if stderr is not available
            return

        for line in self._proc.stderr:
            parts = [part.strip() for part in line.split(",")]
            try:
                float(parts[0])  # Counter records begin with the interval timestamp.
                if len(parts) < 4 or not parts[3]:
                    raise ValueError
            except ValueError:
                if line.strip() and not line.lstrip().startswith("#"):
                    self._diagnostics = (self._diagnostics + [line.strip()[:200]])[-3:]
                continue
            value, event = parts[1], parts[3]
            running = parts[5] if len(parts) > 5 else ""
            with self._lock:
                try:
                    count = float(value)
                    if not math.isfinite(count) or count < 0:
                        raise ValueError
                except ValueError:
                    count = None  # Includes <not supported> and <not counted>.
                self._latest[f"process_tree.perf_{event}"] = count
                self._counted |= count is not None
                if running:
                    try:
                        self._latest[f"process_tree.perf_{event}_running_pct"] = float(running)
                    except ValueError:
                        pass

    def sample(self) -> dict[str, float | None]:
        with self._lock:
            data = dict(self._latest)
        ins, cyc = data.get("process_tree.perf_instructions"), data.get("process_tree.perf_cycles")
        if ins and cyc:
            data["process_tree.perf_ipc"] = ins / cyc
        return data

    def stop(self) -> str | None:
        """Stop perf and distinguish a running process from usable counters."""
        proc = getattr(self, "_proc", None)
        if proc is None:
            return "perf did not start"
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5)
        self._reader.join(5)
        proc.stderr.close()
        if not self._counted:
            detail = "; ".join(self._diagnostics)
            return "perf produced no usable counters" + (f": {detail}" if detail else "")
        return None


class NvidiaSmiCollector(_Collector):
    """Device-wide GPU utilisation, memory, and power from ``nvidia-smi``."""

    name = "nvidia_smi"
    scope = "device"
    _FIELDS = ("index", "utilization.gpu", "utilization.memory", "memory.used", "power.draw")

    def start(self, pid: int, interval_s: float) -> str | None:

        path = shutil.which("nvidia-smi")
        if path is None:
            return "nvidia-smi is not on PATH"

        self._executable: str = str(path)
        return None

    def sample(self) -> dict[str, float | None]:
        try:
            out = subprocess.run([self._executable, f"--query-gpu={','.join(self._FIELDS)}",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                 timeout=5, check=True).stdout
        except (subprocess.SubprocessError, OSError):
            return {}
        data = {}
        for line in out.strip().splitlines():
            index, *values = [v.strip() for v in line.split(",")]
            for name, value in zip(self._FIELDS[1:], values, strict=False):
                try:
                    data[f"device.gpu{index}_{name}"] = float(value)
                except ValueError:
                    data[f"device.gpu{index}_{name}"] = None
        return data

    def stop(self) -> str | None:
        return None


class RunTelemetry:
    """Sample run-level telemetry from a separate process while a run executes.

    Sampling runs in a spawned process so that work holding the Python GIL
    in this process cannot starve it. Use as a context manager around an
    experiment run. ``samples`` holds one record per interval;
    ``collectors`` reports each collector's scope and whether it ran or
    why it was unavailable. Availability is updated when collection stops,
    since starting a tool does not guarantee that it can collect measurements.
    """

    def __init__(self, collectors: Sequence[_Collector] | None = None, *, interval_s: float = 1.0,
                 pid: int | None = None) -> None:
        self._collectors = list(collectors) if collectors is not None else [PsutilCollector()]
        self._interval = interval_s
        self._pid = os.getpid() if pid is None else pid
        self.samples: list[JSONObject] = []
        self.collectors: dict[str, JSONObject] = {}

        self._process: BaseProcess | None = None
        self._started: float
        self.started_at: datetime

    def __enter__(self) -> RunTelemetry:
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()

    def start(self) -> None:
        """Start the sampling process once its collectors are ready."""

        self._started = monotonic()
        self.started_at = datetime.now(UTC)
        context = multiprocessing.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(target=_sampler, name="llqm-telemetry", daemon=True,
                                        args=(self._collectors, self._pid, self._interval, self._started, child))
        self._process.start()
        # Only the sampler keeps its end open, so its exit reaches recv() as EOFError.
        child.close()
        try:
            kind, self.collectors = self._connection.recv()
        except EOFError:
            self._process.join(10)
            code = self._process.exitcode
            self._process = None
            raise RuntimeError(f"telemetry sampler exited before it was ready (exit code {code})") from None

    def stop(self) -> None:
        """Stop sampling and collect the samples.

        If the sampler exited during the run, its samples are lost, so every
        collector is reported unavailable with the exit code.
        """
        if self._process is None:
            return
        try:
            self._connection.send("stop")
            kind, self.samples, self.collectors = self._connection.recv()
        except (EOFError, BrokenPipeError):
            self._process.join(10)
            reason = f"telemetry sampler exited during the run (exit code {self._process.exitcode})"
            self.samples = []
            for status in self.collectors.values():
                status.update(available=False, reason=reason)
        self._process.join(10)
        self._process = None

    def describe(self) -> JSONObject:
        """Return collectors, sampling settings, and samples as JSON."""
        return {"started_at": self.started_at.isoformat(), "interval_s": self._interval, "pid": self._pid,
                "collectors": {**self.collectors}, "samples": [*self.samples]}

    def write_csv(self, path: str) -> None:
        """Write samples as CSV with the union of all metric columns."""
        columns = list(dict.fromkeys(key for sample in self.samples for key in sample))
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.samples)
