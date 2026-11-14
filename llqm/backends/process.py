"""Process-isolated execution of ``python`` CPU tasks with per-task usage.

Each worker process runs one task at a time, so the worker's resource usage
over a task belongs to that task alone. That makes CPU time and peak memory
attributable, which the in-process ``LocalAdapter`` cannot do:

- CPU time is the worker's user plus system time over the task, plus that of
  child processes the task started and waited for (for example, a library's
  own process pool). It is observed.
- Peak memory is the worker's peak resident set during the task, read from
  ``/proc/self/status`` after resetting the peak through
  ``/proc/self/clear_refs`` (Linux). It is observed only when the task
  started no child processes, whose memory it would miss, and otherwise
  unavailable.

Payload transfer contract: the operation and its resolved inputs are
pickled to the worker, and the returned mapping of outputs is pickled back,
so operations must be picklable callables (module-level functions or
``functools.partial`` of them) and outputs picklable values. A task that
cannot be pickled is rejected at submission. Workers are spawned, not
forked, so they never inherit the runtime's threads or locks.

Tasks are routed here by requesting the ``process.isolated`` capability in
``ResourceRequirements.capabilities``; untagged CPU tasks can also run here
when this is the first compatible backend registered.
"""

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import UTC, datetime
import multiprocessing
import os
import pickle
import resource
from time import perf_counter
from typing import Any

from llqm.backends.adapter import ExecutionReport, PooledAdapter
from llqm.backends.base import PYTHON_CPU, BackendDescription
from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.validation import validate_nonempty_string, validate_positive_integer
from llqm.core.artifact import Artifact
from llqm.core.result import ResourceUsage
from llqm.core.task import Task

__all__ = ["ProcessAdapter", "PROCESS_ISOLATED", "REPORTS_CPU_TIME"]

PROCESS_ISOLATED = "process.isolated"
REPORTS_CPU_TIME = "usage.cpu_time"


def _cpu_seconds(who: int) -> float:
    usage = resource.getrusage(who)
    return usage.ru_utime + usage.ru_stime


def _reset_peak() -> bool:
    """Reset this process's peak RSS; return whether the platform supports it."""
    try:
        with open("/proc/self/clear_refs", "w") as handle:
            handle.write("5")
        return True
    except OSError:
        return False


def _peak_rss_bytes() -> int | None:
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _run_in_worker(operation: Any, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Run one operation in a worker and measure it (executes in the worker process)."""
    resettable = _reset_peak()
    cpu, children = _cpu_seconds(resource.RUSAGE_SELF), _cpu_seconds(resource.RUSAGE_CHILDREN)
    started_at, wall = datetime.now(UTC), perf_counter()
    outputs = operation(**kwargs)
    wall = perf_counter() - wall
    finished_at = datetime.now(UTC)
    cpu = _cpu_seconds(resource.RUSAGE_SELF) - cpu
    children = _cpu_seconds(resource.RUSAGE_CHILDREN) - children
    if not isinstance(outputs, Mapping):
        raise TypeError("python operations must return a mapping of output names to payloads")
    peak = _peak_rss_bytes() if resettable else None
    return dict(outputs), {"cpu_s": cpu, "children_cpu_s": children, "peak_rss_bytes": peak,
                           "wall_s": wall, "started_at": started_at, "finished_at": finished_at,
                           "pid": os.getpid()}


def _warm_up() -> int:
    return os.getpid()


class ProcessAdapter(PooledAdapter):
    """Run ``python`` CPU tasks in spawned worker processes, one task per worker at a time.

    ``max_workers`` bounds the concurrent tasks (default min(4, CPUs)).
    ``preload`` lists modules each worker imports at start-up (for example
    ``qiskit``), so start-up cost is not charged to the first task. The
    backend advertises ``process.isolated`` and ``usage.cpu_time``.
    """

    def __init__(self, *, backend_id: str = "local-process", max_workers: int | None = None,
                 preload: tuple[str, ...] = ()) -> None:
        """Create the worker pool; workers start on first use."""
        validate_nonempty_string(backend_id, "backend_id")
        if max_workers is None:
            max_workers = min(4, os.cpu_count() or 1)
        validate_positive_integer(max_workers, "max_workers")
        super().__init__(max_concurrency=max_workers, thread_name_prefix=f"llqm-{backend_id}")
        self._pool_args = (max_workers, tuple(preload))
        self._processes = self._new_pool()
        self._description = BackendDescription(
            backend_id=backend_id, provider="llqm.process", task_types=(PYTHON_CPU,),
            capabilities=(PROCESS_ISOLATED, REPORTS_CPU_TIME),
            metadata={"max_workers": max_workers, "start_method": "spawn", "preload": list(preload)},
        )

    def _new_pool(self) -> ProcessPoolExecutor:
        workers, preload = self._pool_args
        return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_preload, initargs=(preload,))

    @property
    def description(self) -> BackendDescription:
        """Return the process backend description."""
        return self._description

    def _validate(self, task: Task, inputs: Mapping[str, Artifact]) -> None:
        """Require every input and a picklable operation and inputs."""
        missing = set(task.input_refs) - set(inputs)
        if missing:
            raise ValueError(f"missing input artifacts: {sorted(missing)}")
        try:
            pickle.dumps(task.operation)
            pickle.dumps({name: inputs[name].data for name in task.input_refs})
        except Exception as exc:
            raise TypeError(f"process-isolated tasks need picklable operations and inputs: {exc}") from exc

    def _execute(self, task: Task, inputs: Mapping[str, Artifact]) -> ExecutionReport:
        """Run the task in a worker and convert its measurements to usage evidence."""
        kwargs = {name: inputs[name].data for name in task.input_refs}
        pool = self._processes
        try:
            outputs, measured = pool.submit(_run_in_worker, task.operation, kwargs).result()
        except BrokenProcessPool:
            # A worker died (for example, killed for memory); later tasks get a fresh pool.
            with self._lock:
                if self._processes is pool:
                    self._processes = self._new_pool()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        cpu = measured["cpu_s"] + measured["children_cpu_s"]
        peak = measured["peak_rss_bytes"]
        memory = (Measurement(value=peak, status=MeasurementStatus.OBSERVED)
                  if peak is not None and measured["children_cpu_s"] == 0 else Measurement())
        return ExecutionReport(
            outputs=outputs,
            usage=ResourceUsage(cpu_time_s=Measurement(value=cpu, status=MeasurementStatus.OBSERVED),
                                peak_memory_bytes=memory),
            execution_time_s=Measurement(value=measured["wall_s"], status=MeasurementStatus.OBSERVED),
            started_at=measured["started_at"], finished_at=measured["finished_at"],
            metadata={"worker_pid": measured["pid"], "worker_cpu_time_s": measured["cpu_s"],
                      "children_cpu_time_s": measured["children_cpu_s"],
                      "memory_note": ("worker peak RSS during the task" if memory.value is not None else
                                      "unavailable: the task started child processes or the platform "
                                      "cannot reset the peak")},
        )

    def shutdown(self, *, wait: bool = True, cancel_pending: bool = False) -> None:
        """Stop accepting work, then stop the workers."""
        super().shutdown(wait=wait, cancel_pending=cancel_pending)
        self._processes.shutdown(wait=wait, cancel_futures=cancel_pending)


def _preload(modules: tuple[str, ...]) -> None:
    import importlib

    for module in modules:
        importlib.import_module(module)
