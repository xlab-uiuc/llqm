"""Local classical execution of ``python`` CPU tasks on a bounded thread pool.

Output contract for the CPU/``python`` interface: the operation is called
with each input name bound to its artifact's ``data`` and returns a mapping
from output names to raw payloads. The task's ``expected_outputs`` declares
which names it must return; JobContext rejects a mismatch.
"""

from collections.abc import Mapping
from datetime import UTC, datetime
import os
from time import perf_counter, thread_time

from llqm.backends.adapter import ExecutionReport, PooledAdapter
from llqm.backends.base import PYTHON_CPU, BackendDescription
from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.validation import validate_nonempty_string
from llqm.core.artifact import Artifact
from llqm.core.result import ResourceUsage
from llqm.core.task import Task

__all__ = ["LocalAdapter"]


class LocalAdapter(PooledAdapter):
    """Run Python callables for CPU tasks in this process.

    CPU time is reported as unavailable: an operation may use helper
    threads (for example, inside an SDK), so the calling thread's CPU time is
    an incomplete total. It is kept in metadata as a labelled lower bound.
    Execution wall time is observed. Host memory is not measured.
    """

    def __init__(self, *, backend_id: str = "local", max_concurrency: int | None = None) -> None:
        """Create the adapter; concurrency defaults to min(4, CPU count)."""
        validate_nonempty_string(backend_id, "backend_id")
        if max_concurrency is None:
            max_concurrency = min(4, os.cpu_count() or 1)
        super().__init__(max_concurrency=max_concurrency, thread_name_prefix=f"llqm-{backend_id}")
        self._description = BackendDescription(
            backend_id=backend_id, provider="llqm.local", task_types=(PYTHON_CPU,),
            metadata={"max_concurrency": max_concurrency},
        )

    @property
    def description(self) -> BackendDescription:
        """Return the local CPU backend description."""
        return self._description

    def _validate(self, task: Task, inputs: Mapping[str, Artifact]) -> None:
        """Require an artifact for every declared input name."""
        missing = set(task.input_refs) - set(inputs)
        if missing:
            raise ValueError(f"missing input artifacts: {sorted(missing)}")

    def _execute(self, task: Task, inputs: Mapping[str, Artifact]) -> ExecutionReport:
        """Call the operation with resolved inputs and time it."""
        kwargs = {name: inputs[name].data for name in task.input_refs}
        started_at = datetime.now(UTC)
        wall, cpu = perf_counter(), thread_time()
        outputs = task.operation(**kwargs)
        cpu, wall = thread_time() - cpu, perf_counter() - wall
        finished_at = datetime.now(UTC)
        if not isinstance(outputs, Mapping):
            raise TypeError("python operations must return a mapping of output names to payloads")
        return ExecutionReport(
            outputs=dict(outputs),
            usage=ResourceUsage(),
            execution_time_s=Measurement(value=wall, status=MeasurementStatus.OBSERVED),
            started_at=started_at,
            finished_at=finished_at,
            metadata={"calling_thread_cpu_time_s": cpu,
                      "cpu_time_note": "lower bound from the calling thread; not reported as usage"},
        )
