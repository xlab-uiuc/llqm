"""Planning dispatch and resource allocation across jobs.

The current policy is first-in, first-out across jobs and resources by the
time each task became ready, limited by each adapter's concurrency. QPU
tasks go to their bound backend; classical tasks without a binding go to
the first registered compatible backend with free capacity. Every dispatch
reserves the task's expected usage through JobContext, so concurrent work
cannot spend the same remaining budget.
"""

from collections.abc import Callable
import logging

from llqm.backends.registry import BackendRegistry
from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.types import ResourceType
from llqm.core.job import BudgetAdmissionError, JobContext, JobStatus
from llqm.core.result import ResourceUsage
from llqm.core.task import Task
from llqm.orchestration.executor import Executor
from llqm.orchestration.task_queue import TaskQueues

__all__ = ["Planner"]

logger = logging.getLogger(__name__)


class Planner:
    """Select ready work, choose placement, reserve usage, and hand off to the Executor.

    A task with no compatible backend, or whose reservation the job's
    budgets do not admit, makes its job infeasible. ``on_job_changed`` is
    called after this planner ends a job, so its events are handled.
    """

    def __init__(self, task_queues: TaskQueues, backends: BackendRegistry, executor: Executor, *,
                 on_job_changed: Callable[[JobContext], None]) -> None:
        """Create a planner over the given queues, backends, and executor."""
        self._queues = task_queues
        self._backends = backends
        self._executor = executor
        self._on_job_changed = on_job_changed

    def dispatch_ready(self) -> int:
        """Dispatch every ready task that has capacity; return the number dispatched."""
        dispatched = 0
        for ready in self._queues.ready():
            job, task = ready.job, ready.task
            candidates = self._backends.compatible(task)
            if not candidates:
                self._end(job, f"no registered backend can run {task.stage} task {task.task_id} "
                               f"({task.task_type.resource}/{task.task_type.interface}"
                               f"{'' if task.backend_id is None else ', bound to ' + task.backend_id})")
                continue
            adapter = next((a for a in candidates if self._executor.has_capacity(a)), None)
            if adapter is None:
                continue
            try:
                job.dispatch(task.task_id, reservation=self.reservation(task))
            except BudgetAdmissionError as exc:
                self._end(job, f"{task.stage} task {task.task_id} was not admitted: {exc}")
                continue
            except ValueError:
                continue  # Invalidated, or the job ended, after the ready list was read.
            self._executor.execute(job, task, adapter, queue_wait=self._queues.dispatched(ready))
            dispatched += 1
        return dispatched

    @staticmethod
    def reservation(task: Task) -> ResourceUsage:
        """Return the usage reserved when ``task`` is dispatched.

        A QPU task reserves its requested shots as an estimate; the result
        replaces it with consumed shots. Other usage is not predicted yet.
        """
        if task.task_type.resource is ResourceType.QPU:
            return ResourceUsage(shots=Measurement(value=task.operation.shots,
                                                   status=MeasurementStatus.ESTIMATED))
        return ResourceUsage()

    def _end(self, job: JobContext, reason: str) -> None:
        """End a job as infeasible, unless it has already ended."""
        if job.status is JobStatus.ACTIVE:
            try:
                job.terminate(JobStatus.INFEASIBLE, reason=reason)
            except ValueError:
                pass  # Ended concurrently.
            else:
                logger.info("Job %s infeasible: %s", job.job_id, reason)
        self._on_job_changed(job)
