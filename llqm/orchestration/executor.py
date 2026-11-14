"""Backend dispatch and publication of task results.

The Executor carries out the Planner's dispatch decisions: it resolves a
task's input artifacts, submits the task through the chosen adapter, and
converts the adapter's completion, failure, or cancellation into a
TaskResult on the Results Queue. Completion callbacks run on adapter
threads, so waiting on one backend never blocks dispatch or post-processing.
Each task is one submission; tasks are never packed together.
"""

from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future
import logging
from threading import Lock

from llqm.backends.adapter import BackendAdapter, ExecutionCancelled, ExecutionReport
from llqm.common.measurement import Measurement
from llqm.core.job import JobContext
from llqm.core.result import TaskResult, TaskResultStatus, TaskTiming
from llqm.core.task import Task
from llqm.orchestration.result_queue import ResultQueue

__all__ = ["Executor"]

logger = logging.getLogger(__name__)


class Executor:
    """Submit dispatched tasks and publish their terminal results.

    Each adapter has at most ``adapter.max_concurrency`` submissions
    outstanding; the Planner checks ``has_capacity`` before dispatching.
    ``on_capacity`` is called whenever a submission finishes, so the
    Planner can be woken to use the freed slot.
    """

    def __init__(self, result_queue: ResultQueue, *, on_capacity: Callable[[], None] | None = None) -> None:
        """Create an executor publishing to ``result_queue``."""
        self._results = result_queue
        self._on_capacity = on_capacity
        self._lock = Lock()
        self._inflight: Counter[str] = Counter()
        self._futures: dict[tuple[str, str], Future] = {}
        self._adapters: dict[tuple[str, str], BackendAdapter] = {}

    def has_capacity(self, adapter: BackendAdapter) -> bool:
        """Return whether ``adapter`` can take another submission."""
        with self._lock:
            return self._inflight[adapter.backend_id] < adapter.max_concurrency

    @property
    def in_flight(self) -> int:
        """Return the number of submissions awaiting completion."""
        with self._lock:
            return sum(self._inflight.values())

    def execute(self, job: JobContext, task: Task, adapter: BackendAdapter, *,
                queue_wait: Measurement = Measurement()) -> None:
        """Submit a task that JobContext has already dispatched.

        A failed submission is published at once as a failed result with no
        placement, since the backend never received the task.
        """
        key = (job.job_id, task.task_id)
        with self._lock:
            self._inflight[adapter.backend_id] += 1
        try:
            artifacts = job.artifacts
            inputs = {name: artifacts[aid] for name, aid in task.input_refs.items()}
            future = adapter.submit(task, inputs)
        except Exception as exc:
            self._release(adapter, key)
            self._publish(job, self._failure(
                task, None, queue_wait, f"{task.stage} task {task.task_id} submission to "
                f"{adapter.backend_id} failed: {type(exc).__name__}: {exc}"))
            return
        with self._lock:
            self._futures[key] = future
            self._adapters[key] = adapter
        future.add_done_callback(lambda done: self._completed(job, task, adapter, queue_wait, done))

    def cancel(self, job_id: str, task_id: str) -> bool:
        """Request cancellation of a submission; return whether it was requested.

        Queued submissions are cancelled locally; running ones are passed to
        the adapter, whose provider may cancel them. Work that cannot be
        cancelled runs to completion and still reports.
        """
        with self._lock:
            future = self._futures.get((job_id, task_id))
            adapter = self._adapters.get((job_id, task_id))
        if future is None:
            return False
        if future.cancel():
            return True
        return adapter is not None and adapter.cancel(task_id)

    def _completed(self, job: JobContext, task: Task, adapter: BackendAdapter,
                   queue_wait: Measurement, future: Future) -> None:
        """Convert a finished submission into a TaskResult and publish it."""
        self._release(adapter, (job.job_id, task.task_id))
        if future.cancelled():
            result = TaskResult(task_id=task.task_id, job_id=job.job_id, plan_version=task.plan_version,
                                status=TaskResultStatus.CANCELLED, error="cancelled before execution",
                                timing=TaskTiming(llqm_queue_wait_s=queue_wait))
        elif isinstance(future.exception(), ExecutionCancelled):
            result = TaskResult(task_id=task.task_id, job_id=job.job_id, plan_version=task.plan_version,
                                status=TaskResultStatus.CANCELLED, backend_id=adapter.backend_id,
                                error=f"cancelled by {adapter.backend_id}: {future.exception()}",
                                timing=TaskTiming(llqm_queue_wait_s=queue_wait))
        elif future.exception() is not None:
            exc = future.exception()
            result = self._failure(task, adapter.backend_id, queue_wait,
                                   f"{task.stage} task {task.task_id} failed on {adapter.backend_id}: "
                                   f"{type(exc).__name__}: {exc}")
        else:
            try:
                result = self._success(job, task, adapter, queue_wait, future.result())
            except (TypeError, ValueError) as exc:
                result = self._failure(task, adapter.backend_id, queue_wait,
                                       f"{task.stage} task {task.task_id} report from "
                                       f"{adapter.backend_id} is invalid: {exc}")
        self._publish(job, result)
        if self._on_capacity is not None:
            self._on_capacity()

    @staticmethod
    def _success(job: JobContext, task: Task, adapter: BackendAdapter, queue_wait: Measurement,
                 report: ExecutionReport) -> TaskResult:
        """Build a successful result from an adapter report.

        A reported execution snapshot is registered with the job first, so
        JobContext can check it against the task's planned evidence.
        """
        if report.execution_calibration_snapshot is not None:
            job.register_snapshot(report.execution_calibration_snapshot)
        return TaskResult(
            task_id=task.task_id, job_id=job.job_id, plan_version=task.plan_version,
            status=TaskResultStatus.SUCCEEDED, outputs=report.outputs, backend_id=adapter.backend_id,
            execution_calibration_snapshot_id=report.execution_calibration_snapshot_id,
            timing=TaskTiming(llqm_queue_wait_s=queue_wait, backend_queue_wait_s=report.backend_queue_wait_s,
                              execution_time_s=report.execution_time_s, started_at=report.started_at,
                              finished_at=report.finished_at),
            usage=report.usage, metadata=report.metadata,
        )

    @staticmethod
    def _failure(task: Task, backend_id: str | None, queue_wait: Measurement, error: str) -> TaskResult:
        """Build a failed result; usage evidence stays unavailable."""
        return TaskResult(task_id=task.task_id, job_id=task.job_id, plan_version=task.plan_version,
                          status=TaskResultStatus.FAILED, backend_id=backend_id, error=error,
                          timing=TaskTiming(llqm_queue_wait_s=queue_wait))

    def _release(self, adapter: BackendAdapter, key: tuple[str, str]) -> None:
        """Free the adapter slot held by a submission."""
        with self._lock:
            self._inflight[adapter.backend_id] -= 1
            self._futures.pop(key, None)
            self._adapters.pop(key, None)

    def _publish(self, job: JobContext, result: TaskResult) -> None:
        """Put a result on the Results Queue, logging if it has closed."""
        try:
            self._results.put(job, result)
        except RuntimeError:
            logger.warning("Dropped result %s for task %s: result queue is closed",
                           result.result_id, result.task_id)
