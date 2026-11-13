"""Resource-specific views of ready tasks across jobs.

JobContext owns readiness: its typed queues hold the registered tasks that
can be dispatched, and ``JobContext.dispatch`` removes them. This module
never stores tasks of its own. It tracks which jobs are served, records
when each task was first seen ready (the start of its LLQM queue wait), and
wakes the Planner when work or capacity becomes available.
"""

from collections.abc import Callable
from dataclasses import dataclass
from threading import Condition
from time import monotonic

from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.types import ResourceType
from llqm.core.job import JobContext
from llqm.core.task import Task

__all__ = ["ReadyTask", "TaskQueues"]


@dataclass(frozen=True, slots=True)
class ReadyTask:
    """A ready task, its job, and when it was first seen ready.

    ``queued_at`` is monotonic seconds. ``observed`` is True when that time
    was recorded by ``notify`` right after registration, and False when the
    task was first noticed while polling, which only bounds the wait.
    """

    job: JobContext
    task: Task
    queued_at: float
    observed: bool


class TaskQueues:
    """Ready work grouped by resource type, read from each job's queues.

    Code that registers work calls ``notify`` immediately afterwards so the
    queue wait is observed from that moment. ``ready`` lists tasks oldest
    first across jobs, optionally for one resource.
    """

    def __init__(self, *, clock: Callable[[], float] = monotonic) -> None:
        """Create empty queues; ``clock`` supplies monotonic seconds."""
        self._clock = clock
        self._condition = Condition()
        self._jobs: dict[str, JobContext] = {}
        self._seen: dict[tuple[str, str], tuple[float, bool]] = {}
        self._signalled = False

    def add_job(self, job: JobContext) -> None:
        """Start serving a job's ready tasks."""
        with self._condition:
            self._jobs[job.job_id] = job

    def remove_job(self, job_id: str) -> None:
        """Stop serving a job and forget its queue timestamps."""
        with self._condition:
            self._jobs.pop(job_id, None)
            for key in [key for key in self._seen if key[0] == job_id]:
                del self._seen[key]

    def notify(self, job: JobContext | None = None) -> None:
        """Record newly ready tasks of ``job`` and wake the Planner.

        Call without a job to wake the Planner only, for example when
        backend capacity frees up.
        """
        with self._condition:
            if job is not None and job.job_id in self._jobs:
                now = self._clock()
                for task in job.ready_tasks():
                    self._seen.setdefault((job.job_id, task.task_id), (now, True))
            self._signalled = True
            self._condition.notify_all()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until notified or ``timeout`` elapses; return whether notified."""
        with self._condition:
            if not self._signalled:
                self._condition.wait(timeout)
            signalled, self._signalled = self._signalled, False
            return signalled

    def ready(self, resource: ResourceType | None = None) -> tuple[ReadyTask, ...]:
        """Return ready tasks, oldest first, optionally for one resource type."""
        with self._condition:
            now = self._clock()
            entries = []
            for job in self._jobs.values():
                for task in job.ready_tasks():
                    if resource is not None and task.task_type.resource is not resource:
                        continue
                    queued_at, observed = self._seen.setdefault((job.job_id, task.task_id), (now, False))
                    entries.append(ReadyTask(job, task, queued_at, observed))
            return tuple(sorted(entries, key=lambda entry: entry.queued_at))

    def dispatched(self, ready: ReadyTask) -> Measurement:
        """Forget a dispatched task and return its LLQM queue wait.

        The wait is observed when its start was recorded by ``notify``;
        otherwise it is unavailable.
        """
        with self._condition:
            self._seen.pop((ready.job.job_id, ready.task.task_id), None)
            if not ready.observed:
                return Measurement()
            return Measurement(value=max(0.0, self._clock() - ready.queued_at),
                               status=MeasurementStatus.OBSERVED)
