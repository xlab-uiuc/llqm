"""The shared queue of task execution outcomes.

The Executor puts one entry per terminal execution, including failures and
cancellations; the Post-processor takes them in arrival order.
"""

from dataclasses import dataclass
from queue import Empty, SimpleQueue
from threading import Lock

from llqm.core.job import JobContext
from llqm.core.result import TaskResult

__all__ = ["ResultEntry", "ResultQueue"]


@dataclass(frozen=True, slots=True, eq=False)
class ResultEntry:
    """A task result and the job whose task produced it."""

    job: JobContext
    result: TaskResult


class ResultQueue:
    """A thread-safe FIFO of task results that can be closed for shutdown.

    Closing rejects new results; entries already queued can still be
    taken, so late reports reach accounting before the runtime stops.
    """

    def __init__(self) -> None:
        """Create an open, empty queue."""
        self._queue: SimpleQueue[ResultEntry] = SimpleQueue()
        self._lock = Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        """Return whether new results are rejected."""
        return self._closed

    def put(self, job: JobContext, result: TaskResult) -> None:
        """Queue a result for post-processing."""
        if not isinstance(result, TaskResult):
            raise TypeError("result must be a TaskResult")
        if result.job_id != job.job_id:
            raise ValueError("result belongs to another job")
        with self._lock:
            if self._closed:
                raise RuntimeError("result queue is closed")
            self._queue.put(ResultEntry(job, result))

    def get(self, timeout: float | None = None) -> ResultEntry | None:
        """Return the next entry, or None if none arrives within ``timeout``."""
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    def empty(self) -> bool:
        """Return whether no entries are waiting."""
        return self._queue.empty()

    def close(self) -> None:
        """Reject further results."""
        with self._lock:
            self._closed = True
