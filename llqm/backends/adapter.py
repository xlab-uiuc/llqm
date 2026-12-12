"""Backend submission and completion interfaces used by the Executor.

An adapter translates one dispatched Task into a provider operation and
returns a Future that completes with an ExecutionReport. Waiting for the
provider happens on threads the adapter owns, so the caller is never
blocked by a backend. The Executor turns reports, failures, and
cancellations into TaskResults; adapters do not see JobContext.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from time import monotonic
from typing import Any

from llqm.backends.base import BackendDescription
from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.types import JSONObject
from llqm.common.validation import (
    validate_aware_datetime,
    validate_json_object,
    validate_nonempty_string,
    validate_nonnegative_real,
    validate_positive_integer,
)
from llqm.core.artifact import Artifact, CalibrationSnapshot
from llqm.core.result import ResourceUsage
from llqm.core.task import Task

__all__ = ["BackendAdapter", "ExecutionCancelled", "ExecutionReport", "PooledAdapter"]


class ExecutionCancelled(Exception):
    """Raised by an adapter's Future when the provider cancelled the execution.

    The Executor reports it as a cancelled result, not a failure.
    """


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ExecutionReport:
    """A backend's account of one successful execution.

    ``outputs`` maps output names to raw payloads under the task interface's
    output contract. ``backend_queue_wait_s`` is time between submission
    and the start of execution at the backend; ``execution_time_s`` is
    execution wall time excluding that wait. Usage keeps each field's
    evidence status, and an unknown execution calibration snapshot stays
    None. When it is known, ``execution_calibration_snapshot`` carries the
    snapshot record itself so the Executor can register it with the job
    before the result is accepted; its ID must match. Failures are raised
    from the Future instead of being reported here. Metadata must be JSON; SDK result objects stay in ``outputs`` only when
    the output contract calls for them.
    """

    outputs: dict[str, Any] = field(repr=False)
    usage: ResourceUsage = field(default_factory=ResourceUsage)
    backend_queue_wait_s: Measurement = field(default_factory=Measurement)
    execution_time_s: Measurement = field(default_factory=Measurement)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    execution_calibration_snapshot_id: str | None = None
    execution_calibration_snapshot: CalibrationSnapshot | None = field(default=None, repr=False)
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        snapshot = self.execution_calibration_snapshot
        if snapshot is not None and (not isinstance(snapshot, CalibrationSnapshot)
                                     or snapshot.snapshot_id != self.execution_calibration_snapshot_id):
            raise ValueError("execution_calibration_snapshot must be the snapshot named by its ID")
        if not isinstance(self.outputs, dict):
            raise TypeError("outputs must be a dictionary of names to raw payloads")
        for name in self.outputs:
            validate_nonempty_string(name, "output name")
        if not isinstance(self.usage, ResourceUsage):
            raise TypeError("usage must be ResourceUsage")
        for name in ("backend_queue_wait_s", "execution_time_s"):
            measurement = getattr(self, name)
            if not isinstance(measurement, Measurement):
                raise TypeError(f"{name} must be a Measurement")
            if measurement.value is not None:
                validate_nonnegative_real(measurement.value, name)
        for name in ("started_at", "finished_at"):
            value = getattr(self, name)
            if value is not None:
                validate_aware_datetime(value, name)
        if self.execution_calibration_snapshot_id is not None:
            validate_nonempty_string(self.execution_calibration_snapshot_id,
                                     "execution_calibration_snapshot_id")
        object.__setattr__(self, "outputs", dict(self.outputs))
        validate_json_object(self.metadata, "metadata")
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


class BackendAdapter(ABC):
    """Provider-specific submission, cancellation, and capability discovery.

    ``submit`` must not wait for execution. Its Future completes with an
    ExecutionReport, raises the execution error, or is cancelled. A
    synchronous exception from ``submit`` means the provider never received
    the task. ``max_concurrency`` bounds the submissions the Executor keeps
    outstanding on this adapter. Each QPU task is one provider submission.
    """

    @property
    @abstractmethod
    def description(self) -> BackendDescription:
        """Return the backend's identity, task types, and capabilities."""

    @property
    def backend_id(self) -> str:
        """Return the identifier tasks bind to and results report."""
        return self.description.backend_id

    @property
    @abstractmethod
    def max_concurrency(self) -> int:
        """Return the number of submissions this adapter executes at once."""

    def calibration_snapshot(self) -> CalibrationSnapshot | None:
        """Return the backend's current calibration snapshot, or None.

        The returned record describes captured state, never a live handle.
        A new calibration produces a record with a new ID; the same record
        is returned while the calibration is unchanged. Backends without
        calibration (noiseless simulators, classical backends) return None.
        """
        return None

    def compilation_target(self) -> Any | None:
        """Return the SDK object circuits are compiled for, or None.

        Techniques pass it to their classical preparation tasks so prepared
        circuits match the bound backend. Classical backends return None.
        """
        return None

    @abstractmethod
    def submit(self, task: Task, inputs: Mapping[str, Artifact]) -> Future:
        """Start executing ``task`` and return a Future of its ExecutionReport.

        ``inputs`` maps the task's input names to their published artifacts.
        """

    def cancel(self, task_id: str) -> bool:
        """Ask the provider to cancel a submitted task; return whether a request was made.

        Adapters whose providers support cancellation of submitted work
        override this; the default supports none.
        """
        return False

    def shutdown(self, *, wait: bool = True, cancel_pending: bool = False) -> None:  # noqa: B027  (optional no-op hook)
        """Release adapter resources; optionally cancel work not yet started."""


class PooledAdapter(BackendAdapter):
    """An adapter that executes submissions on its own bounded thread pool.

    Subclasses implement ``_execute``, which runs on a pool thread and
    returns an ExecutionReport. When the report has no backend queue wait of
    its own, this class fills it in from the time the submission waited for
    a free thread; a provider-measured wait is kept.
    """

    def __init__(self, *, max_concurrency: int, thread_name_prefix: str) -> None:
        """Create the pool; ``max_concurrency`` bounds simultaneous executions."""
        validate_positive_integer(max_concurrency, "max_concurrency")
        self._max_concurrency = max_concurrency
        self._pool = ThreadPoolExecutor(max_workers=max_concurrency,
                                        thread_name_prefix=thread_name_prefix)
        self._lock = Lock()
        self._closed = False

    @property
    def max_concurrency(self) -> int:
        """Return the pool size."""
        return self._max_concurrency

    def submit(self, task: Task, inputs: Mapping[str, Artifact]) -> Future:
        """Validate the task, then queue it on the pool without waiting."""
        if not self.description.supports(task):
            raise ValueError(f"backend {self.backend_id} does not support task type "
                             f"{task.task_type.resource}/{task.task_type.interface}")
        self._validate(task, inputs)
        submitted = monotonic()
        with self._lock:
            if self._closed:
                raise RuntimeError(f"backend {self.backend_id} is shut down")
            return self._pool.submit(self._run, task, dict(inputs), submitted)

    def _run(self, task: Task, inputs: dict[str, Artifact], submitted: float) -> ExecutionReport:
        """Measure the pool wait and delegate to ``_execute``."""
        wait = Measurement(value=monotonic() - submitted, status=MeasurementStatus.OBSERVED)
        report = self._execute(task, inputs)
        metadata = report.metadata
        if report.backend_queue_wait_s.status is not MeasurementStatus.UNAVAILABLE:
            # The provider measured its own queue; the local pool wait is kept alongside.
            metadata = {**metadata, "adapter_pool_wait_s": wait.value}
            wait = report.backend_queue_wait_s
        return ExecutionReport(
            outputs=report.outputs, usage=report.usage, backend_queue_wait_s=wait,
            execution_time_s=report.execution_time_s, started_at=report.started_at,
            finished_at=report.finished_at,
            execution_calibration_snapshot_id=report.execution_calibration_snapshot_id,
            execution_calibration_snapshot=report.execution_calibration_snapshot,
            metadata=metadata,
        )

    def _validate(self, task: Task, inputs: Mapping[str, Artifact]) -> None:
        """Reject a task the provider cannot accept, before it is queued."""

    @abstractmethod
    def _execute(self, task: Task, inputs: Mapping[str, Artifact]) -> ExecutionReport:
        """Execute one task on a pool thread and report its outcome."""

    def shutdown(self, *, wait: bool = True, cancel_pending: bool = False) -> None:
        """Stop accepting work and shut the pool down."""
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=wait, cancel_futures=cancel_pending)
