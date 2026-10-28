"""Terminal outcomes of tasks and continuation runs, with accounting evidence."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.types import JSONObject
from llqm.common.validation import (
    validate_aware_datetime,
    validate_identifier_sequence,
    validate_json_object,
    validate_nonempty_string,
    validate_nonnegative_integer,
    validate_nonnegative_real,
)

__all__ = ["TaskResultStatus", "TaskTiming", "ResourceUsage", "TaskResult", "ContinuationRun"]


class TaskResultStatus(StrEnum):
    """Terminal execution outcomes; readiness and running state live in JobContext."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskTiming:
    """Queue waits and execution wall time, in seconds, recorded independently.

    ``llqm_queue_wait_s`` is time in LLQM's own queues before dispatch, which
    LLQM always measures and which reflects its scheduling policy.
    ``backend_queue_wait_s`` is time waiting at the backend (for example, a
    provider queue) after submission; it may be estimated or unavailable
    without affecting the LLQM wait. ``execution_time_s`` excludes both waits
    and is distinct from CPU/GPU/QPU resource consumption.

    Optional start/finish timestamps describe execution boundaries, not result
    creation. No durations are inferred from them: backend clock semantics and
    interruptions must be interpreted by the adapter. Unknown values stay None.
    """

    llqm_queue_wait_s: Measurement = field(default_factory=Measurement)
    backend_queue_wait_s: Measurement = field(default_factory=Measurement)
    execution_time_s: Measurement = field(default_factory=Measurement)
    started_at: datetime | None = None
    finished_at: datetime | None = None

    def __post_init__(self) -> None:
        for name in ("llqm_queue_wait_s", "backend_queue_wait_s", "execution_time_s"):
            measurement = getattr(self, name)
            if not isinstance(measurement, Measurement):
                raise TypeError(f"timing.{name} must be a Measurement")
            if measurement.value is not None:
                validate_nonnegative_real(measurement.value, f"timing.{name}")
        for name in ("started_at", "finished_at"):
            value = getattr(self, name)
            if value is not None:
                validate_aware_datetime(value, f"timing.{name}")
        if self.started_at is not None and self.finished_at is not None:
            if self.finished_at.astimezone(UTC) < self.started_at.astimezone(UTC):
                raise ValueError("timing.finished_at must not precede started_at")


@dataclass(frozen=True, slots=True, kw_only=True)
class ResourceUsage:
    """Per-execution consumption, including work ultimately failed or cancelled.

    Each QPU task is its own provider submission, so provider-reported usage
    belongs to exactly one task and is never apportioned across tasks.

    Every field retains its own evidence status. Times are seconds: quantum
    device usage, cumulative CPU time across attributed threads/processes, and
    GPU active time summed across devices (without double-counting overlapping
    kernels on one device). These are not queue wait or execution wall time.
    ``shots`` is the total consumed count, including provider-added shots when
    known, not the requested count. An incomplete total is not observed usage.

    Memory values are peak attributed host/device bytes, not allocations.
    JobContext must not sum per-task peaks to claim an observed job peak;
    concurrent memory accounting needs additional telemetry. Missing evidence
    must remain unknown when checking budgets; estimates must remain labelled.
    ContinuationRun uses the same record for inline handler computation
    without pretending that a continuation is a task.
    """

    quantum_time_s: Measurement = field(default_factory=Measurement)
    shots: Measurement = field(default_factory=Measurement)
    cpu_time_s: Measurement = field(default_factory=Measurement)
    gpu_time_s: Measurement = field(default_factory=Measurement)
    peak_memory_bytes: Measurement = field(default_factory=Measurement)
    peak_gpu_memory_bytes: Measurement = field(default_factory=Measurement)

    def __post_init__(self) -> None:
        counts = ("shots", "peak_memory_bytes", "peak_gpu_memory_bytes")
        for name in ("quantum_time_s", "cpu_time_s", "gpu_time_s", *counts):
            measurement = getattr(self, name)
            if not isinstance(measurement, Measurement):
                raise TypeError(f"usage.{name} must be a Measurement")
            if measurement.value is not None:
                validator = validate_nonnegative_integer if name in counts else validate_nonnegative_real
                validator(measurement.value, f"usage.{name}")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TaskResult:
    """A terminal execution report consumed by the Post-processor and JobContext.

    Correlation IDs and ``plan_version`` always describe the executed task,
    even if its plan has since been superseded. JobContext resolves that task,
    validates ownership/backend binding, deduplicates delivery, and decides
    whether outputs can still be used. Stale work still consumed resources.
    Task records supply application, stage, technique, configuration, layout,
    and planned calibration context; they are not duplicated or rewritten here.

    ``outputs`` maps output names to raw payloads. A successful result reports
    exactly the names declared in the task's ``expected_outputs``; JobContext
    checks this, since this record does not hold the Task. The Post-processor
    then creates one Artifact per output, with the declared kind. Explicit
    None payloads are allowed. Failed/cancelled reports may retain partial
    outputs for diagnostics, but these never become Artifacts or satisfy a
    continuation.

    ``backend_id`` identifies actual execution placement, not the task's
    preference or a provider job ID. Success requires it. None is allowed for
    failures/cancellations before dispatch or where placement is unknown.
    ``execution_calibration_snapshot_id`` references evidence of the calibration
    state in effect at execution, never a fallback to the planned snapshot or
    to the current calibration. A fetch after execution is acceptable only if
    it returns the state in effect at execution (for example, a provider
    history query). None means unknown/not applicable, including
    when one snapshot cannot describe the execution. For common-snapshot
    checks, JobContext logs a warning for an unknown execution snapshot and
    treats the task as belonging to the common snapshot; it never invents a
    snapshot ID. Snapshot storage, backend matching, and checks against
    upstream artifact evidence belong to JobContext/the Drift Gate.

    ``error`` is a nonempty diagnostic required on failure, optional on
    cancellation, and absent on success. Structured provider error details and
    measurement sources can be kept in JSON metadata. ``created_at`` timestamps
    the report, not task completion. Re-delivery should retain ``result_id``;
    a retry is a new Task with a new task ID.

    Fields are shallow-frozen. The outputs dictionary is shallow-copied while
    its opaque payloads retain identity; metadata is deep-copied. Contents are
    read-only by convention, matching the other core records.
    """

    task_id: str
    job_id: str
    plan_version: int
    status: TaskResultStatus
    result_id: str = field(default_factory=lambda: str(uuid4()))
    outputs: dict[str, Any] = field(default_factory=dict, repr=False)
    backend_id: str | None = None
    execution_calibration_snapshot_id: str | None = None
    timing: TaskTiming = field(default_factory=TaskTiming)
    usage: ResourceUsage = field(default_factory=ResourceUsage)
    error: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("result_id", "task_id", "job_id"):
            validate_nonempty_string(getattr(self, name), name)
        validate_nonnegative_integer(self.plan_version, "plan_version")
        validate_aware_datetime(self.created_at, "created_at")
        if not isinstance(self.status, TaskResultStatus):
            raise TypeError("status must be a TaskResultStatus")
        for name in ("backend_id", "execution_calibration_snapshot_id", "error"):
            value = getattr(self, name)
            if value is not None:
                validate_nonempty_string(value, name)
        if self.status is TaskResultStatus.SUCCEEDED:
            if self.backend_id is None:
                raise ValueError("succeeded results require backend_id")
            if self.error is not None:
                raise ValueError("succeeded results must not contain error")
        elif self.status is TaskResultStatus.FAILED and self.error is None:
            raise ValueError("failed results require error information")
        if self.execution_calibration_snapshot_id is not None and self.backend_id is None:
            raise ValueError("execution_calibration_snapshot_id requires backend_id")
        if not isinstance(self.timing, TaskTiming):
            raise TypeError("timing must be a TaskTiming")
        if not isinstance(self.usage, ResourceUsage):
            raise TypeError("usage must be ResourceUsage")
        if not isinstance(self.outputs, dict):
            raise TypeError("outputs must be a dictionary of names to raw payloads")
        for name in self.outputs:
            validate_nonempty_string(name, "output name")
        object.__setattr__(self, "outputs", dict(self.outputs))
        validate_json_object(self.metadata, "metadata")
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ContinuationRun:
    """The outcome of one continuation handler invocation by the Post-processor.

    Inline computation is real work: it counts against the job's classical
    budget and is profiled like a task, and a handler that raises must fail
    visibly. ``continuation_id``, ``job_id``, and ``plan_version`` identify the
    invoked continuation; stage/technique context lives on that record.
    ``status`` reuses TaskResultStatus with the same error rules: an error is
    required on failure, optional on cancellation, and absent on success.

    ``published_artifact_ids`` lists the artifacts the handler published, each
    with this continuation as producer. A successful run publishes exactly the
    continuation's ``expected_outputs``; JobContext checks this, since this
    record does not hold the Continuation. Artifacts published by a failed or
    cancelled run are kept for diagnostics but never used downstream.

    ``timing.llqm_queue_wait_s`` is the delay between readiness and
    invocation; a handler never waits at a backend, so
    ``backend_queue_wait_s`` stays unavailable. A handler never executes on a
    QPU, so ``usage.quantum_time_s`` and ``usage.shots`` stay unavailable.
    Fields are shallow-frozen and metadata is deep-copied.
    """

    continuation_id: str
    job_id: str
    plan_version: int
    status: TaskResultStatus
    run_id: str = field(default_factory=lambda: str(uuid4()))
    published_artifact_ids: Sequence[str] = ()
    timing: TaskTiming = field(default_factory=TaskTiming)
    usage: ResourceUsage = field(default_factory=ResourceUsage)
    error: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("run_id", "continuation_id", "job_id"):
            validate_nonempty_string(getattr(self, name), name)
        validate_nonnegative_integer(self.plan_version, "plan_version")
        validate_aware_datetime(self.created_at, "created_at")
        if not isinstance(self.status, TaskResultStatus):
            raise TypeError("status must be a TaskResultStatus")
        if self.error is not None:
            validate_nonempty_string(self.error, "error")
        if self.status is TaskResultStatus.SUCCEEDED and self.error is not None:
            raise ValueError("succeeded runs must not contain error")
        if self.status is TaskResultStatus.FAILED and self.error is None:
            raise ValueError("failed runs require error information")
        if not isinstance(self.timing, TaskTiming):
            raise TypeError("timing must be a TaskTiming")
        if self.timing.backend_queue_wait_s.status is not MeasurementStatus.UNAVAILABLE:
            raise ValueError("continuation runs have no backend_queue_wait_s")
        if not isinstance(self.usage, ResourceUsage):
            raise TypeError("usage must be ResourceUsage")
        for name in ("quantum_time_s", "shots"):
            if getattr(self.usage, name).status is not MeasurementStatus.UNAVAILABLE:
                raise ValueError(f"continuation runs have no QPU usage ({name})")
        validate_identifier_sequence(self.published_artifact_ids, "published_artifact_ids")
        object.__setattr__(self, "published_artifact_ids", tuple(self.published_artifact_ids))
        validate_json_object(self.metadata, "metadata")
        object.__setattr__(self, "metadata", deepcopy(self.metadata))
