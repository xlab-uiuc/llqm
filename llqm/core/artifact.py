"""Reusable task outputs and the calibration evidence associated with them.

The Post-processor creates artifacts from successful task results, and a
continuation handler publishes artifacts for outputs it computes inline.
JobContext stores them, and downstream tasks refer to them by identity. These records
carry provenance and dependency information; graph resolution and freshness
decisions belong to JobContext and the Drift Gate, respectively.
"""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from llqm.common.types import JSONObject
from llqm.common.validation import (
    validate_aware_datetime,
    validate_identifier_sequence,
    validate_json_object,
    validate_nonempty_string,
    validate_nonnegative_integer,
)

__all__ = ["Artifact", "CalibrationSnapshot"]


class ArtifactKind(StrEnum):
    """The main kinds of artifacts LLQM can produce.

    Each artifact MUST have one of these kinds that describe what it is.
    We have some built in, but producers can also specify that the artifact is 'unknown'.
    """

    EXPECTATION_VALUES = "expectation_values"
    SAMPLING_COUNTS = "sampling_counts"
    SQD_ENERGIES = "sqd_energies"
    NOISE_MODEL = "noise_model"
    READOUT_CALIBRATION = "readout_calibration"

    # Backends that have been chosen for this particular job
    # These backends will be considered for layout selection and execution
    BACKEND_SELECTION = "backend_selection"

    # A layout for a particular backend
    BACKEND_LAYOUT = "backend_layout"

    # The backend and layout pair chosen for execution
    PLACEMENT = "placement"

    # The QEM technique chosen by the QEM policy
    QEM_TECHNIQUE = "qem_technique"

    # For custom artifacts that don't fit into any of the above categories
    UNKNOWN = "unknown" 


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CalibrationSnapshot:
    """Recorded calibration state for one backend, shared by dependent artifacts.

    ``data`` is an opaque payload, such as provider calibration properties or a
    measured readout calibration. It must represent captured state rather than
    a live backend handle. The producer owns capturing/copying that state; this
    record preserves its identity and does not interpret SDK objects.

    ``captured_at`` is the time the calibration state was measured/reported,
    not the time it was fetched. None means the source timestamp is unknown.
    ``created_at`` records creation of this record and must not be used to make
    old calibration data appear fresh. ``valid_until`` is an optional known
    validity bound; None provides no guarantee of freshness. Drift policy may
    invalidate a snapshot before that bound.

    Fields are shallow-frozen. Metadata is copied, while data stays by
    reference; both are read-only by convention after construction.
    """

    backend_id: str
    data: Any = field(repr=False)
    snapshot_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    captured_at: datetime | None = None
    valid_until: datetime | None = None
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_nonempty_string(self.snapshot_id, "snapshot_id")
        validate_nonempty_string(self.backend_id, "backend_id")
        if self.data is None:
            raise ValueError("calibration data must not be None")
        validate_aware_datetime(self.created_at, "created_at")
        if self.captured_at is not None:
            validate_aware_datetime(self.captured_at, "captured_at")
        if self.valid_until is not None:
            validate_aware_datetime(self.valid_until, "valid_until")
            # Same-tzinfo comparisons use local wall time, so compare in UTC
            # to keep the order correct across daylight-saving transitions.
            if self.captured_at is not None and (
                self.valid_until.astimezone(UTC) < self.captured_at.astimezone(UTC)
            ):
                raise ValueError("valid_until must not precede captured_at")
        validate_json_object(self.metadata, "metadata")
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Artifact:
    """Data produced for downstream tasks, distinct from execution status.

    ``kind`` identifies the payload contract agreed by producer and consumer
    (for example, ``"noise_model"`` or ``"expectation_values"``). ``kind`` and
    ``output_name`` come from the producer's ``expected_outputs`` declaration;
    the output name distinguishes several outputs of one producer, including
    outputs of the same kind. ``data`` is
    opaque and may be None when that is meaningful for that contract. It is
    neither copied nor inspected, so SDK objects and large arrays are allowed.

    Provenance consists of ``job_id``, the producer, and the producing
    ``plan_version``. An artifact has exactly one producer: the task whose
    result the Post-processor created it from (``producer_task_id``), before
    that task's continuation is invoked, or the continuation whose handler
    computed it inline (``producer_continuation_id``), such as an estimation
    or the final result. A task may produce several artifacts, but combining
    several tasks' outputs is done by a continuation or by a separate task
    consuming them as inputs. An inline output does not list the contributing
    tasks; they are reached through ``dependency_ids`` and the input
    artifacts' producers, and its plan version is the continuation's. The
    producer identifies the technique phase that owns a refresh and lets the
    Profiler trace a result back to the work behind it. Task identities
    must distinguish executions/attempts. A refreshed artifact receives a new
    ID; it does not overwrite the provenance of earlier work.

    ``dependency_ids`` names upstream artifacts, not tasks. Record every input
    affecting validity, including layout/noise-model inputs. JobContext will
    resolve references and check the graph; this record only checks local
    invariants. ``calibration_snapshot_ids`` names the snapshots this output
    depends on directly; snapshots are backend-scoped records stored outside
    the artifact. The Drift Gate also follows upstream dependencies for
    inherited evidence.

    ``backend_id`` optionally identifies the backend this output concerns.
    For a task-produced artifact it is the backend the task actually ran on,
    and ``calibration_snapshot_ids`` holds the snapshots the task was planned
    against (the basis of the artifact's validity) plus the snapshot observed
    at execution when known (the basis of common-snapshot checks).
    ``layout`` and ``configuration`` are JSON descriptions whose schemas belong
    to their producing algorithms. Empty descriptions mean unspecified. A
    combined output may depend on multiple snapshots of a backend.

    Fields are shallow-frozen. Input sequences become tuples and JSON objects
    are deep-copied. Payloads remain shared by reference; their contents and
    the copied dictionaries are read-only by convention.
    """

    kind: ArtifactKind
    output_name: str
    data: Any = field(repr=False)
    job_id: str
    plan_version: int
    producer_task_id: str | None = None
    producer_continuation_id: str | None = None
    artifact_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    dependency_ids: Sequence[str] = ()
    backend_id: str | None = None
    layout: JSONObject = field(default_factory=dict)
    configuration: JSONObject = field(default_factory=dict)
    calibration_snapshot_ids: Sequence[str] = ()
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("artifact_id", "kind", "output_name", "job_id"):
            validate_nonempty_string(getattr(self, name), name)
        validate_nonnegative_integer(self.plan_version, "plan_version")
        validate_aware_datetime(self.created_at, "created_at")
        for name in ("backend_id", "producer_task_id", "producer_continuation_id"):
            value = getattr(self, name)
            if value is not None:
                validate_nonempty_string(value, name)
        for name in ("dependency_ids", "calibration_snapshot_ids"):
            value = getattr(self, name)
            validate_identifier_sequence(value, name)
            object.__setattr__(self, name, tuple(value))
        if (self.producer_task_id is None) == (self.producer_continuation_id is None):
            raise ValueError(
                "artifact needs exactly one producer: producer_task_id or "
                "producer_continuation_id"
            )
        if self.artifact_id in self.dependency_ids:
            raise ValueError("dependency_ids must not contain the artifact itself")
        for name in ("layout", "configuration", "metadata"):
            value = getattr(self, name)
            validate_json_object(value, name)
            object.__setattr__(self, name, deepcopy(value))
