"""Reusable task outputs and the calibration evidence associated with them.

The Post-processor creates artifacts from successful task results. JobContext
stores them, and downstream tasks refer to them by identity. These records
carry provenance and dependency information; graph resolution and freshness
decisions belong to JobContext and the Drift Gate, respectively.
"""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from llqm.common.types import JSONObject
from llqm.common.validation import (
    validate_aware_datetime,
    validate_identifier_sequence,
    validate_json_object,
    validate_nonempty_string,
    validate_nonnegative_integer,
    validate_sequence,
)

__all__ = ["Artifact", "CalibrationSnapshot"]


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
            if self.captured_at is not None and self.valid_until < self.captured_at:
                raise ValueError("valid_until must not precede captured_at")
        validate_json_object(self.metadata, "metadata")
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Artifact:
    """Data produced for downstream tasks, distinct from execution status.

    ``kind`` identifies the payload contract agreed by producer and consumer
    (for example, ``"noise_model"`` or ``"expectation_values"``). ``data`` is
    opaque and may be None when that is meaningful for that contract. It is
    neither copied nor inspected, so SDK objects and large arrays are allowed.

    Provenance consists of ``job_id``, ``producer_task_ids`` (possibly several
    for fan-in), and the producing ``plan_version``. Task identities must
    distinguish executions/attempts. A refreshed artifact receives a new ID;
    it does not overwrite the provenance of earlier work.

    ``dependency_ids`` names upstream artifacts, not tasks. Record every input
    affecting validity, including layout/noise-model inputs. JobContext will
    resolve references and check the graph; this record only checks local
    invariants. ``calibration_snapshots`` records direct calibration evidence;
    the Drift Gate also follows upstream dependencies for inherited evidence.

    ``backend_id`` optionally identifies the backend this output concerns.
    ``layout`` and ``configuration`` are JSON descriptions whose schemas belong
    to their producing algorithms. Empty descriptions mean unspecified. A
    combined output may depend on snapshots from more than one backend.

    Fields are shallow-frozen. Input sequences become tuples and JSON objects
    are deep-copied. Payloads and snapshot records remain shared by reference;
    their contents and the copied dictionaries are read-only by convention.
    """

    kind: str
    data: Any = field(repr=False)
    job_id: str
    producer_task_ids: Sequence[str]
    plan_version: int
    artifact_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    dependency_ids: Sequence[str] = ()
    backend_id: str | None = None
    layout: JSONObject = field(default_factory=dict)
    configuration: JSONObject = field(default_factory=dict)
    calibration_snapshots: Sequence[CalibrationSnapshot] = ()
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("artifact_id", "kind", "job_id"):
            validate_nonempty_string(getattr(self, name), name)
        validate_nonnegative_integer(self.plan_version, "plan_version")
        validate_aware_datetime(self.created_at, "created_at")
        if self.backend_id is not None:
            validate_nonempty_string(self.backend_id, "backend_id")
        for name in ("producer_task_ids", "dependency_ids"):
            value = getattr(self, name)
            validate_identifier_sequence(value, name)
            object.__setattr__(self, name, tuple(value))
        if not self.producer_task_ids:
            raise ValueError("producer_task_ids must contain at least one task")
        if self.artifact_id in self.dependency_ids:
            raise ValueError("dependency_ids must not contain the artifact itself")

        validate_sequence(self.calibration_snapshots, "calibration_snapshots")
        snapshot_ids = []
        for snapshot in self.calibration_snapshots:
            if not isinstance(snapshot, CalibrationSnapshot):
                raise TypeError("calibration_snapshots must contain CalibrationSnapshot records")
            snapshot_ids.append(snapshot.snapshot_id)
        validate_identifier_sequence(snapshot_ids, "calibration snapshot IDs")
        object.__setattr__(self, "calibration_snapshots", tuple(self.calibration_snapshots))
        for name in ("layout", "configuration", "metadata"):
            value = getattr(self, name)
            validate_json_object(value, name)
            object.__setattr__(self, name, deepcopy(value))
