"""Algorithmic callbacks and their required upstream task sets.

These records declare what a continuation consumes, not its execution state.
JobContext owns registration, collected outputs, and invocation state; the
Post-processor invokes a handler after JobContext establishes readiness.
"""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import uuid4

from llqm.common.types import JSONObject
from llqm.common.validation import (
    validate_aware_datetime,
    validate_identifier_mapping,
    validate_identifier_sequence,
    validate_json_object,
    validate_nonempty_string,
    validate_nonnegative_integer,
)
from llqm.core.artifact import Artifact

# These aliases belong here because their meaning depends on core artifacts.

# ContinuationInputs maps each required task ID to that task's published artifacts.
type ContinuationInputs = Mapping[str, tuple[Artifact, ...]]
type ContinuationHandler = Callable[[ContinuationInputs], None]

__all__ = ["Continuation", "ContinuationInputs", "ContinuationHandler"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Continuation:
    """A handler invoked once after its declared upstream work succeeds.

    ``required_task_ids`` is the complete, nonempty fan-in set. One task means
    an immediate downstream step; multiple tasks mean waiting for all their
    successful results and published artifacts. For independent streaming
    branches, register separate single-task continuations. For aggregation,
    let the contributing tasks share one multi-task continuation ID.

    The Post-processor calls ``handler(inputs)``. Inputs is a read-only-by-
    convention mapping from every required task ID to a tuple of that task's
    output Artifact records: exactly one per name in the task's nonempty
    ``expected_outputs``, so the tuple is never empty. Failed, cancelled, or
    superseded tasks never appear in inputs. Mapping and tuple order carry no
    meaning; handlers bind inputs by task ID and each artifact's
    ``output_name``.

    Bind technique state or JobContext using a closure, bound method, or
    functools.partial. A handler may compute inline (for example, estimation)
    or invoke the next technique phase, which creates further ready tasks.
    Handlers return None: new work and inline outputs are staged with
    JobContext.stage_continuation(), using the handler's bound continuation
    ID. The Post-processor commits that stage by reporting a successful
    ContinuationRun; failed or superseded invocations cannot release work.
    A terminal output is assessed for fidelity after publication. An output
    computed inline that is consumed downstream, including the final result,
    is published as an Artifact with ``producer_continuation_id`` set to this
    continuation and its input artifacts as dependencies. ``expected_outputs``
    maps each such output name to its artifact kind, set by the continuation's
    creator; the handler publishes exactly these. A handler that only invokes
    the next phase declares none. Inline compute counts against the job's
    classical budget: the Post-processor records each invocation as a
    ContinuationRun (outcome, timing, usage, published artifacts), reported to
    the Profiler under ``stage``, ``technique``, and ``implementation`` as it
    does for tasks. A handler that raises produces a failed run.

    Task IDs and the continuation ID can be allocated before either record is
    registered. JobContext must check matching job ownership and Task's
    continuation_id associations, and register the complete set before any
    member can trigger invocation. Readiness, failure handling, and protection
    against duplicate invocation belong there, not in this record. An existing
    fan-in set is never extended while results are arriving.

    ``requires_common_snapshot`` states whether the handler may only combine
    inputs produced under one calibration state, as ZNE extrapolation and PEC
    estimation do. Execution independence does not imply independence of
    hardware state: when any member of such a set is invalidated, the whole
    set is recomputed, including members that already completed. If a
    member's execution snapshot is unknown, JobContext logs a warning and
    treats that member as belonging to the common snapshot.

    Refreshed or retried work uses new task IDs and a new continuation whose
    ``supersedes_continuation_id`` names the replaced one; records are never
    modified. With ``requires_common_snapshot``, the new set contains only new
    task IDs. Otherwise it may carry over still-valid members of the
    superseded set by task ID, whether completed or still executing. Collected
    results move with them, and results arriving later are delivered to the
    superseding continuation. Their Task.continuation_id keeps naming the
    continuation they were registered with. Members of a carried-over set may
    have different plan versions.

    Fields are shallow-frozen. Task IDs become a tuple and JSON metadata is
    deep-copied. The handler is kept by reference, never inspected beyond
    callability or invoked at construction. Metadata is read-only by convention;
    bound technique/job state remains managed by its owner.
    """

    job_id: str
    plan_version: int
    handler: ContinuationHandler = field(repr=False)
    required_task_ids: Sequence[str]
    requires_common_snapshot: bool
    stage: str
    expected_outputs: dict[str, str] = field(default_factory=dict)
    continuation_id: str = field(default_factory=lambda: str(uuid4()))
    supersedes_continuation_id: str | None = None
    technique: str | None = None
    implementation: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("continuation_id", "job_id", "stage"):
            validate_nonempty_string(getattr(self, name), name)
        for name in ("supersedes_continuation_id", "technique", "implementation"):
            value = getattr(self, name)
            if value is not None:
                validate_nonempty_string(value, name)
        if self.supersedes_continuation_id == self.continuation_id:
            raise ValueError("supersedes_continuation_id must not name the continuation itself")
        validate_nonnegative_integer(self.plan_version, "plan_version")
        validate_aware_datetime(self.created_at, "created_at")
        if not callable(self.handler):
            raise TypeError("handler must be callable")
        if not isinstance(self.requires_common_snapshot, bool):
            raise TypeError("requires_common_snapshot must be a bool")
        validate_identifier_sequence(self.required_task_ids, "required_task_ids")
        if not self.required_task_ids:
            raise ValueError("required_task_ids must contain at least one task")
        object.__setattr__(self, "required_task_ids", tuple(self.required_task_ids))
        validate_identifier_mapping(self.expected_outputs, "expected_outputs")
        object.__setattr__(self, "expected_outputs", dict(self.expected_outputs))
        validate_json_object(self.metadata, "metadata")
        object.__setattr__(self, "metadata", deepcopy(self.metadata))
