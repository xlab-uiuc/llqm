"""In-memory job state and atomic handoffs between LLQM runtime components.

JobContext does not execute callbacks or contact backends. The Post-processor
claims continuations, invokes their handlers outside the job lock, stages their
products, and submits ContinuationRun. The runtime drains events/typed queues
and polls check_recovery_timeouts; this module starts no background threads.
All stored core records retain their read-only-by-convention payload contract.
"""

from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
import logging
from threading import RLock
from time import monotonic
from types import MappingProxyType
from uuid import uuid4

from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.types import JSONObject, ResourceType
from llqm.common.validation import validate_json_object, validate_nonempty_string, validate_nonnegative_real
from llqm.core._job_accounting import BudgetAssessment, BudgetState, UsageEntry, UsageLedger
from llqm.core.application import Application, Constraints
from llqm.core.artifact import Artifact, CalibrationSnapshot
from llqm.core.continuation import Continuation, ContinuationInputs
from llqm.core.result import ContinuationRun, ResourceUsage, TaskResult, TaskResultStatus
from llqm.core.task import Task, TaskType

__all__ = [
    "JobContext", "JobStatus", "TaskState", "ContinuationState", "ReportDisposition",
    "JobAttempt", "JobOutcome", "JobEvent", "TaskReservation", "ContinuationClaim",
    "BudgetAssessment", "BudgetState",
]


class JobStatus(StrEnum):
    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INFEASIBLE = "infeasible"


class TaskState(StrEnum):
    QUEUED = "queued"
    DISPATCHED = "dispatched"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ContinuationState(StrEnum):
    WAITING = "waiting"
    CLAIMED = "claimed"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    SUPERSEDED = "superseded"


class ReportDisposition(StrEnum):
    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    DISCARDED = "discarded"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class JobAttempt:
    attempt_id: int
    plan_versions: tuple[int, ...]
    status: JobStatus = JobStatus.ACTIVE
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class JobOutcome:
    status: JobStatus
    reason: str
    attempt_id: int
    candidate_artifact_id: str | None = None
    fidelity_passed: bool | None = None
    finished_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class JobEvent:
    """Runtime notification; subject identifies a retained record or blocked handler."""

    kind: str
    subject_id: str
    reason: str = ""
    deadline: float | None = None  # Monotonic time, not a wall-clock timestamp.


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskReservation:
    """A promised task ID and the registered producer responsible for creating it."""

    task_id: str
    creator_task_id: str | None = None
    creator_continuation_id: str | None = None

    def __post_init__(self) -> None:
        validate_nonempty_string(self.task_id, "reserved task_id")
        if (self.creator_task_id is None) == (self.creator_continuation_id is None):
            raise ValueError("reservation requires exactly one creator")
        validate_nonempty_string(self.creator_id, "reservation creator")
        if self.creator_task_id == self.task_id:
            raise ValueError("task cannot reserve its own creation")

    @property
    def creator_id(self) -> str:
        creator = self.creator_task_id if self.creator_task_id is not None else self.creator_continuation_id
        assert creator is not None  # Exactly one creator is validated at construction.
        return creator


@dataclass(frozen=True, slots=True, eq=False)
class ContinuationClaim:
    """An identity-checked invocation token and stable input mapping."""

    continuation: Continuation
    inputs: ContinuationInputs
    claim_id: str = field(default_factory=lambda: str(uuid4()))


@dataclass(frozen=True, slots=True)
class _Stage:
    artifacts: tuple[Artifact, ...] = ()
    tasks: tuple[Task, ...] = ()
    continuations: tuple[Continuation, ...] = ()
    reservations: tuple[TaskReservation, ...] = ()


class JobContext:
    """Authoritative state for one application and its cumulative execution cost.

    register() commits ready work into typed queues. ready_tasks() exposes it;
    dispatch() atomically admits work and reserves its projected usage before
    the Executor submits it. Estimates are permitted for admission; missing
    applicable evidence needs an explicit allow_uncertain policy decision.

    accept_result() counts correlated execution cost even when outputs are
    rejected or stale. publish_task_artifacts() is the separate publication
    transaction. claim_continuation()/stage_continuation()/finish_continuation()
    form the equivalent transaction for inline handlers and their new work.

    The default recovery window is 60 seconds. The owning runtime MUST poll
    check_recovery_timeouts() while a job is active. Blocked/rejected events
    let the Preprocessor choose recovery before this finite deadline.
    State claims prevent duplicate invocation within this process; persistence
    and restart recovery are outside this in-memory implementation.
    """

    def __init__(self, application: Application, *, job_id: str | None = None,
                 metadata: JSONObject | None = None, recovery_timeout_s: float = 60,
                 clock: Callable[[], float] = monotonic) -> None:
        if not isinstance(application, Application):
            raise TypeError("application must be an Application")
        self._job_id = str(uuid4()) if job_id is None else job_id
        validate_nonempty_string(self._job_id, "job_id")
        validate_nonnegative_real(recovery_timeout_s, "recovery_timeout_s")
        if not callable(clock):
            raise TypeError("clock must be callable")
        metadata = {} if metadata is None else metadata
        validate_json_object(metadata, "metadata")
        self._metadata = deepcopy(metadata)
        self._application = application
        self._clock = clock
        self._recovery_timeout = recovery_timeout_s
        self._lock = RLock()
        self._created_at = datetime.now(UTC)
        self._status = JobStatus.ACTIVE
        self._outcome = None
        self._plan_version = 0
        self._attempt_id = 0
        self._attempts = {0: JobAttempt(0, (0,))}
        self._plan_attempt = {0: 0}
        self._tasks: dict[str, Task] = {}
        self._continuations: dict[str, Continuation] = {}
        self._artifacts: dict[str, Artifact] = {}
        self._diagnostic_artifacts: dict[str, Artifact] = {}
        self._snapshots: dict[str, CalibrationSnapshot] = {}
        self._results: dict[str, TaskResult] = {}
        self._runs: dict[str, ContinuationRun] = {}
        self._task_results: dict[str, str] = {}
        self._continuation_runs: dict[str, str] = {}
        self._task_states: dict[str, TaskState] = {}
        self._continuation_states: dict[str, ContinuationState] = {}
        self._invalid_tasks: set[str] = set()
        self._invalid_artifacts: set[str] = set()
        self._invalid_snapshots: set[str] = set()
        self._published: dict[str, tuple[str, ...]] = {}
        self._routes: dict[str, str] = {}
        self._successors: dict[str, str] = {}
        self._reservations: dict[str, TaskReservation] = {}
        self._claims: dict[str, ContinuationClaim] = {}
        self._stages: dict[str, _Stage] = {}
        self._deadlines: dict[str, float] = {}
        self._warnings: set[tuple[str, str]] = set()
        self._queues: dict[TaskType, deque[str]] = defaultdict(deque)
        self._events: deque[JobEvent] = deque()
        self._ledger = UsageLedger()
        self._attempt_deadline: float | None = None

    @property
    def job_id(self) -> str:
        return self._job_id

    @property
    def application(self) -> Application:
        return self._application

    @property
    def created_at(self) -> datetime:
        return self._created_at

    @property
    def metadata(self) -> JSONObject:
        """Return a detached copy of submission metadata."""
        return deepcopy(self._metadata)

    @property
    def constraints(self) -> Constraints:
        return self.application.constraints

    @property
    def plan_version(self) -> int:
        return self._plan_version

    @property
    def attempt_id(self) -> int:
        return self._attempt_id

    @property
    def status(self) -> JobStatus:
        return self._status

    @property
    def outcome(self) -> JobOutcome | None:
        return self._outcome

    def _view(self, name: str) -> Mapping:
        with self._lock:
            return MappingProxyType(dict(getattr(self, name)))

    @property
    def tasks(self) -> Mapping[str, Task]:
        return self._view("_tasks")

    @property
    def continuations(self) -> Mapping[str, Continuation]:
        return self._view("_continuations")

    @property
    def artifacts(self) -> Mapping[str, Artifact]:
        return self._view("_artifacts")

    @property
    def diagnostic_artifacts(self) -> Mapping[str, Artifact]:
        return self._view("_diagnostic_artifacts")

    @property
    def snapshots(self) -> Mapping[str, CalibrationSnapshot]:
        return self._view("_snapshots")

    @property
    def results(self) -> Mapping[str, TaskResult]:
        return self._view("_results")

    @property
    def continuation_runs(self) -> Mapping[str, ContinuationRun]:
        return self._view("_runs")

    @property
    def task_states(self) -> Mapping[str, TaskState]:
        return self._view("_task_states")

    @property
    def continuation_states(self) -> Mapping[str, ContinuationState]:
        return self._view("_continuation_states")

    @property
    def attempts(self) -> Mapping[int, JobAttempt]:
        return self._view("_attempts")

    @property
    def usage_entries(self) -> Mapping[str, UsageEntry]:
        with self._lock:
            return MappingProxyType(dict(self._ledger.entries))

    def drain_events(self) -> tuple[JobEvent, ...]:
        with self._lock:
            events = tuple(self._events)
            self._events.clear()
            return events

    def _active(self) -> None:
        if self._status is not JobStatus.ACTIVE or self._attempts[self.attempt_id].status is not JobStatus.ACTIVE:
            raise ValueError("job has no active attempt")

    def register_snapshot(self, snapshot: CalibrationSnapshot) -> None:
        """Keep a reference to backend-owned evidence; never infer freshness."""
        if not isinstance(snapshot, CalibrationSnapshot):
            raise TypeError("snapshot must be a CalibrationSnapshot")
        with self._lock:
            existing = self._snapshots.get(snapshot.snapshot_id)
            if existing is not None and existing is not snapshot:
                raise ValueError("snapshot ID already registered")
            self._snapshots[snapshot.snapshot_id] = snapshot

    def _check_snapshot_ids(self, identifiers) -> None:
        for identifier in identifiers:
            if identifier not in self._snapshots:
                raise ValueError(f"unknown snapshot: {identifier}")
            if identifier in self._invalid_snapshots:
                raise ValueError(f"invalid snapshot: {identifier}")

    def _prepare_registration(self, tasks, continuations, reservations, artifacts=None, carry=()):
        available = self._artifacts if artifacts is None else artifacts
        new_tasks = self._unique(tasks, Task, "task_id")
        new_conts = self._unique(continuations, Continuation, "continuation_id")
        if (set(new_tasks) & set(new_conts) or
                (set(new_tasks) | set(new_conts)) & (self._tasks.keys() | self._continuations.keys())):
            raise ValueError("task/continuation ID already registered")
        all_tasks = self._tasks | new_tasks
        all_conts = self._continuations | new_conts
        new_res = self._unique(reservations, TaskReservation, "task_id")
        if new_res.keys() & (self._reservations.keys() | all_tasks.keys()):
            raise ValueError("reservation ID already used")
        all_res = self._reservations | new_res
        if all_res.keys() & all_conts.keys():
            raise ValueError("reserved task ID conflicts with a continuation ID")
        for record in (*tasks, *continuations):
            if record.job_id != self.job_id or record.plan_version != self.plan_version:
                raise ValueError("new work must belong to this job and active plan")
        for cid, cont in new_conts.items():
            for tid in cont.required_task_ids:
                if tid in carry:
                    continue
                if tid in self._routes:
                    raise ValueError("task already associated with another continuation")
                if tid not in all_tasks and tid not in all_res:
                    raise ValueError("required task needs a record or a creation reservation")
                if tid in all_tasks and all_tasks[tid].continuation_id != cid:
                    raise ValueError("task/continuation association mismatch")
        routes = dict(self._routes)
        for cid, cont in new_conts.items():
            for tid in cont.required_task_ids:
                if tid in routes and tid not in carry:
                    raise ValueError("ambiguous continuation membership")
                routes[tid] = cid
        for tid, task in new_tasks.items():
            if task.application_id != self.application.application_id:
                raise ValueError("task belongs to another application")
            if routes.get(tid) != task.continuation_id or task.continuation_id not in all_conts:
                raise ValueError("task must be a declared continuation member")
            if task.plan_version != all_conts[task.continuation_id].plan_version:
                raise ValueError("new task and continuation must share their originating plan")
            if self._continuation_states.get(task.continuation_id, ContinuationState.WAITING) is not ContinuationState.WAITING:
                raise ValueError("new task requires a waiting continuation")
            for aid in task.input_refs.values():
                if aid not in available or aid in self._invalid_artifacts:
                    raise ValueError("task input artifact is unavailable")
            self._check_snapshot_ids(task.calibration_snapshot_ids)
        for tid, reservation in new_res.items():
            owners = all_tasks if reservation.creator_task_id is not None else all_conts
            if reservation.creator_id not in owners or tid not in routes:
                raise ValueError("reservation needs a registered creator and a continuation")
            state = (self._task_states.get(reservation.creator_id) if reservation.creator_task_id
                     else self._continuation_states.get(reservation.creator_id))
            if state not in (None, TaskState.QUEUED, TaskState.DISPATCHED,
                             ContinuationState.WAITING, ContinuationState.CLAIMED) or reservation.creator_id in self._invalid_tasks:
                raise ValueError("reservation creator cannot produce new work")
        # Detect cycles in creation obligations, including a continuation waiting
        # on a task that only that same continuation could create.
        graph = {cid: tuple(c.required_task_ids) for cid, c in all_conts.items()}
        graph.update({tid: (r.creator_id,) for tid, r in all_res.items() if tid not in all_tasks})
        visiting, done = set(), set()
        def visit(node):
            if node in visiting:
                raise ValueError("cyclic task creation obligations")
            if node in done:
                return
            visiting.add(node)
            for parent in graph.get(node, ()):
                visit(parent)
            visiting.remove(node)
            done.add(node)
        for node in graph:
            visit(node)
        return new_tasks, new_conts, new_res, routes

    @staticmethod
    def _unique(records, record_type, field_name):
        result = {}
        for record in records:
            if not isinstance(record, record_type):
                raise TypeError(f"expected {record_type.__name__}")
            identifier = getattr(record, field_name)
            if identifier in result:
                raise ValueError(f"duplicate {field_name}")
            result[identifier] = record
        return result

    def _commit_registration(self, prepared) -> None:
        tasks, conts, reservations, routes = prepared
        self._tasks.update(tasks)
        self._continuations.update(conts)
        self._reservations.update(reservations)
        self._routes = routes
        for tid, task in tasks.items():
            self._task_states[tid] = TaskState.QUEUED
            self._queues[task.task_type].append(tid)
            self._reservations.pop(tid, None)
        for cid in conts:
            self._continuation_states[cid] = ContinuationState.WAITING

    def register(self, *, tasks: Sequence[Task] = (), continuations: Sequence[Continuation] = (),
                 reservations: Sequence[TaskReservation] = ()) -> None:
        """Atomically register complete associations and enqueue ready tasks."""
        with self._lock:
            self._active()
            if any(c.supersedes_continuation_id is not None for c in continuations):
                raise ValueError("use supersede() for replacement continuations")
            self._commit_registration(self._prepare_registration(tasks, continuations, reservations))

    def ready_tasks(self, task_type: TaskType | None = None) -> tuple[Task, ...]:
        with self._lock:
            if self.status is not JobStatus.ACTIVE:
                return ()
            return tuple(self._tasks[tid] for kind, queue in self._queues.items()
                         if task_type is None or kind == task_type for tid in queue
                         if self._task_states[tid] is TaskState.QUEUED and self._task_usable(tid))

    def _entry(self, owner, usage):
        if not isinstance(usage, ResourceUsage):
            raise TypeError("usage must be ResourceUsage")
        task = isinstance(owner, Task)
        quantum = task and owner.task_type.resource is ResourceType.QPU
        gpu = not task or owner.task_type.resource is ResourceType.GPU or bool(owner.resources.gpu_count)
        return UsageEntry(self._plan_attempt[owner.plan_version], usage, quantum, gpu)

    def budget_assessments(self, *, attempt_id: int | None = None) -> Mapping[str, BudgetAssessment]:
        with self._lock:
            if attempt_id is not None and attempt_id not in self._attempts:
                raise ValueError("unknown attempt")
            return MappingProxyType(self._ledger.assess(self.constraints, attempt_id=attempt_id))

    def _admit(self, owner, reservation, allow_uncertain):
        entry = self._entry(owner, reservation)
        for assessment in self._ledger.assess(self.constraints, additional=entry).values():
            if assessment.projected_exceeded or (assessment.missing and not allow_uncertain):
                raise ValueError("budget does not admit this reservation")
        return entry

    def dispatch(self, task_id: str, *, reservation: ResourceUsage = ResourceUsage(),
                 allow_uncertain: bool = False) -> Task:
        """Reserve cost and mark dispatched before an Executor performs submission."""
        with self._lock:
            self._active()
            task = self._tasks[task_id]
            if self._task_states[task_id] is not TaskState.QUEUED or not self._task_usable(task_id):
                raise ValueError("task is not dispatchable")
            entry = self._admit(task, reservation, allow_uncertain)
            self._ledger.reservations[task_id] = entry
            self._task_states[task_id] = TaskState.DISPATCHED
            self._queues[task.task_type].remove(task_id)
            return task

    def _task_usable(self, task_id):
        cid = self._routes.get(task_id)
        return (task_id not in self._invalid_tasks and cid is not None and
                self._continuation_states.get(cid) in (ContinuationState.WAITING, ContinuationState.CLAIMED)
                and all(aid not in self._invalid_artifacts for aid in self._tasks[task_id].input_refs.values()))

    def accept_result(self, result: TaskResult) -> ReportDisposition:
        """Record cost once; return whether successful outputs may be published.

        Duplicate IDs retain the first payload. Comparable report fields must
        agree; opaque SDK payloads are never compared or traversed.
        """
        if not isinstance(result, TaskResult):
            raise TypeError("result must be a TaskResult")
        with self._lock:
            task = self._tasks.get(result.task_id)
            if task is None or result.job_id != self.job_id or result.plan_version != task.plan_version:
                raise ValueError("result does not correlate to a registered task")
            previous = self._results.get(result.result_id)
            if previous is not None:
                if (previous.task_id, previous.status, previous.backend_id, previous.error,
                    previous.usage, previous.timing, set(previous.outputs), previous.execution_calibration_snapshot_id) != (
                    result.task_id, result.status, result.backend_id, result.error,
                    result.usage, result.timing, set(result.outputs), result.execution_calibration_snapshot_id):
                    raise ValueError("conflicting result ID")
                return ReportDisposition.DUPLICATE
            if result.task_id in self._task_results:
                raise ValueError("task already has a terminal result")
            self._results[result.result_id] = result
            self._task_results[result.task_id] = result.result_id
            self._task_states[result.task_id] = TaskState(result.status.value)
            self._ledger.reservations.pop(result.task_id, None)
            self._ledger.record(f"result:{result.result_id}", self._entry(task, result.usage))
            self._events.append(JobEvent("result_recorded", result.result_id))
            reason = None
            if task.backend_id is not None and result.backend_id is not None and task.backend_id != result.backend_id:
                reason = "execution backend violates task binding"
            sid = result.execution_calibration_snapshot_id
            if sid is not None and (sid not in self._snapshots or self._snapshots[sid].backend_id != result.backend_id):
                reason = "execution snapshot is unknown or belongs to another backend"
            if result.status is TaskResultStatus.SUCCEEDED and set(result.outputs) != set(task.expected_outputs):
                reason = "result outputs do not match expected_outputs"
            if reason:
                self._invalidate_task(result.task_id, reason)
                self.invalidate_artifacts((), reason=reason)
                self._creation_finished(result.task_id)
                self._events.append(JobEvent("result_rejected", result.result_id, reason))
                return ReportDisposition.REJECTED
            if result.status is not TaskResultStatus.SUCCEEDED:
                self._invalidate_task(result.task_id, result.error or result.status.value)
                self.invalidate_artifacts((), reason=result.error or result.status.value)
                self._creation_finished(result.task_id)
                return ReportDisposition.DISCARDED
            self._creation_finished(result.task_id)
            if self.status is not JobStatus.ACTIVE or not self._task_usable(result.task_id):
                return ReportDisposition.DISCARDED
            if sid in self._invalid_snapshots:
                self._invalidate_task(result.task_id, "execution snapshot invalidated")
                self.invalidate_artifacts((), reason="execution snapshot invalidated")
                return ReportDisposition.DISCARDED
            return ReportDisposition.ACCEPTED

    def _validate_artifacts(self, artifacts, owner, available, *, result=None, inputs=()):
        records = self._unique(artifacts, Artifact, "artifact_id")
        staged_ids = {a.artifact_id for stage in self._stages.values() for a in stage.artifacts}
        if records.keys() & (self._artifacts.keys() | self._diagnostic_artifacts.keys() | staged_ids):
            raise ValueError("artifact ID already registered")
        if len({a.output_name for a in artifacts}) != len(artifacts):
            raise ValueError("duplicate output name")
        if {a.output_name: a.kind for a in artifacts} != owner.expected_outputs:
            raise ValueError("artifact outputs do not match declaration")
        for artifact in artifacts:
            if artifact.job_id != self.job_id or artifact.plan_version != owner.plan_version:
                raise ValueError("artifact ownership/plan mismatch")
            if isinstance(owner, Task):
                if artifact.producer_task_id != owner.task_id:
                    raise ValueError("artifact task producer mismatch")
                snapshots = set(owner.calibration_snapshot_ids)
                if result.execution_calibration_snapshot_id:
                    snapshots.add(result.execution_calibration_snapshot_id)
                if (set(artifact.dependency_ids) != set(owner.input_refs.values()) or
                        set(artifact.calibration_snapshot_ids) != snapshots or
                        artifact.backend_id != result.backend_id or artifact.layout != owner.layout or
                        artifact.configuration != owner.configuration or
                        artifact.data is not result.outputs[artifact.output_name]):
                    raise ValueError("artifact does not preserve task/result provenance or payload")
            else:
                if artifact.producer_continuation_id != owner.continuation_id:
                    raise ValueError("artifact continuation producer mismatch")
                if not set(inputs) <= set(artifact.dependency_ids):
                    raise ValueError("inline artifact must retain input dependencies")
            for aid in artifact.dependency_ids:
                if aid not in available or aid in self._invalid_artifacts:
                    raise ValueError("artifact dependency unavailable")
            self._check_snapshot_ids(artifact.calibration_snapshot_ids)
        return records

    def publish_task_artifacts(self, task_id: str, artifacts: Sequence[Artifact]) -> None:
        """Publish a complete output set, constructed by the Post-processor."""
        with self._lock:
            self._active()
            task = self._tasks[task_id]
            result = self._results[self._task_results[task_id]]
            if task_id in self._published or result.status is not TaskResultStatus.SUCCEEDED or not self._task_usable(task_id):
                raise ValueError("task outputs cannot be published")
            records = self._validate_artifacts(artifacts, task, self._artifacts, result=result)
            self._artifacts.update(records)
            self._published[task_id] = tuple(records)

    def _input_snapshot_ids(self, artifact_id, visited):
        if artifact_id in visited:
            return set()
        visited.add(artifact_id)
        artifact = self._artifacts[artifact_id]
        snapshots = set(artifact.calibration_snapshot_ids)
        for parent in artifact.dependency_ids:
            snapshots.update(self._input_snapshot_ids(parent, visited))
        return snapshots

    def _common_snapshot_ok(self, continuation) -> bool:
        by_backend = defaultdict(set)
        for tid in continuation.required_task_ids:
            task = self._tasks[tid]
            result = self._results[self._task_results[tid]]
            snapshots = set(task.calibration_snapshot_ids)
            for aid in task.input_refs.values():
                snapshots.update(self._input_snapshot_ids(aid, set()))
            sid = result.execution_calibration_snapshot_id
            if sid is not None:
                snapshots.add(sid)
            elif (continuation.continuation_id, tid) not in self._warnings:
                self._warnings.add((continuation.continuation_id, tid))
                logging.getLogger(__name__).warning(
                    "Unknown execution snapshot for task %s in continuation %s; assuming compatibility",
                    tid, continuation.continuation_id,
                )
                self._events.append(JobEvent("snapshot_assumed", tid, continuation.continuation_id))
            for sid in snapshots:
                if sid in self._invalid_snapshots:
                    return False
                by_backend[self._snapshots[sid].backend_id].add(sid)
        return all(len(identifiers) <= 1 for identifiers in by_backend.values())

    def claim_continuation(self, continuation_id: str, *, reservation: ResourceUsage = ResourceUsage(),
                           allow_uncertain: bool = False) -> ContinuationClaim | None:
        """Claim once when inputs are published; the caller executes the handler."""
        with self._lock:
            self._active()
            continuation = self._continuations[continuation_id]
            if self._continuation_states[continuation_id] is not ContinuationState.WAITING:
                return None
            for tid in continuation.required_task_ids:
                if tid not in self._published:
                    return None
                if not self._task_usable(tid) or any(a in self._invalid_artifacts for a in self._published[tid]):
                    self._block(continuation_id, "required input is invalid")
                    return None
            if continuation.requires_common_snapshot and not self._common_snapshot_ok(continuation):
                for tid in continuation.required_task_ids:
                    self._invalid_tasks.add(tid)
                    self._invalid_artifacts.update(self._published.get(tid, ()))
                self._block(continuation_id, "known calibration disagreement; refresh required")
                self.invalidate_artifacts((), reason="known calibration disagreement")
                return None
            entry = self._admit(continuation, reservation, allow_uncertain)
            inputs = MappingProxyType({tid: tuple(self._artifacts[a] for a in self._published[tid])
                                       for tid in continuation.required_task_ids})
            claim = ContinuationClaim(continuation, inputs)
            self._claims[continuation_id] = claim
            self._stages[claim.claim_id] = _Stage()
            self._ledger.reservations[continuation_id] = entry
            self._continuation_states[continuation_id] = ContinuationState.CLAIMED
            return claim

    def _check_claim(self, claim):
        if not isinstance(claim, ContinuationClaim) or self._claims.get(claim.continuation.continuation_id) is not claim:
            raise ValueError("unknown continuation claim")

    def stage_continuation(self, claim: ContinuationClaim | str, *, artifacts: Sequence[Artifact] = (),
                           tasks: Sequence[Task] = (), continuations: Sequence[Continuation] = (),
                           reservations: Sequence[TaskReservation] = ()) -> None:
        """Accumulate handler products without exposing artifacts or queue entries.

        A handler bound to this job can pass its continuation ID, preserving
        the handler(inputs) interface. The Post-processor uses the claim token
        when reporting completion. Each continuation can be claimed only once.
        """
        with self._lock:
            self._active()
            if isinstance(claim, str):
                claim = self._claims.get(claim)
            self._check_claim(claim)
            if self._continuation_states[claim.continuation.continuation_id] is not ContinuationState.CLAIMED:
                raise ValueError("claim is no longer active")
            for records, cls, key in ((artifacts, Artifact, "artifact_id"), (tasks, Task, "task_id"),
                                     (continuations, Continuation, "continuation_id"),
                                     (reservations, TaskReservation, "task_id")):
                self._unique(records, cls, key)
            for artifact in artifacts:
                if (artifact.job_id, artifact.producer_continuation_id, artifact.plan_version) != (
                        self.job_id, claim.continuation.continuation_id, claim.continuation.plan_version):
                    raise ValueError("staged artifact producer/ownership mismatch")
            old = self._stages[claim.claim_id]
            combined = self._unique(old.artifacts + tuple(artifacts), Artifact, "artifact_id")
            other_ids = {a.artifact_id for key, stage in self._stages.items()
                         if key != claim.claim_id for a in stage.artifacts}
            if combined.keys() & (self._artifacts.keys() | self._diagnostic_artifacts.keys() | other_ids):
                raise ValueError("artifact ID already registered or staged")
            self._stages[claim.claim_id] = _Stage(old.artifacts + tuple(artifacts), old.tasks + tuple(tasks),
                                                old.continuations + tuple(continuations), old.reservations + tuple(reservations))

    def finish_continuation(self, claim: ContinuationClaim, run: ContinuationRun) -> ReportDisposition:
        """Count inline cost, then atomically commit or discard the handler's stage."""
        if not isinstance(run, ContinuationRun):
            raise TypeError("run must be a ContinuationRun")
        with self._lock:
            self._check_claim(claim)
            cont = claim.continuation
            if (run.job_id, run.continuation_id, run.plan_version) != (self.job_id, cont.continuation_id, cont.plan_version):
                raise ValueError("run correlation mismatch")
            if run.run_id in self._runs:
                old = self._runs[run.run_id]
                if (old.continuation_id, old.status, old.usage, set(old.published_artifact_ids), old.timing, old.error) != (
                        run.continuation_id, run.status, run.usage, set(run.published_artifact_ids), run.timing, run.error):
                    raise ValueError("conflicting run ID")
                return ReportDisposition.DUPLICATE
            cid = cont.continuation_id
            if cid in self._continuation_runs:
                raise ValueError("continuation already has a terminal run")
            self._runs[run.run_id] = run
            self._continuation_runs[cid] = run.run_id
            self._ledger.reservations.pop(cid, None)
            self._ledger.record(f"run:{run.run_id}", self._entry(cont, run.usage))
            self._events.append(JobEvent("continuation_recorded", run.run_id))
            stage = self._stages.pop(claim.claim_id)
            if self.status is not JobStatus.ACTIVE or self._continuation_states[cid] is not ContinuationState.CLAIMED:
                self._diagnostic_artifacts.update({a.artifact_id: a for a in stage.artifacts})
                return ReportDisposition.DISCARDED
            if run.status is not TaskResultStatus.SUCCEEDED:
                self._diagnostic_artifacts.update({a.artifact_id: a for a in stage.artifacts})
                self._block(cid, run.error or run.status.value)
                self._continuation_states[cid] = ContinuationState.FAILED
                self._creation_finished(cid)
                return ReportDisposition.DISCARDED
            try:
                if set(run.published_artifact_ids) != {a.artifact_id for a in stage.artifacts}:
                    raise ValueError("run artifact IDs do not match staged artifacts")
                inputs = {a.artifact_id for group in claim.inputs.values() for a in group}
                records = self._validate_artifacts(stage.artifacts, cont, self._artifacts, inputs=inputs)
                if any(c.supersedes_continuation_id for c in stage.continuations):
                    raise ValueError("supersession must be coordinated outside a handler")
                prepared = self._prepare_registration(stage.tasks, stage.continuations, stage.reservations,
                                                       self._artifacts | records)
            except (ValueError, TypeError) as exc:
                self._diagnostic_artifacts.update({a.artifact_id: a for a in stage.artifacts})
                self._block(cid, str(exc))
                self._creation_finished(cid)
                return ReportDisposition.REJECTED
            self._artifacts.update(records)
            self._published[cid] = tuple(records)
            self._commit_registration(prepared)
            self._continuation_states[cid] = ContinuationState.SUCCEEDED
            self._creation_finished(cid)
            return ReportDisposition.ACCEPTED

    def _block(self, cid, reason):
        if self._continuation_states[cid] in (ContinuationState.BLOCKED, ContinuationState.FAILED, ContinuationState.SUPERSEDED):
            return
        self._continuation_states[cid] = ContinuationState.BLOCKED
        self._invalid_artifacts.update(self._published.get(cid, ()))
        if self.status is JobStatus.ACTIVE:
            deadline = self._clock() + self._recovery_timeout
            self._deadlines[cid] = deadline
            self._events.append(JobEvent("continuation_blocked", cid, reason, deadline))
        self._creation_finished(cid)

    def _creation_finished(self, creator_id):
        for tid, reservation in tuple(self._reservations.items()):
            if reservation.creator_id == creator_id and tid not in self._tasks:
                cid = self._routes[tid]
                self._block(cid, f"reserved task {tid} was not created by {creator_id}")

    def _invalidate_task(self, tid, reason):
        if tid in self._invalid_tasks:
            return
        cid = self._routes.get(tid)
        members = (tid,)
        if cid and self._continuations[cid].requires_common_snapshot:
            members = self._continuations[cid].required_task_ids
        # Fan-in groups can contain thousands of independent executions;
        # invalidate peers iteratively rather than recursively visiting each.
        invalidated = []
        for member in members:
            if member in self._tasks and member not in self._invalid_tasks:
                self._invalid_tasks.add(member)
                self._invalid_artifacts.update(self._published.get(member, ()))
                if self._task_states[member] is TaskState.DISPATCHED:
                    self._events.append(JobEvent("cancel_task", member, reason))
                invalidated.append(member)
        if cid:
            self._block(cid, reason)
        for member in invalidated:
            self._creation_finished(member)

    def invalidate_artifacts(self, artifact_ids: Sequence[str], *, reason: str) -> None:
        """Apply a Drift Gate decision through consumers and derived outputs."""
        with self._lock:
            validate_nonempty_string(reason, "reason")
            if any(aid not in self._artifacts for aid in artifact_ids):
                raise ValueError("unknown artifact")
            self._invalid_artifacts.update(artifact_ids)
            changed = True
            while changed:
                before = (len(self._invalid_artifacts), len(self._invalid_tasks))
                for aid, artifact in self._artifacts.items():
                    if set(artifact.dependency_ids) & self._invalid_artifacts:
                        self._invalid_artifacts.add(aid)
                    if aid in self._invalid_artifacts and artifact.producer_task_id:
                        self._invalidate_task(artifact.producer_task_id, reason)
                    elif aid in self._invalid_artifacts and artifact.producer_continuation_id:
                        self._block(artifact.producer_continuation_id, reason)
                for tid, task in self._tasks.items():
                    if set(task.input_refs.values()) & self._invalid_artifacts:
                        self._invalidate_task(tid, reason)
                changed = before != (len(self._invalid_artifacts), len(self._invalid_tasks))

    def invalidate_snapshot(self, snapshot_id: str, *, reason: str) -> None:
        with self._lock:
            validate_nonempty_string(reason, "reason")
            if snapshot_id not in self._snapshots:
                raise ValueError("unknown snapshot")
            self._invalid_snapshots.add(snapshot_id)
            for tid, task in self._tasks.items():
                result_id = self._task_results.get(tid)
                executed_on = self._results[result_id].execution_calibration_snapshot_id if result_id is not None else None
                if snapshot_id in task.calibration_snapshot_ids or executed_on == snapshot_id:
                    self._invalidate_task(tid, reason)
            self.invalidate_artifacts([aid for aid, a in self._artifacts.items()
                                       if snapshot_id in a.calibration_snapshot_ids], reason=reason)

    def artifact_is_usable(self, artifact_id: str) -> bool:
        with self._lock:
            return artifact_id in self._artifacts and artifact_id not in self._invalid_artifacts

    def advance_plan(self) -> int:
        with self._lock:
            self._active()
            self._plan_version += 1
            self._plan_attempt[self.plan_version] = self.attempt_id
            attempt = self._attempts[self.attempt_id]
            self._attempts[self.attempt_id] = replace(attempt, plan_versions=attempt.plan_versions + (self.plan_version,))
            return self.plan_version

    def supersede(self, continuation: Continuation, *, tasks: Sequence[Task] = (),
                  reservations: Sequence[TaskReservation] = ()) -> None:
        """Replace one active leaf and explicitly carry only its still-valid members."""
        with self._lock:
            self._active()
            old_id = continuation.supersedes_continuation_id
            if old_id not in self._continuations or old_id in self._successors:
                raise ValueError("supersession needs an unreplaced predecessor")
            old = self._continuations[old_id]
            if self._plan_attempt[old.plan_version] != self.attempt_id or continuation.plan_version <= old.plan_version:
                raise ValueError("supersession must advance the plan within this attempt")
            carried = set(old.required_task_ids) & set(continuation.required_task_ids)
            if carried and (old.requires_common_snapshot or continuation.requires_common_snapshot):
                raise ValueError("common-snapshot groups cannot carry members")
            for tid in carried:
                if tid not in self._tasks or tid in self._invalid_tasks:
                    raise ValueError("cannot carry invalid or uncreated tasks")
            prepared = self._prepare_registration(tasks, (continuation,), reservations, carry=carried)
            self._successors[old_id] = continuation.continuation_id
            self._continuation_states[old_id] = ContinuationState.SUPERSEDED
            self._deadlines.pop(old_id, None)
            for tid in set(old.required_task_ids) - carried:
                if tid in self._tasks:
                    self._invalidate_task(tid, "superseded work")
            self._invalid_artifacts.update(self._published.get(old_id, ()))
            self._commit_registration(prepared)
            self.invalidate_artifacts((), reason="superseded dependencies")

    def active_continuation(self, continuation_id: str) -> str:
        with self._lock:
            if continuation_id not in self._continuations:
                raise ValueError("unknown continuation")
            while continuation_id in self._successors:
                continuation_id = self._successors[continuation_id]
            return continuation_id

    def check_recovery_timeouts(self) -> bool:
        """Called periodically by the runtime; unresolved blocked work fails the job."""
        with self._lock:
            if self.status is JobStatus.ACTIVE:
                expired = [cid for cid, deadline in self._deadlines.items() if self._clock() >= deadline]
                if expired or (self._attempt_deadline is not None and self._clock() >= self._attempt_deadline):
                    subject = expired[0] if expired else "attempt recovery"
                    self.terminate(JobStatus.FAILED, reason=f"recovery deadline expired: {subject}")
                    return True
            return False

    def end_attempt(self, *, reason: str) -> None:
        """Explicit recovery boundary; the caller must start another attempt or terminate."""
        with self._lock:
            self._active()
            validate_nonempty_string(reason, "reason")
            self._attempts[self.attempt_id] = replace(self._attempts[self.attempt_id], status=JobStatus.FAILED, reason=reason)
            for tid in self._tasks:
                self._invalidate_task(tid, reason)
            for cid in self._continuations:
                self._block(cid, reason)
            self.invalidate_artifacts((), reason=reason)
            self._deadlines.clear()
            self._attempt_deadline = self._clock() + self._recovery_timeout

    def start_attempt(self) -> JobAttempt:
        with self._lock:
            if self.status is not JobStatus.ACTIVE or self._attempts[self.attempt_id].status is JobStatus.ACTIVE:
                raise ValueError("previous attempt must be ended before retry")
            self._attempt_id += 1
            self._plan_version += 1
            attempt = JobAttempt(self.attempt_id, (self.plan_version,))
            self._attempts[self.attempt_id] = attempt
            self._plan_attempt[self.plan_version] = self.attempt_id
            self._attempt_deadline = None
            return attempt

    def record_memory_peak(self, measurement: Measurement) -> None:
        """Record externally collected whole-job host+device concurrent peak bytes.

        This must cover all usage accepted so far; later reports make coverage
        incomplete again. Individual task peaks are never treated as this value.
        """
        ResourceUsage(peak_memory_bytes=measurement)
        with self._lock:
            self._ledger.memory_peak = measurement
            if measurement.status is MeasurementStatus.OBSERVED:
                self._ledger.memory_observed_lower_bound = max(self._ledger.memory_observed_lower_bound, measurement.value)
            self._ledger.memory_revision = len(self._ledger.entries)

    def finalize(self, candidate_artifact_id: str, *, fidelity_passed: bool,
                 reason: str, allow_uncertain_budget: bool = False) -> JobOutcome:
        """Accept a checker verdict; failed fidelity terminates without automatic reruns."""
        with self._lock:
            self._active()
            if not isinstance(fidelity_passed, bool):
                raise TypeError("fidelity_passed must be a bool")
            if not self.artifact_is_usable(candidate_artifact_id):
                raise ValueError("candidate artifact is unavailable")
            artifact = self._artifacts[candidate_artifact_id]
            if self._plan_attempt[artifact.plan_version] != self.attempt_id:
                raise ValueError("candidate belongs to another attempt")
            status = JobStatus.COMPLETED if fidelity_passed else JobStatus.FAILED
            if fidelity_passed:
                if self._ledger.reservations or self.ready_tasks() or self._deadlines:
                    raise ValueError("job still has outstanding work or recovery")
                if any(s in (ContinuationState.WAITING, ContinuationState.CLAIMED) for s in self._continuation_states.values()):
                    raise ValueError("job still has pending continuations")
                checks = self._ledger.assess(self.constraints)
                if any(c.state is BudgetState.EXCEEDED for c in checks.values()):
                    status = JobStatus.FAILED
                elif not allow_uncertain_budget and any(c.state is BudgetState.UNCERTAIN for c in checks.values()):
                    raise ValueError("budget compliance is uncertain")
            return self._terminate(status, reason, candidate_artifact_id, fidelity_passed)

    def terminate(self, status: JobStatus, *, reason: str) -> JobOutcome:
        """Record explicit failure, cancellation, or planning infeasibility."""
        with self._lock:
            if not isinstance(status, JobStatus) or status not in (JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.INFEASIBLE):
                raise ValueError("use finalize() for completion")
            return self._terminate(status, reason)

    def _terminate(self, status, reason, candidate=None, verdict=None):
        validate_nonempty_string(reason, "reason")
        if self.status is not JobStatus.ACTIVE:
            raise ValueError("job is already terminal")
        self._status = status
        self._outcome = JobOutcome(status, reason, self.attempt_id, candidate, verdict)
        self._attempts[self.attempt_id] = replace(self._attempts[self.attempt_id], status=status, reason=reason)
        for tid, state in tuple(self._task_states.items()):
            if state in (TaskState.QUEUED, TaskState.DISPATCHED):
                self._invalidate_task(tid, reason)
                if state is TaskState.QUEUED:
                    self._task_states[tid] = TaskState.CANCELLED
        self._deadlines.clear()
        self._events.append(JobEvent("job_finished", self.job_id, reason))
        return self._outcome
