"""The execution state and records for a submitted application.

JobContext owns tasks, continuations, artifacts, attempts, and resource
accounting. The Post-processor collects results and invokes continuation
handlers; the Drift Gate decides when calibration evidence is invalid.
JobContext checks their inputs and applies their decisions.

The runtime submits queued tasks, handles notifications, and calls
``check_recovery_timeouts`` while the job is active. Stored records and SDK
payloads remain read-only by convention.
"""

import logging
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from threading import RLock
from time import monotonic
from types import MappingProxyType
from uuid import uuid4

from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.types import JSONObject, ResourceType
from llqm.common.validation import validate_json_object, validate_nonempty_string, validate_nonnegative_real
from llqm.core._job_accounting import BudgetAssessment, BudgetState, UsageEntry, UsageLedger
from llqm.core.application import Application, Classification, Constraints
from llqm.core.artifact import Artifact, ArtifactKind, CalibrationSnapshot
from llqm.core.continuation import Continuation, ContinuationInputs
from llqm.core.result import ContinuationRun, ResourceUsage, TaskResult, TaskResultStatus, TaskTiming
from llqm.core.task import Task, TaskType

__all__ = [
    "JobContext", "JobStatus", "TaskState", "ContinuationState", "ReportDisposition",
    "JobAttempt", "JobOutcome", "JobEvent", "TaskReservation", "ContinuationClaim",
    "BudgetAssessment", "BudgetState", "BudgetAdmissionError", "describe_job"
]


class JobStatus(StrEnum):
    """The current state of a job or attempt.

    ``ACTIVE`` means work or recovery can continue. The remaining values
    describe a terminal outcome: completed, failed, cancelled, or
    infeasible.
    """

    ACTIVE = "active"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INFEASIBLE = "infeasible"


class TaskState(StrEnum):
    """The execution progress of a registered task.

    ``DISPATCHED`` means the Executor can submit the task; it does not
    establish that the backend has started running it. A successful task
    keeps its execution outcome and resource usage even if its outputs are
    later invalidated.
    """

    QUEUED = "queued"
    DISPATCHED = "dispatched"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ContinuationState(StrEnum):
    """The readiness and execution state of a continuation.

    ``WAITING`` means the required outputs are not yet claimed. ``CLAIMED``
    allows one handler invocation. ``SUCCEEDED`` records an accepted
    invocation whose staged outputs and work were committed; it is kept even
    if those outputs are later invalidated, since progress and validity are
    separate. ``BLOCKED`` requires a recovery decision, and ``FAILED``
    records an unsuccessful invocation. ``SUPERSEDED`` means a replacement
    continuation receives the retained tasks' results.

    Typical transitions::

    register ──> WAITING ──claim──> CLAIMED ──finish ok──> SUCCEEDED
                    │                  │
                    │                  └──finish failed──> FAILED ─┐
                    │                                              │
                    └──member failed / invalidated──> BLOCKED ─────┴──supersede──> SUPERSEDED
                                                                (the replacement starts as WAITING)
    """

    WAITING = "waiting"
    CLAIMED = "claimed"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"
    SUPERSEDED = "superseded"


class ReportDisposition(StrEnum):
    """The result of processing a task report or continuation run.

    ``ACCEPTED`` allows task outputs to be published or confirms that a
    handler's staged outputs and work were committed. ``DUPLICATE`` leaves
    state and accounting unchanged. ``DISCARDED`` means the report is sound but its
    outputs are not wanted; retains cost but excludes outputs from failed or
    obsolete work. ``REJECTED`` means the report itself broke the contract;
    retains cost when output validation fails. Reports with incorrect
    ownership or conflicting terminal results raise an exception.
    """

    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    DISCARDED = "discarded"
    REJECTED = "rejected"


class BudgetAdmissionError(ValueError):
    """A proposed reservation that the job's budgets do not admit.

    Raised by ``dispatch`` and ``claim_continuation`` when recorded usage
    plus the reservation projects an overrun, or when applicable evidence is
    missing and uncertainty was not allowed. It is a ValueError, so callers
    can still treat it as a rejected request, while the Planner can tell a
    budget refusal apart from a task that is no longer dispatchable.
    """


@dataclass(frozen=True, slots=True)
class JobAttempt:
    """One execution attempt and the plan versions used within it.

    ``attempt_id`` identifies the attempt, and ``plan_versions`` lists its
    revisions. JobContext replaces this record when the plan or status
    changes. Resource usage remains part of the job's total across attempts.
    """

    attempt_id: int
    plan_versions: tuple[int, ...]
    status: JobStatus = JobStatus.ACTIVE
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class JobOutcome:
    """The final job status and the candidate assessed for fidelity.

    ``candidate_artifact_id`` and ``fidelity_passed`` retain the achieved
    output and checker verdict when supplied. A failed fidelity check can
    still retain a candidate, and a passing check can still exceed a
    resource budget. ``fidelity_passed`` is None when no candidate was
    assessed, including a completion for which no fidelity threshold was
    requested: None never means that fidelity was measured. Late reports
    update accounting without changing this outcome. ``fidelity_assessment``
    is the checker's JSON evidence (metric, reference source, value,
    uncertainty) when a candidate was assessed.
    """

    status: JobStatus
    reason: str
    attempt_id: int
    candidate_artifact_id: str | None = None
    fidelity_passed: bool | None = None
    finished_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    fidelity_assessment: JSONObject | None = None


@dataclass(frozen=True, slots=True)
class JobEvent:
    """A notification for the runtime to collect with ``drain_events``.

    ``kind`` identifies the event, such as a recorded result or a
    cancellation request. ``subject_id`` names the corresponding report,
    task, continuation, or job. ``deadline`` is an optional recovery
    deadline in monotonic seconds. The runtime carries out requested
    actions; creating an event does not itself cancel backend work.
    """

    kind: str
    subject_id: str
    reason: str = ""
    deadline: float | None = None  # Monotonic time, not a wall-clock timestamp.


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskReservation:
    """A future task ID and the continuation whose handler will create it.

    A fan-in continuation must declare its complete ``required_task_ids``
    when it is registered, so it fires once, after all members. In
    streaming pipelines the members do not exist yet. For PEC, the
    sampling phase registers construction tasks ``build-i`` with
    continuations ``cons-i``, and estimation ``est`` needs QPU tasks
    ``q-i`` that each ``cons-i`` creates when its construction finishes.
    Reserving ``q-i`` with creator ``cons-i`` lets ``est`` declare its full
    set up front while each ``q-i`` is created as soon as it can run::

        register(tasks=(build_1, ...), continuations=(cons_1, ..., est),
                 reservations=(TaskReservation(task_id="q-1",
                                               creator_continuation_id="cons-1"), ...))

    Only continuation handlers register new work, so the creator is always
    a continuation, and only that creator can register the reserved task.
    Naming it makes every promise accountable:

    - Fulfilled: the creator stages the task and finishes successfully; the
      task is queued and the reservation removed.
    - Abandoned: the creator finishes, fails, or is blocked without creating
      it; the consumer is blocked with a recovery deadline instead of
      waiting forever.
    - Transferred: when the creator is superseded, its replacement inherits
      the obligation.
    - Carried: when the consumer is superseded, the replacement can keep the
      reserved ID while its creator can still create it.
    - Dropped: when the consumer is superseded without keeping it; a task
      later staged for it is discarded without failing the creator.

    Creation cycles (a continuation waiting on a task only it could create)
    are rejected at registration. If a phase decides to create all members at once,
    it needs no reservations. The reserved task enters a queue only after
    registration.
    """

    task_id: str
    creator_continuation_id: str

    def __post_init__(self) -> None:
        """Validate the reserved and creator identifiers."""
        validate_nonempty_string(self.task_id, "reserved task_id")
        validate_nonempty_string(self.creator_continuation_id, "reservation creator")


@dataclass(frozen=True, slots=True, eq=False)
class ContinuationClaim:
    """Permission to invoke one continuation with its collected inputs.

    ``inputs`` maps required task IDs to their published artifacts.
    JobContext checks the claim by identity when the Post-processor reports
    completion. Inputs remain read-only by convention. If they become
    invalid while the handler runs, its usage is recorded but its outputs
    are not published.
    """

    continuation: Continuation
    inputs: ContinuationInputs
    claim_id: str = field(default_factory=lambda: str(uuid4()))


@dataclass(frozen=True, slots=True)
class _Stage:
    """Artifacts and new work held until a continuation completes successfully.

    ``candidate`` names a staged artifact the handler submits as the job's
    candidate final result.
    """

    artifacts: tuple[Artifact, ...] = ()
    tasks: tuple[Task, ...] = ()
    continuations: tuple[Continuation, ...] = ()
    reservations: tuple[TaskReservation, ...] = ()
    candidate: str | None = None


class JobContext:
    """The records and mutable execution state for one submitted application.

    ``register`` checks new tasks and continuations and places ready tasks
    in typed queues. ``dispatch`` checks budgets and reserves the selected
    task's expected usage before the Executor submits it.

    The Post-processor records each task result with ``accept_result`` and
    publishes its artifacts with ``publish_task_artifacts``. For inline
    work, ``claim_continuation`` provides the inputs, ``stage_continuation``
    holds the handler's outputs and new work, and ``finish_continuation``
    accepts or discards them together. Handlers execute outside the job
    lock.

    Constraints come from the application and apply across all attempts.
    Reports from failed, cancelled, or superseded work still contribute to
    resource usage. Estimates remain labelled, and missing applicable
    evidence requires an explicit policy decision.

    The runtime calls ``check_recovery_timeouts`` to enforce the recovery
    window, which defaults to 60 seconds. JobContext keeps state in memory
    and does not implement restart recovery. Registry properties return
    read-only copies of mappings while retaining record and payload
    references. Private state helpers use the caller's job lock unless they
    acquire it themselves.
    """

    def __init__(self, application: Application, *, job_id: str | None = None,
                 metadata: JSONObject | None = None, recovery_timeout_s: float = 60,
                 clock: Callable[[], float] = monotonic) -> None:
        """Create attempt zero and plan zero for a submitted application.

        Constraints come from the application. Submission metadata is copied;
        the application itself remains a reference. ``clock`` supplies
        monotonic seconds for recovery deadlines, independently of UTC record
        timestamps. ``recovery_timeout_s`` bounds unresolved recovery waits.
        """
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

        # Maps artifact IDs to an artifact instance
        self._artifacts: dict[str, Artifact] = {}

        # Maps artifact kinds to a list of the IDs of that kind
        # Useful for getting all artifacts of a kind without having to search
        self._artifact_types: dict[ArtifactKind, list[str]] = defaultdict(list)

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
        self._expired_snapshots: set[str] = set()
        self._invalid_continuations: set[str] = set()
        self._dropped_reservations: set[str] = set()
        self._published: dict[str, tuple[str, ...]] = {}
        self._candidates: list[str] = []

        # Maps each task ID to the continuation that currently receives that task's result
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
        """Stable identity shared by all records owned by this job."""
        return self._job_id

    @property
    def application(self) -> Application:
        """Submitted application record, retained by reference."""
        return self._application

    @property
    def created_at(self) -> datetime:
        """UTC timestamp when this context was created."""
        return self._created_at

    @property
    def metadata(self) -> JSONObject:
        """Return a detached copy of submission metadata."""
        return deepcopy(self._metadata)

    @property
    def constraints(self) -> Constraints:
        """Application constraints used across every attempt and plan revision."""
        return self.application.constraints

    def set_classification(self, classification: Classification) -> Application:
        """Attach the Classifier's output to the job's application (step 2).

        JobContext is created before classification, so this replaces the
        application with ``application.with_classification``, which keeps its
        ID, program, hints, and constraints. It is allowed only before any
        task or continuation is registered, because the Preprocessor's
        decisions depend on it. Return the classified application.
        """
        with self._lock:
            self._active()
            if self._tasks or self._continuations:
                raise ValueError("classification must be attached before work is registered")
            self._application = self._application.with_classification(classification)
            return self._application

    @property
    def plan_version(self) -> int:
        """Return the newest plan version of the job.

        A plan version is a job-wide counter that stamps each task,
        continuation, artifact, and report with the plan revision it was
        created under. It starts at 0, increases with ``advance_plan`` (a
        refresh within the attempt) and ``start_attempt`` (a retry), and is
        never reused, so each version maps to exactly one attempt. A
        record's version never changes; a result keeps its task's version
        even after that plan is superseded.

        Versions decide which attempt work and cost belong to, and order
        revisions: new work must use a plan of the current attempt (not
        necessarily this newest one, so a refresh in one branch does not
        reject another branch's work), a task shares its continuation's
        version, and ``supersede`` requires this newest version. A version
        never decides on its own whether a result is stale: a carried task
        keeps its older version, so current membership and validity decide.
        """
        return self._plan_version

    @property
    def attempt_id(self) -> int:
        """Identifier of the latest attempt, including after it has ended."""
        return self._attempt_id

    @property
    def status(self) -> JobStatus:
        """Overall job state, distinct from the current attempt's state."""
        return self._status

    @property
    def outcome(self) -> JobOutcome | None:
        """Selected final outcome, or None while the job remains active."""
        return self._outcome

    def _view(self, name: str) -> Mapping:
        """Return a read-only copy of a registry while retaining its records."""
        with self._lock:
            return MappingProxyType(dict(getattr(self, name)))

    @property
    def tasks(self) -> Mapping[str, Task]:
        """Registered tasks, including completed, invalidated, and obsolete work."""
        return self._view("_tasks")

    @property
    def continuations(self) -> Mapping[str, Continuation]:
        """Registered continuation declarations, including superseded history."""
        return self._view("_continuations")

    @property
    def artifacts(self) -> Mapping[str, Artifact]:
        """Published artifacts; ``artifact_is_usable`` checks validity."""
        return self._view("_artifacts")

    @property
    def artifact_types(self) -> Mapping[ArtifactKind, list[str]]:
        """Maps artifact kinds to a list of the IDs of that kind."""
        return self._view("_artifact_types")

    @property
    def diagnostic_artifacts(self) -> Mapping[str, Artifact]:
        """Unpublished handler artifacts kept for inspection."""
        return self._view("_diagnostic_artifacts")

    @property
    def snapshots(self) -> Mapping[str, CalibrationSnapshot]:
        """Registered calibration evidence, including subsequently invalidated IDs."""
        return self._view("_snapshots")

    @property
    def results(self) -> Mapping[str, TaskResult]:
        """Recorded terminal task reports, including unusable output reports."""
        return self._view("_results")

    @property
    def continuation_runs(self) -> Mapping[str, ContinuationRun]:
        """Recorded handler runs, including failed and superseded work."""
        return self._view("_runs")

    @property
    def task_states(self) -> Mapping[str, TaskState]:
        """Snapshot of task execution progress keyed by task ID."""
        return self._view("_task_states")

    @property
    def continuation_states(self) -> Mapping[str, ContinuationState]:
        """Snapshot of readiness, invocation, and recovery state by continuation ID."""
        return self._view("_continuation_states")

    @property
    def attempts(self) -> Mapping[int, JobAttempt]:
        """Attempt history with originating plan versions and recorded outcomes."""
        return self._view("_attempts")

    @property
    def usage_entries(self) -> Mapping[str, UsageEntry]:
        """Counted execution contributions keyed by report kind and report ID."""
        with self._lock:
            return MappingProxyType(dict(self._ledger.entries))

    def get_artifacts_by_kind(self, kind: ArtifactKind) -> list[Artifact]:
        """Return a list of artifacts of the given kind."""
        with self._lock:
            artifact_ids = self._artifact_types.get(kind, [])
            return [self._artifacts[aid] for aid in artifact_ids]

    def drain_events(self) -> tuple[JobEvent, ...]:
        """Atomically return queued notifications in order and clear the queue."""
        with self._lock:
            events = tuple(self._events)
            self._events.clear()
            return events

    def is_stalled(self) -> bool:
        """Return whether the active job can no longer progress on its own.

        A stalled job has no usable queued or dispatched task, no waiting or
        claimed continuation, no pending recovery decision, and no submitted
        candidate in the current attempt. Nothing it holds can end it, so
        the runtime must. A candidate counts once its run is accepted, before
        its ``candidate_submitted`` event is handled.
        """
        with self._lock:
            if self.status is not JobStatus.ACTIVE or self._deadlines:
                return False
            if any(self._plan_attempt[self._artifacts[aid].plan_version] == self.attempt_id
                   for aid in self._candidates):
                return False
            if any(s in (ContinuationState.WAITING, ContinuationState.CLAIMED)
                   for s in self._continuation_states.values()):
                return False
            return not any(state in (TaskState.QUEUED, TaskState.DISPATCHED) and self._task_usable(tid)
                           for tid, state in self._task_states.items())

    def _active(self) -> None:
        """Reject new work unless both the job and latest attempt are active."""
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

    def _check_snapshot_ids(self, identifiers, *, planning: bool = False) -> None:
        """Require referenced snapshots to be registered and not invalidated.

        With ``planning=True`` (new work planned against these snapshots),
        expired snapshots are rejected as well. Records of work that already
        ran may still reference an expired snapshot.
        """
        for identifier in identifiers:
            if identifier not in self._snapshots:
                raise ValueError(f"unknown snapshot: {identifier}")
            if identifier in self._invalid_snapshots:
                raise ValueError(f"invalid snapshot: {identifier}")
            if planning and identifier in self._expired_snapshots:
                raise ValueError(f"expired snapshot: {identifier}")

    def _prepare_registration(self, tasks, continuations, reservations, artifacts=None, carry=(),
                              transferred=None, committer=None):
        """Check a batch of records before changing job state.

        Records must use a plan of the current attempt, not necessarily the
        newest one: plan versions are job-wide, so a refresh in one branch
        must not reject work another branch is still creating. Tasks must
        belong to this application, have usable inputs, and share their
        named continuation's plan. A task may name a continuation that has
        since been superseded when the supersession chain leads to its
        current route (a reservation carried into a replacement); that
        destination must still be waiting. Reserved task IDs must have a
        creator, and creation dependencies must not form a cycle.

        ``artifacts`` can include validated inline outputs from the same
        batch. ``carry`` names existing tasks that a replacement
        continuation will retain. ``transferred`` maps existing reserved IDs
        to updated reservations whose creator changes during supersession;
        they are validated, including for creation cycles, with the batch.
        ``committer`` is the continuation whose handler produced the batch;
        a task whose ID is a pending reservation can only be registered by
        that reservation's current creator, so ``register`` and
        ``supersede`` (no committer) cannot fulfil reservations. Return
        the checked records and task routes for ``_commit_registration``.
        """
        available = self._artifacts if artifacts is None else artifacts
        new_tasks = self._unique(tasks, Task, "task_id")
        new_conts = self._unique(continuations, Continuation, "continuation_id")

        # Tasks and continuations share one ID namespace: no new ID may repeat within the batch or the job.
        if (set(new_tasks) & set(new_conts) or
                (set(new_tasks) | set(new_conts)) & (self._tasks.keys() | self._continuations.keys())):
            raise ValueError("task/continuation ID already registered")
        
        all_tasks = self._tasks | new_tasks
        all_conts = self._continuations | new_conts
        new_res = self._unique(reservations, TaskReservation, "task_id")
        
        # Checking the exisitence of reservation task id
        if new_res.keys() & (self._reservations.keys() | all_tasks.keys()):
            raise ValueError("reservation ID already used")
        
        new_res = dict(transferred or {}) | new_res
        all_res = self._reservations | new_res
        for tid in new_tasks:
            # The newly requested task cannot be in the pre-existing reservations with different creators
            if tid in all_res and all_res[tid].creator_continuation_id != committer:
                raise ValueError(f"task {tid} is reserved for creation by "
                                 f"{all_res[tid].creator_continuation_id}")

        # Reservation task id can't conflict with continuation IDs
        if all_res.keys() & all_conts.keys():
            raise ValueError("reserved task ID conflicts with a continuation ID")
        for record in (*tasks, *continuations):
            if record.job_id != self.job_id:
                raise ValueError("new work must belong to this job")
            if self._plan_attempt.get(record.plan_version) != self.attempt_id:
                raise ValueError("new work must use a plan of the current attempt")
            
        # Build the new routes on a copy, committed only if the whole batch is valid.
        # The copy grows as we go, so two new continuations requiring the same
        # task are caught as well as a clash with an existing route.
        routes = dict(self._routes)
        for cid, cont in new_conts.items():
            for tid in cont.required_task_ids:
                if tid in carry:
                    routes[tid] = cid  # Carried members now report to the replacement.
                    continue
                if tid in routes:
                    raise ValueError("task already associated with another continuation")
                if tid not in all_tasks and tid not in all_res:
                    raise ValueError("required task needs a record or a creation reservation")
                if tid in all_tasks and all_tasks[tid].continuation_id != cid:
                    raise ValueError("task/continuation association mismatch")
                routes[tid] = cid

        for tid, task in new_tasks.items():
            if task.application_id != self.application.application_id:
                raise ValueError("task belongs to another application")
            target = routes.get(tid)
            if (target is None or task.continuation_id not in all_conts
                    or not self._leads_to(task.continuation_id, target)):
                raise ValueError("task must be a declared continuation member")
            if task.plan_version != all_conts[task.continuation_id].plan_version:
                raise ValueError("new task and continuation must share their originating plan")

            # A creator fulfilling a reservation may register into a consumer
            # that is blocked awaiting recovery: the task is queued but not
            # dispatched, so a replacement can carry it. Other new work needs
            # a waiting destination.
            allowed = (ContinuationState.WAITING, ContinuationState.BLOCKED) if tid in all_res else (
                ContinuationState.WAITING,)
            if self._continuation_states.get(target, ContinuationState.WAITING) not in allowed:
                raise ValueError("new task requires a waiting continuation")
            for aid in task.input_refs.values():
                if aid not in available or aid in self._invalid_artifacts:
                    raise ValueError("task input artifact is unavailable")
            self._check_snapshot_ids(task.calibration_snapshot_ids, planning=True)
            if self._planning_basis(task, available) & self._expired_snapshots:
                raise ValueError("expired snapshot inherited through a QPU task's inputs")
        for tid, reservation in new_res.items():
            creator = reservation.creator_continuation_id
            if creator not in all_conts or tid not in routes:
                raise ValueError("reservation needs a registered creator and a continuation")
            if self._continuation_states.get(creator) not in (
                    None, ContinuationState.WAITING, ContinuationState.CLAIMED):
                raise ValueError("reservation creator cannot produce new work")

        # Detect cycles in creation obligations, including a continuation waiting
        # on a task that only that same continuation could create.
        graph = {cid: tuple(c.required_task_ids) for cid, c in all_conts.items()}
        graph.update({tid: (r.creator_continuation_id,) for tid, r in all_res.items() if tid not in all_tasks})
        visiting, done = set(), set()
        def visit(node):
            """Detect a cycle by tracking the current creation-dependency path."""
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

    def _leads_to(self, continuation_id, target):
        """Return whether the supersession chain from a continuation reaches ``target``."""
        while continuation_id != target and continuation_id in self._successors:
            continuation_id = self._successors[continuation_id]
        return continuation_id == target

    @staticmethod
    def _unique(records, record_type, field_name):
        """Index records by ID, rejecting wrong types and duplicate identifiers."""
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
        """Store a validated batch and queue its tasks.

        Registering a task fulfills any reservation for its ID. IDs whose
        tasks have not been created remain reserved and are not queued.
        """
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
        """Register tasks and continuations together, then queue ready tasks.

        Each required task ID must have a registered task, a task in this
        batch, or a creation reservation. Task inputs must already be
        usable. Use ``supersede`` for replacement continuations and
        ``stage_continuation`` for work created inside a handler.
        """
        with self._lock:
            self._active()    # Job must have an active attempt
            if any(c.supersedes_continuation_id is not None for c in continuations):
                raise ValueError("use supersede() for replacement continuations")
            self._commit_registration(self._prepare_registration(tasks, continuations, reservations))

    def ready_tasks(self, task_type: TaskType | None = None) -> tuple[Task, ...]:
        """Return usable queued tasks, optionally filtered by ``task_type``.

        The tasks remain queued until ``dispatch`` checks their current
        state and budget. Reading this list does not reserve resources.
        """
        with self._lock:
            if self.status is not JobStatus.ACTIVE:
                return ()
            return tuple(self._tasks[tid] for kind, queue in self._queues.items()
                         if task_type is None or kind == task_type for tid in queue
                         if self._task_states[tid] is TaskState.QUEUED and self._task_usable(tid))

    def _entry(self, owner, usage):
        """Associate usage with its original attempt and applicable resources.

        Applicability decides which missing measurements count as missing
        evidence. QPU tasks report quantum time and shots, not local CPU or
        GPU time. CPU tasks report CPU time and host memory, plus GPU usage
        when they request GPUs. GPU tasks report CPU and GPU usage. Inline
        handlers report CPU time and host memory; they declare no GPU use.
        Explicitly reported values are always counted.
        """
        if not isinstance(usage, ResourceUsage):
            raise TypeError("usage must be ResourceUsage")
        if isinstance(owner, Task):
            resource = owner.task_type.resource
            quantum = resource is ResourceType.QPU
            cpu = not quantum
            gpu = resource is ResourceType.GPU or (cpu and bool(owner.resources.gpu_count))
        else:
            quantum, gpu, cpu = False, False, True
        return UsageEntry(self._plan_attempt[owner.plan_version], usage, quantum, gpu, cpu)

    def budget_assessments(self, *, attempt_id: int | None = None) -> Mapping[str, BudgetAssessment]:
        """Return resource usage and evidence for each configured budget.

        ``attempt_id=None`` includes all attempts and outstanding
        reservations, including obsolete work. A supplied attempt ID filters
        the returned assessments; admission checks still use the total job
        budget.
        """
        with self._lock:
            if attempt_id is not None and attempt_id not in self._attempts:
                raise ValueError("unknown attempt")
            return MappingProxyType(self._ledger.assess(self.constraints, attempt_id=attempt_id))

    def _admit(self, owner, reservation, allow_uncertain):
        """Check whether the job budget allows a proposed usage reservation.

        A projected overrun prevents admission. Estimates are allowed, but
        missing applicable evidence requires ``allow_uncertain=True``.
        Either refusal raises BudgetAdmissionError naming the budget.
        Return the usage entry without adding it to the ledger.
        """
        entry = self._entry(owner, reservation)
        for name, assessment in self._ledger.assess(self.constraints, additional=entry).items():
            if assessment.projected_exceeded:
                raise BudgetAdmissionError(f"budget does not admit this reservation: projected {name} "
                                           f"usage exceeds its limit of {assessment.limit}")
            if assessment.missing and not allow_uncertain:
                raise BudgetAdmissionError(f"budget does not admit this reservation: {name} lacks "
                                           "applicable usage evidence")
        return entry

    def dispatch(self, task_id: str, *, reservation: ResourceUsage = ResourceUsage(),
                 allow_uncertain: bool = False) -> Task:
        """Reserve usage and mark a task as dispatched before submission.

        Return the task and remove it from its ready queue after the checks
        pass. The Executor reports a terminal outcome even if submission
        fails, so the reservation can be replaced with reported usage.
        """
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

    def _task_usable(self, task_id, *, awaiting_recovery: bool = False):
        """Check current continuation membership and input validity.

        With ``awaiting_recovery=True`` a member of a blocked continuation
        also counts: its successful outputs are still published, so a
        replacement that carries it can use them. Queued members of a
        blocked continuation are never dispatched.
        """
        cid = self._routes.get(task_id)
        states = (ContinuationState.WAITING, ContinuationState.CLAIMED)
        if awaiting_recovery:
            states += (ContinuationState.BLOCKED,)
        return (task_id not in self._invalid_tasks and cid is not None and
                self._continuation_states.get(cid) in states
                and all(aid not in self._invalid_artifacts for aid in self._tasks[task_id].input_refs.values()))

    def accept_result(self, result: TaskResult) -> ReportDisposition:
        """Record task usage and check whether its outputs can be used.

        ``task_id``, ``job_id``, and ``plan_version`` identify the original
        execution. Current continuation membership and validity determine
        whether its outputs are still usable. Usage replaces the task's
        reservation before output validation, including for late reports
        after the job ends.

        Repeated result IDs retain the first payload. Comparable report
        fields must agree; SDK payloads are neither compared nor inspected.
        ``ACCEPTED`` allows the Post-processor to construct artifacts and
        call ``publish_task_artifacts``.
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
                self._events.append(JobEvent("result_rejected", result.result_id, reason))
                return ReportDisposition.REJECTED
            if result.status is not TaskResultStatus.SUCCEEDED:
                self._invalidate_task(result.task_id, result.error or result.status.value)
                self.invalidate_artifacts((), reason=result.error or result.status.value)
                return ReportDisposition.DISCARDED
            # Wrong evidence invalidates the task whatever its continuation's
            # state, so a later supersession cannot carry it.
            if sid in self._invalid_snapshots:
                self._invalidate_task(result.task_id, "execution snapshot invalidated")
                self.invalidate_artifacts((), reason="execution snapshot invalidated")
                return ReportDisposition.DISCARDED
            if self.status is not JobStatus.ACTIVE or not self._task_usable(result.task_id, awaiting_recovery=True):
                return ReportDisposition.DISCARDED
            return ReportDisposition.ACCEPTED

    def _validate_artifacts(self, artifacts, owner, available, *, result=None, inputs=()):
        """Check a producer's declared outputs and return them indexed by ID.

        Task artifacts preserve the raw result payloads and task provenance.
        Inline artifacts name their continuation producer and include all
        claimed input artifacts as dependencies. Both require the declared
        output names and kinds, correct ownership, usable dependencies, and
        valid snapshot references. No artifacts are published here.

        If this artifact does not belong to a task, then owner should be None.
        This will skip the task-specific checks.
        """
        records = self._unique(artifacts, Artifact, "artifact_id")
        staged_ids = {a.artifact_id for stage in self._stages.values() for a in stage.artifacts}
        if records.keys() & (self._artifacts.keys() | self._diagnostic_artifacts.keys() | staged_ids):
            raise ValueError("artifact ID already registered")
        if len({a.output_name for a in artifacts}) != len(artifacts):
            raise ValueError("duplicate output name")

        if owner is None:
            # just return and don't check owner
            return records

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
        """Publish all declared artifacts from a successful task result.

        The result must already be recorded. Validity is checked again
        because inputs may have been invalidated since result acceptance.
        All declared outputs are published together; partial sets and
        repeated publication are rejected.
        """
        with self._lock:
            self._active()
            task = self._tasks[task_id]
            result = self._results[self._task_results[task_id]]
            if (task_id in self._published or result.status is not TaskResultStatus.SUCCEEDED
                    or not self._task_usable(task_id, awaiting_recovery=True)):
                raise ValueError("task outputs cannot be published")
            records = self._validate_artifacts(artifacts, task, self._artifacts, result=result)
            self._artifacts.update(records)

            # We also need to update the artifact type mapping for the newly published artifacts

            for artifact in artifacts:
                self._artifact_types[artifact.kind].append(artifact.artifact_id)

            self._published[task_id] = tuple(records)

    def publish_artifact(self, artifact: Artifact) -> None:
        """
        Adds a single artifact to this job,
        and does not relate it to a task ID.

        Args:
            artifact (Artifact): Artifact to add
        """

        with self._lock:
            self._active()
            records = self._validate_artifacts([artifact], None, self._artifacts)
            self._artifacts.update(records)

            # We also need to update the artifact type mapping for the newly published artifact
            self._artifact_types[artifact.kind].append(artifact.artifact_id)

    def _input_snapshot_ids(self, artifact_id, visited, artifacts=None):
        """Collect snapshots from an artifact and its dependencies.

        ``visited`` avoids repeating shared dependencies. Following these
        references preserves calibration evidence carried through classical
        preprocessing. ``artifacts`` can supply a registration batch's
        available artifacts, including validated inline outputs.
        """
        if artifact_id in visited:
            return set()
        visited.add(artifact_id)
        artifact = (self._artifacts if artifacts is None else artifacts)[artifact_id]
        snapshots = set(artifact.calibration_snapshot_ids)
        for parent in artifact.dependency_ids:
            snapshots.update(self._input_snapshot_ids(parent, visited, artifacts))
        return snapshots

    def _planning_basis(self, task, artifacts=None):
        """Return the snapshots a task's execution assumes are current.

        This is the task's planned snapshots. A QPU task also assumes the
        calibration its inputs were built on, such as the noise model a PEC
        sampling circuit uses, so snapshots of its own backend inherited
        through input artifacts are included. Classical tasks only consume
        recorded data, so completed results from an expired snapshot can
        still be post-processed.
        """
        basis = set(task.calibration_snapshot_ids)
        if task.task_type.resource is ResourceType.QPU:
            for aid in task.input_refs.values():
                basis.update(sid for sid in self._input_snapshot_ids(aid, set(), artifacts)
                             if self._snapshots[sid].backend_id == task.backend_id)
        return basis

    def _common_snapshot_ok(self, continuation) -> bool:
        """Check that members executed under one calibration state per backend.

        A backend can legitimately carry several kinds of evidence at once
        (provider properties and a measured readout calibration), so planned
        and input snapshots are not compared with each other. Instead, known
        execution snapshots must be equal across members for each backend,
        and each must appear among that member's planned and input
        snapshots for the backend when it has any. Planned against S1 but
        executed on S2 is therefore a known disagreement.

        An unknown execution snapshot produces a warning and event once for
        that member and continuation and is assumed compatible, without
        assigning an ID. Invalidated evidence fails the check. The Drift
        Gate decides freshness. Only QPU members are compared: a classical
        task has no execution calibration.
        """
        executed = defaultdict(set)
        for tid in continuation.required_task_ids:
            task = self._tasks[tid]
            # Classical members do not execute under a device calibration;
            # their inputs' evidence is still checked by validity.
            if task.task_type.resource is not ResourceType.QPU:
                continue
            result = self._results[self._task_results[tid]]
            basis = set(task.calibration_snapshot_ids)
            for aid in task.input_refs.values():
                basis.update(self._input_snapshot_ids(aid, set()))
            if basis & self._invalid_snapshots:
                return False
            sid = result.execution_calibration_snapshot_id
            if sid is None:
                if (continuation.continuation_id, tid) not in self._warnings:
                    self._warnings.add((continuation.continuation_id, tid))
                    logging.getLogger(__name__).warning(
                        "Unknown execution snapshot for task %s in continuation %s; assuming compatibility",
                        tid, continuation.continuation_id,
                    )
                    self._events.append(JobEvent("snapshot_assumed", tid, continuation.continuation_id))
                continue
            if sid in self._invalid_snapshots:
                return False
            backend = self._snapshots[sid].backend_id
            planned = {b for b in basis if self._snapshots[b].backend_id == backend}
            if planned and sid not in planned:
                return False
            executed[backend].add(sid)
        return all(len(identifiers) == 1 for identifiers in executed.values())

    def claim_continuation(self, continuation_id: str, *, reservation: ResourceUsage = ResourceUsage(),
                           allow_uncertain: bool = False) -> ContinuationClaim | None:
        """Claim a ready continuation once and return its collected inputs.

        Return None if it is no longer waiting, lacks published inputs, or
        is blocked by invalid or incompatible evidence. Budget checks can
        raise when the proposed usage cannot be admitted. A successful claim
        reserves usage; the Post-processor invokes the handler outside the
        job lock.
        """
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
        """Require the claim instance issued by this JobContext.

        Current invocation state is checked separately. A superseded
        invocation still reports usage through ``finish_continuation``.
        """
        if not isinstance(claim, ContinuationClaim) or self._claims.get(claim.continuation.continuation_id) is not claim:
            raise ValueError("unknown continuation claim")

    def stage_continuation(self, claim: ContinuationClaim | str, *, artifacts: Sequence[Artifact] = (),
                           tasks: Sequence[Task] = (), continuations: Sequence[Continuation] = (),
                           reservations: Sequence[TaskReservation] = (),
                           candidate_artifact_id: str | None = None) -> None:
        """Hold a handler's outputs and new work until completion is accepted.

        ``claim`` accepts the issued claim or the handler's continuation ID,
        so handlers can keep the ``handler(inputs)`` signature. Calls append
        to the pending stage. Record types, artifact IDs, and producer
        ownership are checked here; complete output sets and task
        associations are checked at completion.

        A terminal handler names one of its staged artifacts as
        ``candidate_artifact_id``. Submitting a candidate does not complete
        the job: when the run is accepted, a ``candidate_submitted`` event
        names the published artifact so the runtime can obtain the Fidelity
        Checker's verdict and call ``finalize``. A stage holds at most one
        candidate, and a discarded run's candidate is never announced.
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
            candidate = old.candidate
            if candidate_artifact_id is not None:
                if candidate is not None:
                    raise ValueError("a continuation submits at most one candidate")
                if candidate_artifact_id not in combined:
                    raise ValueError("candidate must be an artifact staged by this continuation")
                candidate = candidate_artifact_id
            self._stages[claim.claim_id] = _Stage(old.artifacts + tuple(artifacts), old.tasks + tuple(tasks),
                                                old.continuations + tuple(continuations),
                                                old.reservations + tuple(reservations), candidate)

    def staged_artifact_ids(self, claim: ContinuationClaim) -> tuple[str, ...]:
        """Return the artifact IDs a claimed handler has staged so far.

        The Post-processor lists them in the ContinuationRun it reports,
        whether or not the handler succeeded. The stage is available until
        ``finish_continuation`` consumes it.
        """
        with self._lock:
            self._check_claim(claim)
            stage = self._stages.get(claim.claim_id)
            if stage is None:
                raise ValueError("claim has already finished")
            return tuple(a.artifact_id for a in stage.artifacts)

    def finish_continuation(self, claim: ContinuationClaim, run: ContinuationRun) -> ReportDisposition:
        """Record a handler's usage and publish or discard its staged work.

        The Post-processor reports a run even if the handler raises or the
        job ends during invocation. Repeated reports do not add usage again.
        A successful active invocation publishes its artifacts and registers
        new work only after the entire batch passes validation. Otherwise,
        artifacts remain available for diagnostics and usage remains
        counted.
        """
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
                # A reservation dropped by a supersession no longer has a
                # consumer; its task is discarded instead of failing the batch.
                staged_tasks = tuple(t for t in stage.tasks if t.task_id not in self._dropped_reservations)
                prepared = self._prepare_registration(staged_tasks, stage.continuations, stage.reservations,
                                                       self._artifacts | records, committer=cid)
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
            if stage.candidate is not None:
                self._candidates.append(stage.candidate)
                self._events.append(JobEvent("candidate_submitted", stage.candidate, cid))
            return ReportDisposition.ACCEPTED

    def _block(self, cid, reason):
        """Block a continuation and set a recovery deadline.

        Published inline outputs become invalid, and consumers of
        unfulfilled task reservations are blocked. Repeated blocking does
        not extend the deadline. Failed and superseded continuations retain
        their existing state. A succeeded continuation also keeps its state,
        since execution progress and validity are separate; it is recorded
        as invalid and still needs a recovery decision.
        """
        state = self._continuation_states[cid]
        if (state in (ContinuationState.BLOCKED, ContinuationState.FAILED, ContinuationState.SUPERSEDED)
                or cid in self._invalid_continuations):
            return
        if state is ContinuationState.SUCCEEDED:
            self._invalid_continuations.add(cid)
        else:
            self._continuation_states[cid] = ContinuationState.BLOCKED
        self._invalid_artifacts.update(self._published.get(cid, ()))
        if self.status is JobStatus.ACTIVE:
            deadline = self._clock() + self._recovery_timeout
            self._deadlines[cid] = deadline
            self._events.append(JobEvent("continuation_blocked", cid, reason, deadline))
        self._creation_finished(cid)

    def _creation_finished(self, creator_id):
        """Block continuations waiting on tasks their creator did not create.

        This applies when the creator finishes or becomes unusable.
        Reservations already fulfilled by task registration have been
        removed.
        """
        for tid, reservation in tuple(self._reservations.items()):
            if reservation.creator_continuation_id == creator_id and tid not in self._tasks:
                cid = self._routes[tid]
                self._block(cid, f"reserved task {tid} was not created by {creator_id}")

    def _invalidate_task(self, tid, reason):
        """Invalidate a task while retaining its history and usage.

        If its continuation requires a common snapshot, invalidate the other
        members as well. Dispatched tasks produce cancellation requests, and
        the continuation becomes blocked. ``invalidate_artifacts`` follows
        affected outputs to their downstream consumers.
        """
        if tid in self._invalid_tasks:
            return
        cid = self._routes.get(tid)
        members = (tid,)
        if cid and self._continuations[cid].requires_common_snapshot:
            members = self._continuations[cid].required_task_ids
        # Fan-in groups can contain thousands of independent executions;
        # invalidate peers iteratively rather than recursively visiting each.
        for member in members:
            if member in self._tasks and member not in self._invalid_tasks:
                self._invalid_tasks.add(member)
                self._invalid_artifacts.update(self._published.get(member, ()))
                if self._task_states[member] is TaskState.DISPATCHED:
                    self._events.append(JobEvent("cancel_task", member, reason))
        if cid:
            self._block(cid, reason)

    def invalidate_artifacts(self, artifact_ids: Sequence[str], *, reason: str) -> None:
        """Invalidate artifacts and the work that depends on them.

        Continue until no further tasks or artifacts become invalid. An
        empty ID sequence propagates invalidity established by another
        operation. Records and execution outcomes remain available for
        inspection.
        """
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

    def expire_snapshot(self, snapshot_id: str, *, reason: str) -> None:
        """Mark calibration evidence as no longer current for new work.

        Expiry is the routine case: the backend has been recalibrated, but
        the recorded state was correct while it was current. Queued tasks
        planned against the snapshot are invalidated, and through
        ``_invalidate_task`` so are the other members of their common-snapshot
        groups, including completed ones, since a fresh member cannot be
        combined with old ones. New work planned against the snapshot is
        rejected. A QPU task's planning basis also includes snapshots of its
        backend inherited through its input artifacts (``_planning_basis``).
        Work that already ran, its results, and its artifacts stay valid, so
        a common-snapshot group that completed on this snapshot can still be
        combined, and classical tasks can still post-process its results. A dispatched task is judged by its execution
        snapshot when its result arrives. Use ``invalidate_snapshot`` when the
        evidence itself is wrong.
        """
        with self._lock:
            validate_nonempty_string(reason, "reason")
            if snapshot_id not in self._snapshots:
                raise ValueError("unknown snapshot")
            self._expired_snapshots.add(snapshot_id)
            for tid, task in tuple(self._tasks.items()):
                if (self._task_states[tid] is TaskState.QUEUED
                        and snapshot_id in self._planning_basis(task)):
                    self._invalidate_task(tid, reason)
            self.invalidate_artifacts((), reason=reason)

    def invalidate_snapshot(self, snapshot_id: str, *, reason: str) -> None:
        """Invalidate calibration evidence that was wrong, and all dependent work.

        Unlike expiry, this applies when the evidence itself cannot be
        trusted, so work that already ran on it is invalid too. Check planned
        and recorded execution snapshots, including results awaiting
        artifact publication, then follow artifact dependencies. The caller
        supplies the reason; freshness is not inferred from timestamps here.
        """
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
        """Return whether an artifact is published and has not been invalidated."""
        with self._lock:
            return artifact_id in self._artifacts and artifact_id not in self._invalid_artifacts

    def advance_plan(self) -> int:
        """Return a new plan version within the current attempt.

        Existing records keep their original versions. Advancing the plan
        does not invalidate work; supersession and invalidation determine
        which tasks can still contribute.
        """
        with self._lock:
            self._active()
            self._plan_version += 1
            self._plan_attempt[self.plan_version] = self.attempt_id
            attempt = self._attempts[self.attempt_id]
            self._attempts[self.attempt_id] = replace(attempt, plan_versions=attempt.plan_versions + (self.plan_version,))
            return self.plan_version

    def supersede(self, continuation: Continuation, *, tasks: Sequence[Task] = (),
                  reservations: Sequence[TaskReservation] = ()) -> None:
        """Replace a continuation and retain its eligible tasks.

        The replacement uses the current plan, which must be newer than the
        predecessor's, in the same attempt. Shared required task IDs identify
        retained members: registered tasks keep their records, results, and
        provenance, and pending reservations keep their creator, whose task
        is then routed to the replacement. If either continuation requires a
        common snapshot, every replacement task ID must be new.

        Removed members and the predecessor's inline outputs become invalid.
        Retained tasks report to the successor, while obsolete work can
        still report its execution cost. Tasks the predecessor promised to
        create, and has not yet created, become the successor's obligation:
        if the successor finishes without creating them, their consumers are
        blocked rather than left waiting.
        """
        with self._lock:
            self._active()
            old_id = continuation.supersedes_continuation_id
            if old_id not in self._continuations or old_id in self._successors:
                raise ValueError("supersession needs an unreplaced predecessor")
            old = self._continuations[old_id]
            if (self._plan_attempt[old.plan_version] != self.attempt_id
                    or continuation.plan_version != self.plan_version
                    or continuation.plan_version <= old.plan_version):
                raise ValueError("supersession must use a newer current plan within this attempt")
            if any(r.creator_continuation_id == old_id for r in reservations):
                raise ValueError("a superseded continuation cannot create new work; "
                                 "name the replacement as the reservation's creator")
            carried = set(old.required_task_ids) & set(continuation.required_task_ids)
            if carried and (old.requires_common_snapshot or continuation.requires_common_snapshot):
                raise ValueError("common-snapshot groups cannot carry members")
            for tid in carried:
                if tid in self._tasks:
                    if tid in self._invalid_tasks:
                        raise ValueError("cannot carry invalid tasks")
                elif tid not in self._reservations:
                    raise ValueError("carried ID must be a task or a pending reservation")
                else:
                    creator = self._reservations[tid].creator_continuation_id
                    # A predecessor-owned obligation transfers to the replacement.
                    if creator != old_id and self._continuation_states.get(creator) not in (
                            ContinuationState.WAITING, ContinuationState.CLAIMED):
                        raise ValueError(f"carried reservation {tid}: its creator can no longer create it")
            transferred = {tid: replace(r, creator_continuation_id=continuation.continuation_id)
                           for tid, r in self._reservations.items()
                           if r.creator_continuation_id == old_id and tid not in self._tasks}
            prepared = self._prepare_registration(tasks, (continuation,), reservations, carry=carried,
                                                  transferred=transferred)
            self._successors[old_id] = continuation.continuation_id
            self._continuation_states[old_id] = ContinuationState.SUPERSEDED
            self._deadlines.pop(old_id, None)
            for tid in set(old.required_task_ids) - carried:
                if tid in self._tasks:
                    self._invalidate_task(tid, "superseded work")
                elif tid in self._reservations:
                    # Not carried and not yet created: nobody consumes it now.
                    del self._reservations[tid]
                    self._dropped_reservations.add(tid)
            self._invalid_artifacts.update(self._published.get(old_id, ()))
            self._commit_registration(prepared)
            self.invalidate_artifacts((), reason="superseded dependencies")

    def active_continuation(self, continuation_id: str) -> str:
        """Return the latest continuation ID in a supersession chain.

        The returned continuation can be blocked or terminal. Following the
        chain identifies its current destination, not whether its handler is
        ready.
        """
        with self._lock:
            if continuation_id not in self._continuations:
                raise ValueError("unknown continuation")
            while continuation_id in self._successors:
                continuation_id = self._successors[continuation_id]
            return continuation_id

    def check_recovery_timeouts(self) -> bool:
        """Fail the job if a recovery deadline has expired.

        The runtime calls this periodically. Return True if this call ends
        the job, otherwise False.
        """
        with self._lock:
            if self.status is JobStatus.ACTIVE:
                expired = [cid for cid, deadline in self._deadlines.items() if self._clock() >= deadline]
                if expired or (self._attempt_deadline is not None and self._clock() >= self._attempt_deadline):
                    subject = expired[0] if expired else "attempt recovery"
                    self.terminate(JobStatus.FAILED, reason=f"recovery deadline expired: {subject}")
                    return True
            return False

    def end_attempt(self, *, reason: str) -> None:
        """End the attempt as failed and allow time for a retry.

        Existing work becomes invalid. The caller must start another attempt
        or terminate the job before the recovery deadline. Recorded usage
        and outstanding execution reservations remain in the job ledger.
        """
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
        """Start a new attempt after the previous attempt has ended.

        Advance the attempt ID and plan version and clear the recovery
        deadline. Earlier records, invalidation decisions, and resource
        costs are retained. A terminal job cannot be restarted.
        """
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
        """Record the job's concurrent host and device memory peak in bytes.

        ``measurement`` comes from external telemetry covering all usage
        accepted so far. Later reports make that coverage incomplete.
        Individual task peaks cannot establish this value, and a lower later
        sample cannot erase an observed peak. Evidence labels remain
        unchanged.
        """
        ResourceUsage(peak_memory_bytes=measurement)
        with self._lock:
            self._ledger.memory_peak = measurement
            if measurement.status is MeasurementStatus.OBSERVED:
                self._ledger.memory_observed_lower_bound = max(self._ledger.memory_observed_lower_bound, measurement.value)
            self._ledger.memory_revision = self._ledger.memory_entry_count()

    def finalize(self, candidate_artifact_id: str, *, fidelity_passed: bool | None,
                 reason: str, allow_uncertain_budget: bool = False,
                 assessment: JSONObject | None = None) -> JobOutcome:
        """Record the Fidelity Checker's verdict and select the job outcome.

        The candidate must be a usable artifact from the current attempt. A
        failed fidelity verdict ends the job as failed and retains the
        candidate. ``fidelity_passed=None`` records that no fidelity
        threshold was requested, so nothing was assessed; it is accepted
        only when the application has no ``fidelity_target`` and otherwise
        follows the passing path. Passing fidelity also requires no pending usable work or
        recovery and compliance with resource budgets. Reservations of
        invalidated or cancelled work do not hold completion back, because
        their reports may never arrive; they stay reserved in the budget
        until a late report settles them. Observed excess produces failure
        with the exceeded budgets named in the reason; uncertain evidence
        requires ``allow_uncertain_budget=True``. ``assessment`` is the
        checker's JSON evidence, kept on the outcome. Return the final outcome.
        """
        if assessment is not None:
            validate_json_object(assessment, "assessment")
        with self._lock:
            self._active()
            if fidelity_passed is None:
                if self.constraints.fidelity_target is not None:
                    raise ValueError("a fidelity target requires a fidelity verdict")
            elif not isinstance(fidelity_passed, bool):
                raise TypeError("fidelity_passed must be a bool or None")
            if not self.artifact_is_usable(candidate_artifact_id):
                raise ValueError("candidate artifact is unavailable")
            artifact = self._artifacts[candidate_artifact_id]
            if self._plan_attempt[artifact.plan_version] != self.attempt_id:
                raise ValueError("candidate belongs to another attempt")
            status = JobStatus.FAILED if fidelity_passed is False else JobStatus.COMPLETED
            if status is JobStatus.COMPLETED:
                outstanding = [key for key in self._ledger.reservations
                               if key in self._tasks and self._task_usable(key)]
                if outstanding or self.ready_tasks() or self._deadlines:
                    raise ValueError("job still has outstanding work or recovery")
                if any(s in (ContinuationState.WAITING, ContinuationState.CLAIMED) for s in self._continuation_states.values()):
                    raise ValueError("job still has pending continuations")
                checks = self._ledger.assess(self.constraints)
                exceeded = sorted(name for name, c in checks.items() if c.state is BudgetState.EXCEEDED)
                if exceeded:
                    status = JobStatus.FAILED
                    reason = f"{reason}; budget exceeded: {', '.join(exceeded)}"
                elif not allow_uncertain_budget and any(c.state is BudgetState.UNCERTAIN for c in checks.values()):
                    raise ValueError("budget compliance is uncertain")
            return self._terminate(status, reason, candidate_artifact_id, fidelity_passed,
                                   None if assessment is None else deepcopy(assessment))

    def terminate(self, status: JobStatus, *, reason: str) -> JobOutcome:
        """Record explicit failure, cancellation, or planning infeasibility.

        Completion requires ``finalize`` with a candidate and fidelity
        verdict. This operation requests cancellation of outstanding
        execution but does not wait for backends; later reports can still
        update accounting.
        """
        with self._lock:
            if not isinstance(status, JobStatus) or status not in (JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.INFEASIBLE):
                raise ValueError("use finalize() for completion")
            return self._terminate(status, reason)

    def _terminate(self, status, reason, candidate=None, verdict=None, assessment=None):
        """Set the final outcome once, close the attempt, and stop pending work.

        Preserve successful artifacts and history. Queued tasks become
        cancelled; dispatched tasks become unusable and emit cancellation
        requests. Remote execution and its eventual cost reporting remain
        external to this state transition.
        """
        validate_nonempty_string(reason, "reason")
        if self.status is not JobStatus.ACTIVE:
            raise ValueError("job is already terminal")
        self._status = status
        self._outcome = JobOutcome(status, reason, self.attempt_id, candidate, verdict,
                                   fidelity_assessment=assessment)
        self._attempts[self.attempt_id] = replace(self._attempts[self.attempt_id], status=status, reason=reason)
        # Stop only the pending tasks themselves. Group invalidation would
        # also invalidate completed common-snapshot peers, contradicting the
        # rule that successful artifacts and history are preserved.
        for tid, state in tuple(self._task_states.items()):
            if state in (TaskState.QUEUED, TaskState.DISPATCHED):
                self._invalid_tasks.add(tid)
                if state is TaskState.DISPATCHED:
                    self._events.append(JobEvent("cancel_task", tid, reason))
                else:
                    self._task_states[tid] = TaskState.CANCELLED
        self._deadlines.clear()
        self._events.append(JobEvent("job_finished", self.job_id, reason))
        return self._outcome


def _measurement(value: Measurement) -> JSONObject:
    return {"value": value.value, "status": str(value.status)}


def _timing(timing: TaskTiming) -> JSONObject:
    return {name: _measurement(getattr(timing, name))
            for name in ("llqm_queue_wait_s", "backend_queue_wait_s", "execution_time_s")}


def _usage(usage: ResourceUsage) -> JSONObject:
    return {name: _measurement(getattr(usage, name))
            for name in ("quantum_time_s", "shots", "cpu_time_s", "gpu_time_s",
                         "peak_memory_bytes", "peak_gpu_memory_bytes")}


def describe_job(job: JobContext) -> JSONObject:
    """Return a JSON summary of a job's outcome, final artifact, provenance, and usage."""
    outcome, application = job.outcome, job.application
    tasks, artifacts, results, runs = job.tasks, job.artifacts, job.results, job.continuation_runs
    result_by_task = {r.task_id: r for r in results.values()}
    run_by_continuation = {r.continuation_id: r for r in runs.values()}

    # Walk the final artifact's dependencies breadth first, back to the program's preparation.
    candidate = None if outcome is None else outcome.candidate_artifact_id
    provenance, pending = [], [] if candidate is None else [candidate]
    while pending:
        artifact = artifacts[pending.pop(0)]
        entry = {"artifact_id": artifact.artifact_id, "kind": artifact.kind,
                 "output_name": artifact.output_name, "backend_id": artifact.backend_id,
                 "plan_version": artifact.plan_version, "dependency_ids": list(artifact.dependency_ids),
                 "calibration_snapshot_ids": list(artifact.calibration_snapshot_ids)}
        if artifact.producer_task_id is not None:
            task = tasks[artifact.producer_task_id]
            entry["producer"] = {"task_id": task.task_id, "stage": task.stage,
                                 "result_id": artifact.metadata.get("result_id")}
        elif artifact.producer_continuation_id is not None:
            continuation = job.continuations[artifact.producer_continuation_id]
            run = run_by_continuation.get(continuation.continuation_id)
            entry["producer"] = {"continuation_id": continuation.continuation_id,
                                 "stage": continuation.stage,
                                 "run_id": None if run is None else run.run_id}
        provenance.append(entry)
        pending.extend(artifact.dependency_ids)

    final = None
    if candidate is not None:
        artifact = artifacts[candidate]
        data = artifact.data
        final = {"artifact_id": artifact.artifact_id, "kind": artifact.kind,
                 "metadata": artifact.metadata, "configuration": artifact.configuration,
                 "data": dict(sorted(data.items())) if isinstance(data, dict) else repr(data)}

    target = application.constraints.fidelity_target
    return {
        "job_id": job.job_id,
        "application": {"name": application.name, "source_format": application.source_format,
                        "num_qubits": getattr(application.program, "num_qubits", None),
                        "metadata": application.metadata},
        "status": str(job.status),
        "reason": None if outcome is None else outcome.reason,
        "fidelity": {"target": target, "assessed": outcome is not None and outcome.fidelity_passed is not None,
                     "passed": None if outcome is None else outcome.fidelity_passed,
                     "assessment": None if outcome is None else outcome.fidelity_assessment},
        "final_artifact": final,
        "provenance": provenance,
        "viable_backends": [a.data for a in job.get_artifacts_by_kind(ArtifactKind.BACKEND_SELECTION)],
        "tasks": [{
            "task_id": task.task_id, "stage": task.stage, "technique": task.technique,
            "type": f"{task.task_type.resource}/{task.task_type.interface}",
            "bound_backend_id": task.backend_id, "continuation_id": task.continuation_id,
            "state": str(job.task_states[task.task_id]), "configuration": task.configuration,
            "layout": task.layout,
            "result": None if (r := result_by_task.get(task.task_id)) is None else {
                "result_id": r.result_id, "status": str(r.status), "backend_id": r.backend_id,
                "error": r.error, "execution_calibration_snapshot_id": r.execution_calibration_snapshot_id,
                "timing": _timing(r.timing), "usage": _usage(r.usage), "metadata": r.metadata},
        } for task in sorted(tasks.values(), key=lambda t: t.created_at)],
        "continuation_runs": [{
            "continuation_id": run.continuation_id, "stage": job.continuations[run.continuation_id].stage,
            "status": str(run.status), "error": run.error,
            "published_artifact_ids": list(run.published_artifact_ids),
            "timing": _timing(run.timing), "usage": _usage(run.usage), "metadata": run.metadata,
        } for run in sorted(runs.values(), key=lambda r: r.created_at)],
        "budgets": {name: {"state": str(a.state), "limit": a.limit, "observed": a.observed,
                           "estimated": a.estimated, "reserved": a.reserved, "missing": a.missing}
                    for name, a in job.budget_assessments().items()},
    }
