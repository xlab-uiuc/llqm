"""Initial decisions, admission, technique startup, and recovery decisions.

With classification disabled, the technique and quantum backend are
selected explicitly from the application's hints (the first entry of
each). Admission then rejects requests no available plan can satisfy:
unknown selections, programs the technique cannot run, fidelity targets
without an estimator, and budgets that cannot be enforced or are too small.
A rejected job ends as INFEASIBLE with every reason.

Decisions: a layout hint registers a CPU layout-selection task (scored with
the backend's calibration) whose continuation starts the technique on the
chosen layout; a configuration model, when supplied, selects the technique
options if its basis matches the job. Otherwise the admitted technique
registers its first work directly.

When a continuation is blocked, the owning technique may register
replacement work. Stale calibration (expired by the Drift Gate, or a known
disagreement found after execution) triggers a bounded refresh of the
attempt. Automatic retries for other causes are deferred, so the default is
to end the job as FAILED with the blocking reason.
"""

from collections.abc import Mapping
from functools import partial
import logging
from uuid import uuid4

from llqm.backends.adapter import BackendAdapter
from llqm.backends.base import PYTHON_CPU, BackendCapability, BackendDescription
from llqm.backends.registry import BackendRegistry
from llqm.common.types import JSONValue
from llqm.core.application import Application
from llqm.core.continuation import Continuation, ContinuationInputs
from llqm.core.job import JobContext, JobEvent, JobStatus
from llqm.core.task import Task
from llqm.fidelity.checker import FidelityChecker
from llqm.orchestration.drift import DRIFT_REASON
from llqm.orchestration.task_queue import TaskQueues
from llqm.profiler.models import ConfigurationModel, calibration_key, circuit_fingerprint, select_configuration
from llqm.techniques.base import Technique, TechniqueContext
from llqm.techniques.layout import select_layout
from llqm.techniques.registry import TechniqueRegistry

__all__ = ["Preprocessor"]

logger = logging.getLogger(__name__)

STAGE_LAYOUT = "layout_selection"
LAYOUT_STRATEGIES = ("esp_best", "esp_worst", "transpiler")
NO_LAYOUT = "no acceptable layout"
MODEL_MISMATCH = "configuration model basis does not match"
# Decision failures that mean no admissible plan exists.
INFEASIBLE_MARKERS = (NO_LAYOUT, MODEL_MISMATCH, "configuration model has no assessed",
                      "selected configuration is not admissible")
# Blocks caused by stale or disagreeing calibration, which a refresh can resolve.
REFRESH_MARKERS = (DRIFT_REASON, "known calibration disagreement")


class Preprocessor:
    """Select, admit, and start each job's technique, and decide recovery."""

    def __init__(self, backends: BackendRegistry, techniques: TechniqueRegistry, task_queues: TaskQueues,
                 fidelity_checker: FidelityChecker, *, max_refreshes: int = 1) -> None:
        """Create a preprocessor; ``max_refreshes`` bounds calibration refreshes per job."""
        self._max_refreshes = max_refreshes
        self._requests: dict[str, tuple] = {}
        self._refreshes: dict[str, int] = {}
        self.decisions: dict[str, list] = {}
        self._backends = backends
        self._techniques = techniques
        self._queues = task_queues
        self._fidelity = fidelity_checker
        self._started: dict[str, Technique] = {}

    def start(self, job: JobContext, *, technique_options: Mapping[str, JSONValue] | None = None,
              layout_options: Mapping[str, JSONValue] | None = None,
              configuration_model: ConfigurationModel | None = None) -> bool:
        """Admit a job and start its decisions and technique; return whether work was registered.

        A layout hint (``hints.layouts[0]``: ``esp_best``, ``esp_worst``, or
        ``transpiler``) adds a CPU layout-selection task whose continuation
        starts the technique on the chosen layout; ``layout_options`` are
        passed to ``techniques.layout.select_layout``. A
        ``configuration_model`` selects technique options when its basis
        matches the job.
        """
        self._requests[job.job_id] = (dict(technique_options or {}), dict(layout_options or {}), configuration_model)
        try:
            technique, adapter = self._select(job.application, technique_options)
            problems = self.admission_problems(job.application, technique, adapter.description)
            if job.application.hints.layouts:
                problems += self._layout_problems(job.application, adapter)
        except (TypeError, ValueError) as exc:
            problems = (f"invalid request: {exc}",)
        if problems:
            job.terminate(JobStatus.INFEASIBLE, reason="; ".join(problems))
            return False
        try:
            self._launch(job, technique, adapter)
        except Exception as exc:
            if job.status is JobStatus.ACTIVE:
                if any(marker in str(exc) for marker in INFEASIBLE_MARKERS):
                    job.terminate(JobStatus.INFEASIBLE, reason=str(exc))
                else:
                    logger.exception("Technique %s failed to start", technique.name)
                    job.terminate(JobStatus.FAILED,
                                  reason=f"technique {technique.name} failed to start: {type(exc).__name__}: {exc}")
            return False
        # Queued only once its first work exists, so no listener sees an empty job.
        self._queues.add_job(job)
        self._queues.notify(job)
        return True

    @staticmethod
    def _layout_problems(application: Application, adapter: BackendAdapter) -> tuple[str, ...]:
        strategy = application.hints.layouts[0]
        if strategy not in LAYOUT_STRATEGIES:
            return (f"unknown layout strategy {strategy!r}; expected one of {LAYOUT_STRATEGIES}",)
        if adapter.compilation_target() is None or adapter.calibration_snapshot() is None:
            return (f"layout selection needs calibration data; backend {adapter.backend_id} reports none",)
        return ()

    def _launch(self, job: JobContext, technique: Technique, adapter: BackendAdapter) -> None:
        """Register the layout decision, or configure and start the technique directly."""
        self._started[job.job_id] = technique
        if not job.application.hints.layouts:
            technique = self._configured(job, technique, adapter, None)
            technique.start(job, self.technique_context(job, adapter))
            return
        _, layout_options, _ = self._requests[job.job_id]
        app = job.application
        context = self.technique_context(job, adapter)
        program = app.program
        if program.parameters:
            program = program.assign_parameters({p: app.parameters[p.name] for p in program.parameters})
        cid = str(uuid4())
        task = Task(job_id=job.job_id, application_id=app.application_id, plan_version=job.plan_version,
                    task_type=PYTHON_CPU, stage=STAGE_LAYOUT, continuation_id=cid,
                    operation=partial(select_layout, program, target=context.compilation_target,
                                      strategy=app.hints.layouts[0], **layout_options),
                    expected_outputs={"decision": "layout_decision"}, configuration=dict(layout_options),
                    calibration_snapshot_ids=context.snapshot_ids)
        job.register(tasks=(task,), continuations=(Continuation(
            continuation_id=cid, job_id=job.job_id, plan_version=job.plan_version, stage=STAGE_LAYOUT,
            handler=partial(self._on_layout, job, cid, technique, adapter), required_task_ids=(task.task_id,),
            requires_common_snapshot=False),))

    def _on_layout(self, job: JobContext, cid: str, technique: Technique, adapter: BackendAdapter,
                   inputs: ContinuationInputs) -> None:
        """Start the technique on the selected layout (a decision continuation)."""
        (artifact,), = inputs.values()
        decision = artifact.data
        if decision["selected"] is None:
            raise ValueError(f"{NO_LAYOUT}: none of {len(decision['candidates'])} candidates was acceptable")
        layout = tuple(decision["selected"]["layout"])
        technique = self._configured(job, technique, adapter, layout)
        technique.start(_StagingJob(job, cid), self.technique_context(job, adapter, initial_layout=layout))

    def _configured(self, job: JobContext, technique: Technique, adapter: BackendAdapter,
                    layout: tuple[int, ...] | None) -> Technique:
        """Apply a configuration model's selection, if one was supplied and matches this job."""
        options, _, model = self._requests[job.job_id]
        if model is None:
            return technique
        app = job.application
        basis = {"circuit_sha256": circuit_fingerprint(app.program), "backend_id": adapter.backend_id,
                 "technique": technique.name, "implementation": technique.implementation,
                 "layout": None if layout is None else list(layout),
                 "calibration": calibration_key(adapter.calibration_snapshot())}
        selected, decision = select_configuration(model, basis)
        configured = self._techniques.create(technique.name, {**options, **selected})
        problems = configured.admission_problems(app, adapter.description)
        if problems:
            raise ValueError(f"selected configuration is not admissible: {'; '.join(problems)}")
        self.decisions.setdefault(job.job_id, []).append({"configuration": decision})
        self._started[job.job_id] = configured
        return configured

    @staticmethod
    def technique_context(job: JobContext, adapter: BackendAdapter, *,
                          initial_layout: tuple[int, ...] | None = None) -> TechniqueContext:
        """Register the backend's current calibration with ``job`` and describe the plan basis."""
        snapshot = adapter.calibration_snapshot()
        if snapshot is not None:
            job.register_snapshot(snapshot)
        return TechniqueContext(backend=adapter.description, compilation_target=adapter.compilation_target(),
                                calibration_snapshot_id=None if snapshot is None else snapshot.snapshot_id,
                                initial_layout=initial_layout)

    def _select(self, application: Application,
                options: Mapping[str, JSONValue] | None) -> tuple[Technique, BackendAdapter]:
        """Return the explicitly selected technique and quantum backend adapter."""
        hints = application.hints
        if not hints.techniques:
            raise ValueError("select a technique explicitly; classification is disabled")
        if not hints.backends:
            raise ValueError("select a quantum backend explicitly; classification is disabled")
        technique = self._techniques.create(hints.techniques[0], options)
        if hints.backends[0] not in self._backends:
            raise ValueError(f"unknown backend: {hints.backends[0]}")
        adapter = self._backends.get(hints.backends[0])
        if not adapter.description.is_quantum:
            raise ValueError(f"backend {adapter.backend_id} does not execute quantum tasks")
        return technique, adapter

    def admission_problems(self, application: Application, technique: Technique,
                           backend: BackendDescription) -> tuple[str, ...]:
        """Return every reason the request cannot be admitted on ``backend``.

        Budgets are admitted only where evidence and enforcement exist: a
        shot budget must cover the technique's planned shots, a quantum time
        budget needs a backend that reports physical QPU time, and classical
        time and memory budgets are not enforceable yet.
        """
        problems = list(self._fidelity.admission_problems(application))
        constraints = application.constraints
        if (constraints.quantum_time_budget_s is not None
                and not backend.has_capability(BackendCapability.REPORTS_QUANTUM_TIME)):
            detail = ("is a classical simulator and reports no physical QPU time"
                      if backend.has_capability(BackendCapability.SIMULATOR)
                      else "does not report physical QPU time")
            problems.append(f"quantum_time_budget_s cannot be enforced: backend {backend.backend_id} {detail}")
        if constraints.classical_time_budget_s is not None:
            problems.append("classical_time_budget_s cannot be enforced: CPU time of local tasks, "
                            "handlers, and simulation is not attributed yet")
        if constraints.memory_budget_bytes is not None:
            problems.append("memory_budget_bytes cannot be enforced: no job memory telemetry is collected")
        if constraints.shot_budget is not None:
            shots = technique.planned_shots(application)
            if shots is None:
                problems.append(f"technique {technique.name} cannot bound its shots under shot_budget")
            elif shots > constraints.shot_budget:
                problems.append(f"technique {technique.name} requests {shots} shots, exceeding "
                                f"shot_budget={constraints.shot_budget}")
        problems.extend(technique.admission_problems(application, backend))
        return tuple(problems)

    def recover(self, job: JobContext, event: JobEvent) -> bool:
        """Respond to a blocked continuation, ending the job if no recovery is chosen.

        Blocks of an attempt that has already been replaced are ignored. A
        missing acceptable layout makes the job infeasible. Otherwise the
        technique may register a recovery; if it does not and the block was
        caused by stale calibration, the attempt is refreshed (at most
        ``max_refreshes`` times per job): it is ended, a new attempt starts,
        and the layout decision and technique run again against the
        backend's current calibration. The obsolete work's cost stays in the
        job's ledger. Return whether a recovery was registered.
        """
        if job.status is not JobStatus.ACTIVE:
            return False
        cid = event.subject_id
        continuation = job.continuations[cid]
        if not any(continuation.plan_version in a.plan_versions and a.attempt_id == job.attempt_id
                   for a in job.attempts.values()):
            return True  # Replaced by a refreshed attempt.
        if any(marker in event.reason for marker in INFEASIBLE_MARKERS):
            job.terminate(JobStatus.INFEASIBLE, reason=event.reason)
            return False
        technique = self._started.get(job.job_id)
        if technique is not None and technique.recover(job, cid, event.reason):
            self._queues.notify(job)
            return True
        if job.status is not JobStatus.ACTIVE:
            return False
        if any(marker in event.reason for marker in REFRESH_MARKERS) and self._refreshes.get(job.job_id, 0) < self._max_refreshes:
            self._refreshes[job.job_id] = self._refreshes.get(job.job_id, 0) + 1
            return self._refresh(job, event.reason)
        stage = continuation.stage
        try:
            job.terminate(JobStatus.FAILED, reason=f"{stage} blocked with no recovery "
                                                   f"(automatic retries are deferred): {event.reason}")
        except ValueError:
            pass  # Ended concurrently.
        return False

    def _refresh(self, job: JobContext, reason: str) -> bool:
        """End the attempt and replan it against the current calibration."""
        options, _, _ = self._requests[job.job_id]
        technique, adapter = self._select(job.application, options)
        job.end_attempt(reason=f"refresh: {reason}")
        job.start_attempt()
        self.decisions.setdefault(job.job_id, []).append({"refresh": reason, "attempt": job.attempt_id})
        try:
            self._launch(job, technique, adapter)
        except Exception as exc:
            job.terminate(JobStatus.FAILED, reason=f"refresh failed: {type(exc).__name__}: {exc}")
            return False
        self._queues.notify(job)
        return True

    def forget(self, job_id: str) -> None:
        """Drop a finished job's technique and request."""
        self._started.pop(job_id, None)
        self._requests.pop(job_id, None)
        self._refreshes.pop(job_id, None)


class _StagingJob:
    """A JobContext view whose ``register`` stages work in a running continuation.

    A decision continuation starts a technique through this view, so the
    technique's first work is committed with the decision's run.
    """

    def __init__(self, job: JobContext, continuation_id: str) -> None:
        self._job, self._cid = job, continuation_id

    def __getattr__(self, name: str):
        return getattr(self._job, name)

    def register(self, *, tasks=(), continuations=(), reservations=()) -> None:
        self._job.stage_continuation(self._cid, tasks=tasks, continuations=continuations, reservations=reservations)
