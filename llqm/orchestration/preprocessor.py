"""Initial decisions, admission, technique startup, and recovery decisions.

With classification disabled, the technique is selected explicitly from the
application's hints (the first entry). The candidate quantum backends are
the job's viable backends, chosen by the master and published as its
``BACKEND_SELECTION`` artifact. Admission keeps the candidates on which some
plan can run: it drops backends that cannot execute quantum work, that the
technique cannot run the program on, whose budgets cannot be enforced, or
that the layout policy rejects. If none is left, the job ends as INFEASIBLE
with every reason.

Decisions: every admitted backend gets a CPU task running the user's layout
policy, which chooses a layout for that backend. Their outputs fan in to one
continuation that registers a single CPU task running the user's placement
policy over all of them; its continuation starts the technique on the chosen
backend and layout. A configuration model, when supplied, then selects the
technique options if its basis matches the job.

When a continuation is blocked, the owning technique may register
replacement work. Stale calibration (expired by the Drift Gate, or a known
disagreement found after execution) triggers a bounded refresh of the
attempt, which reruns layout and placement selection. Automatic retries for
other causes are deferred, so the default is to end the job as FAILED with
the blocking reason.
"""

import logging
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any
from uuid import uuid4

from llqm.backends.adapter import BackendAdapter
from llqm.backends.base import PYTHON_CPU, BackendCapability, BackendDescription
from llqm.backends.registry import BackendRegistry
from llqm.common.types import JSONValue
from llqm.core.application import Application
from llqm.core.artifact import ArtifactKind
from llqm.core.continuation import Continuation, ContinuationInputs
from llqm.core.job import JobContext, JobEvent, JobStatus
from llqm.core.layout import Layouts
from llqm.core.task import Task
from llqm.fidelity.checker import FidelityChecker
from llqm.orchestration.drift import DRIFT_REASON
from llqm.orchestration.task_queue import TaskQueues
from llqm.policy.layout import BackendView, BaseLayoutSelector
from llqm.policy.placement import BasePlacementSelector
from llqm.profiler.models import ConfigurationModel, calibration_key, circuit_fingerprint, select_configuration
from llqm.techniques.base import Technique, TechniqueContext
from llqm.techniques.registry import TechniqueRegistry

__all__ = ["Preprocessor"]

logger = logging.getLogger(__name__)

STAGE_LAYOUT = "layout_selection"
STAGE_PLACEMENT = "placement_selection"
NO_LAYOUT = "no acceptable layout"
NO_BACKEND = "no viable quantum backend"
MODEL_MISMATCH = "configuration model basis does not match"
# Decision failures that mean no admissible plan exists.
INFEASIBLE_MARKERS = (NO_LAYOUT, MODEL_MISMATCH, "configuration model has no assessed",
                      "selected configuration is not admissible")
# Blocks caused by stale or disagreeing calibration, which a refresh can resolve.
REFRESH_MARKERS = (DRIFT_REASON, "known calibration disagreement")


# Task operations are module functions bound with partial, and receive BackendView records rather
# than adapters, so a process-isolated CPU backend can pickle them.

def _run_layout_policy(policy: BaseLayoutSelector, app: Application, backend: BackendView) -> dict[str, Layouts]:
    """
    Runs the layout policy.

    This is where the layout selection is preformed,
    and this function is called by the task created by the preprocessor.
    """

    layouts = policy.select(app, backend)
    if not isinstance(layouts, Layouts):
        raise TypeError(f"layout policy returned {type(layouts).__name__}, expected Layouts")
    if layouts.backend_id != backend.backend_id:
        raise ValueError(f"layout policy returned layouts for {layouts.backend_id!r}, "
                         f"expected {backend.backend_id!r}")
    return {"layouts": layouts}


def _run_placement_policy(policy: BasePlacementSelector, app: Application, backends: Mapping[str, BackendView],
                          **candidates: Layouts) -> dict[str, Layouts]:
    """
    Runs the placement policy.

    This is where the placement selection is preformed,
    and this function is called by the task created by the preprocessor.
    """

    ordered = [candidates[name] for name in sorted(candidates, key=lambda name: int(name.rsplit("_", 1)[1]))]
    chosen = policy.select(app, ordered, backends)
    if not any(chosen is candidate for candidate in ordered):
        raise ValueError("placement policy must return one of its candidates")
    return {"placement": chosen}


class Preprocessor:
    """Select, admit, and start each job's technique, and decide recovery."""

    def __init__(self, backends: BackendRegistry, techniques: TechniqueRegistry, task_queues: TaskQueues,
                 fidelity_checker: FidelityChecker, layout_policy: BaseLayoutSelector,
                 placement_policy: BasePlacementSelector, *, max_refreshes: int = 1) -> None:
        """Create a preprocessor; ``max_refreshes`` bounds calibration refreshes per job.

        ``layout_policy`` chooses a layout on each viable backend and
        ``placement_policy`` chooses the backend and layout pair to run on.
        """
        self._max_refreshes = max_refreshes
        self._requests: dict[str, tuple] = {}
        self._refreshes: dict[str, int] = {}
        self.decisions: dict[str, list] = {}
        self._backends = backends
        self._techniques = techniques
        self._queues = task_queues
        self._fidelity = fidelity_checker
        self._started: dict[str, Technique] = {}
        self._layout_policy = layout_policy
        self._placement_policy = placement_policy

    def start(self, job: JobContext, *, technique_options: Mapping[str, JSONValue] | None = None,
              configuration_model: ConfigurationModel | None = None) -> bool:
        """Admit a job and preform the layout and placement decisions.

        Before we preform any computation, we must determine the layouts for the given application and backend.
        For each admitted backend in the job's backend selection artifact, a CPU task runs the user's layout
        policy to select a layout on that backend, since this can be expensive.

        Once these layouts are generated, a CPU task runs the user's placement policy over all of them to
        select the backend and layout pair for execution, and the technique starts on that pair.

        How each policy uses the application, its hints included, is up to the policy.

        TODO: Need to preform some kind of technique selection here, but for now we will just use the first technique in the hints.

        A ``configuration_model`` selects technique options when its basis
        matches the job.
        """
        self._requests[job.job_id] = (dict(technique_options or {}), configuration_model)
        try:
            technique = self._technique(job.application, technique_options)
            views, problems = self._admissible_backends(job, technique)
        except (TypeError, ValueError) as exc:
            job.terminate(JobStatus.FAILED, reason=f"invalid request: {exc}")
            return False
        if not views:
            job.terminate(JobStatus.INFEASIBLE, reason="; ".join(problems) or NO_BACKEND)
            return False
        try:
            self._launch(job, technique, views)
        except Exception as exc:
            if job.status is JobStatus.ACTIVE:
                logger.exception("Decisions for technique %s failed to start", technique.name)
                job.terminate(JobStatus.FAILED,
                              reason=f"technique {technique.name} failed to start: {type(exc).__name__}: {exc}")
            return False
        # Queued only once its first work exists, so no listener sees an empty job.
        self._queues.add_job(job)
        self._queues.notify(job)
        return True

    def _viable_backends(self, job: JobContext) -> list[str]:
        """Return the IDs of the viable jobs"""
        selections = job.get_artifacts_by_kind(ArtifactKind.BACKEND_SELECTION)
        if not selections:
            raise ValueError("the job has no backend selection artifact")
        return selections[0].data

    def _admissible_backends(self, job: JobContext,
                             technique: Technique) -> tuple[tuple[BackendView, ...], tuple[str, ...]]:
        """
        Returns views of all the viable backends for this given context.

        We also provide a list of problems that caused some backends to be removed from the viable list.
        """
        app = job.application
        problems = [f"unknown backend: {b}" for b in app.hints.backends if b not in self._backends]
        admitted = []
        for backend_id in self._viable_backends(job):
            adapter = self._backends.get(backend_id)
            if not adapter.description.is_quantum:
                # Unhinted classical backends are expected among the viable ones and dropped silently.
                if backend_id in app.hints.backends:
                    problems.append(f"backend {backend_id} does not execute quantum tasks")
                continue
            view = BackendView.of(adapter)
            found = (*self.admission_problems(app, technique, view.description),
                     *self._layout_policy.admission_problems(app, view))
            if found:
                problems.extend(found)
            else:
                admitted.append(view)
        return tuple(admitted), tuple(dict.fromkeys(problems))

    def _launch(self, job: JobContext, technique: Technique, views: Sequence[BackendView]) -> None:
        """
        Register the layout and placement tasks for the job.

        We create a layout task for each backend,
        and a placement task that takes the outputs of all the layout tasks as inputs.
        """

        self._started[job.job_id] = technique
        app, plan, cid = job.application, job.plan_version, str(uuid4())
        tasks = []
        for view in views:
            snapshot = view.calibration
            if snapshot is not None:
                job.register_snapshot(snapshot)
            tasks.append(Task(
                job_id=job.job_id, application_id=app.application_id, plan_version=plan, task_type=PYTHON_CPU,
                stage=STAGE_LAYOUT, continuation_id=cid,
                operation=partial(_run_layout_policy, self._layout_policy, app, view),
                expected_outputs={"layouts": ArtifactKind.BACKEND_LAYOUT},
                configuration=self._layout_policy.configuration,
                calibration_snapshot_ids=() if snapshot is None else (snapshot.snapshot_id,),
                metadata={"candidate_backend": view.backend_id}))
        task_ids = tuple(t.task_id for t in tasks)
        job.register(tasks=tasks, continuations=(Continuation(
            continuation_id=cid, job_id=job.job_id, plan_version=plan, stage=STAGE_LAYOUT,
            handler=partial(self._on_layouts, job, cid, plan, technique, task_ids,
                            {v.backend_id: v for v in views}),
            required_task_ids=task_ids,
            requires_common_snapshot=False),))

    def _on_layouts(self, job: JobContext, cid: str, plan: int, technique: Technique, task_ids: tuple[str, ...],
                    views: Mapping[str, BackendView], inputs: ContinuationInputs) -> None:
        """Register the placement task over every backend's layouts (the layout fan-in continuation)."""
        # Name inputs by the layout tasks' order, so the placement policy sees the candidates in backend order.
        refs = {f"candidate_{i}": inputs[tid][0].artifact_id for i, tid in enumerate(task_ids)}
        next_cid = str(uuid4())
        task = Task(job_id=job.job_id, application_id=job.application.application_id, plan_version=plan,
                    task_type=PYTHON_CPU, stage=STAGE_PLACEMENT, continuation_id=next_cid, input_refs=refs,
                    operation=partial(_run_placement_policy, self._placement_policy, job.application, views),
                    expected_outputs={"placement": ArtifactKind.PLACEMENT})
        job.stage_continuation(cid, tasks=(task,), continuations=(Continuation(
            continuation_id=next_cid, job_id=job.job_id, plan_version=plan, stage=STAGE_PLACEMENT,
            handler=partial(self._on_placement, job, next_cid, technique), required_task_ids=(task.task_id,),
            requires_common_snapshot=False),))

    def _on_placement(self, job: JobContext, cid: str, technique: Technique, inputs: ContinuationInputs) -> None:
        """Start the technique on the chosen backend and layout (the placement continuation)."""
        (artifact,), = inputs.values()
        placement: Layouts = artifact.data
        if not placement.usable:
            raise ValueError(f"{NO_LAYOUT}: none of {len(placement.candidate_layouts)} candidates on backend "
                             f"{placement.backend_id} was acceptable")
        adapter = self._backends.get(placement.backend_id)
        selected = placement.selected
        layout = None if selected is None else tuple(selected.layout)
        technique = self._configured(job, technique, adapter, layout)
        technique.start(_StagingJob(job, cid), self.technique_context(job, adapter, initial_layout=layout))

    def _configured(self, job: JobContext, technique: Technique, adapter: BackendAdapter,
                    layout: tuple[int, ...] | None) -> Technique:
        """Apply a configuration model's selection, if one was supplied and matches this job."""
        options, model = self._requests[job.job_id]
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

    def _technique(self, application: Application, options: Mapping[str, JSONValue] | None) -> Technique:
        """Return the explicitly selected technique."""
        if not application.hints.techniques:
            raise ValueError("select a technique explicitly; classification is disabled")
        return self._techniques.create(application.hints.techniques[0], options)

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
        and the layout and placement decisions and technique run again
        against the backends' current calibration. The obsolete work's cost
        stays in the job's ledger. Return whether a recovery was registered.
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
        """End the attempt and replan it, layout and placement included, against the current calibration."""
        options, _ = self._requests[job.job_id]
        technique = self._technique(job.application, options)
        job.end_attempt(reason=f"refresh: {reason}")
        job.start_attempt()
        self.decisions.setdefault(job.job_id, []).append({"refresh": reason, "attempt": job.attempt_id})
        try:
            views, problems = self._admissible_backends(job, technique)
            if not views:
                raise ValueError("; ".join(problems) or NO_BACKEND)
            self._launch(job, technique, views)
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

    def __getattr__(self, name: str) -> Any:
        return getattr(self._job, name)

    def register(self, *, tasks=(), continuations=(), reservations=()) -> None:
        self._job.stage_continuation(self._cid, tasks=tasks, continuations=continuations, reservations=reservations)
