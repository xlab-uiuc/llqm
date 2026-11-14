"""Initial decisions, admission, technique startup, and recovery decisions.

With classification disabled, the technique and quantum backend are
selected explicitly from the application's hints (the first entry of
each). Admission then rejects requests no available plan can satisfy:
unknown selections, programs the technique cannot run, fidelity targets
without an estimator, and budgets that cannot be enforced or are too small.
A rejected job ends as INFEASIBLE with every reason. An admitted job's
technique registers its first work. Layout selection is left to the
technique's preparation for now.

When a continuation is blocked, the owning technique may register
replacement work; automatic retries are deferred, so the default is to end
the job as FAILED with the blocking reason.
"""

from collections.abc import Mapping
import logging

from llqm.backends.adapter import BackendAdapter
from llqm.backends.base import BackendCapability, BackendDescription
from llqm.backends.registry import BackendRegistry
from llqm.common.types import JSONValue
from llqm.core.application import Application
from llqm.core.job import JobContext, JobEvent, JobStatus
from llqm.fidelity.checker import FidelityChecker
from llqm.orchestration.task_queue import TaskQueues
from llqm.techniques.base import Technique, TechniqueContext
from llqm.techniques.registry import TechniqueRegistry

__all__ = ["Preprocessor"]

logger = logging.getLogger(__name__)


class Preprocessor:
    """Select, admit, and start each job's technique, and decide recovery."""

    def __init__(self, backends: BackendRegistry, techniques: TechniqueRegistry, task_queues: TaskQueues,
                 fidelity_checker: FidelityChecker) -> None:
        """Create a preprocessor over the configured registries."""
        self._backends = backends
        self._techniques = techniques
        self._queues = task_queues
        self._fidelity = fidelity_checker
        self._started: dict[str, Technique] = {}

    def start(self, job: JobContext, *, technique_options: Mapping[str, JSONValue] | None = None) -> bool:
        """Admit a job and start its technique; return whether work was registered."""
        try:
            technique, adapter = self._select(job.application, technique_options)
            problems = self.admission_problems(job.application, technique, adapter.description)
        except (TypeError, ValueError) as exc:
            problems = (f"invalid request: {exc}",)
        if problems:
            job.terminate(JobStatus.INFEASIBLE, reason="; ".join(problems))
            return False
        self._started[job.job_id] = technique
        try:
            technique.start(job, TechniqueContext(backend=adapter.description,
                                                  compilation_target=adapter.compilation_target()))
        except Exception as exc:
            logger.exception("Technique %s failed to start", technique.name)
            job.terminate(JobStatus.FAILED,
                          reason=f"technique {technique.name} failed to start: {type(exc).__name__}: {exc}")
            return False
        # Queued only once its first work exists, so no listener sees an empty job.
        self._queues.add_job(job)
        self._queues.notify(job)
        return True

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
            shots = technique.planned_shots()
            if shots is None:
                problems.append(f"technique {technique.name} cannot bound its shots under shot_budget")
            elif shots > constraints.shot_budget:
                problems.append(f"technique {technique.name} requests {shots} shots, exceeding "
                                f"shot_budget={constraints.shot_budget}")
        problems.extend(technique.admission_problems(application, backend))
        return tuple(problems)

    def recover(self, job: JobContext, event: JobEvent) -> bool:
        """Respond to a blocked continuation, ending the job if no recovery is chosen.

        Return whether the technique registered a recovery. Its new tasks
        are announced to the Planner here; a replacement continuation whose
        inputs are already published still needs the Post-processor.
        """
        if job.status is not JobStatus.ACTIVE:
            return False
        technique = self._started.get(job.job_id)
        cid = event.subject_id
        if technique is not None and technique.recover(job, cid, event.reason):
            self._queues.notify(job)
            return True
        stage = job.continuations[cid].stage
        try:
            job.terminate(JobStatus.FAILED, reason=f"{stage} blocked with no recovery "
                                                   f"(automatic retries are deferred): {event.reason}")
        except ValueError:
            pass  # Ended concurrently.
        return False

    def forget(self, job_id: str) -> None:
        """Drop a finished job's technique."""
        self._started.pop(job_id, None)
