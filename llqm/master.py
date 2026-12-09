"""LLQM initialization, shared service ownership, and job creation.

LLQMMaster owns the backend registry, queues, Preprocessor, Planner,
Executor, Post-processor, and Fidelity Checker, and runs two listeners: the
Planner polls the task queues and the Post-processor polls the Results
Queue. Adapters wait for backends on their own threads. Job events are
routed here: blocked continuations go to the Preprocessor, submitted
candidates to the Post-processor for completion, and cancellation requests
to the Executor.
"""

import logging
from collections.abc import Iterable, Mapping
from threading import Event, Lock, Thread
from time import monotonic
from typing import TYPE_CHECKING, Any, Self

from llqm.backends.adapter import BackendAdapter
from llqm.backends.registry import BackendRegistry
from llqm.common.types import JSONObject, JSONValue
from llqm.common.validation import validate_nonnegative_real
from llqm.core.application import Application
from llqm.core.artifact import Artifact, ArtifactKind
from llqm.core.job import JobContext, JobEvent, JobOutcome, JobStatus
from llqm.fidelity.checker import FidelityChecker
from llqm.orchestration.drift import DriftGate
from llqm.orchestration.executor import Executor
from llqm.orchestration.planner import Planner
from llqm.orchestration.postprocessor import PostProcessor
from llqm.orchestration.preprocessor import Preprocessor
from llqm.orchestration.result_queue import ResultQueue
from llqm.orchestration.task_queue import TaskQueues
from llqm.policy.backend_select import BaseBackendSelector, SelectAllBackends
from llqm.policy.layout import BaseLayoutSelector, TranspilerLayout
from llqm.policy.placement import BasePlacementSelector, BestPlacement
from llqm.policy.qem import HintedQEM, QEMPolicy
from llqm.profiler.profile import Profiler
from llqm.techniques.registry import TechniqueRegistry

if TYPE_CHECKING:
    from llqm.config import RuntimeConfig
    from llqm.profiler.models import ConfigurationModel

__all__ = ["LLQMMaster", "default_backends"]

logger = logging.getLogger(__name__)


def default_backends() -> tuple[BackendAdapter, ...]:
    """Return the local CPU backend and a noiseless Aer simulator named ``aer``."""
    from llqm.backends.ibm.aer import AerAdapter
    from llqm.backends.local import LocalAdapter

    return LocalAdapter(), AerAdapter()


class LLQMMaster:
    """The LLQM runtime: accepts applications and returns their outcomes.

    Use as a context manager, or call ``start`` and ``shutdown``. Jobs
    keep their records after shutdown so results remain inspectable.
    ``poll_interval_s`` bounds how long listeners sleep between checks of
    recovery deadlines and shutdown requests.
    """

    def __init__(self, *, backends: Iterable[BackendAdapter] | None = None,
                 techniques: TechniqueRegistry | None = None,
                 fidelity_checker: FidelityChecker | None = None,
                 poll_interval_s: float = 0.05, recovery_timeout_s: float = 60,
                 profiler: Profiler | None = None, drift_gate: DriftGate | None = None,
                 max_refreshes: int = 1, preferred_backends: Iterable[str] | None = None,
                 layout_policy: BaseLayoutSelector | None = None,
                 placement_policy: BasePlacementSelector | None = None,
                 qem_policy: QEMPolicy | None = None) -> None:
        """Wire the shared services; defaults are the local CPU and Aer backends.

        ``profiler`` receives every task and handler observation and each
        job's outcome; a fresh in-memory Profiler is used when omitted.
        ``drift_gate`` checks calibration before QPU dispatch (a default
        gate when omitted); ``max_refreshes`` bounds calibration refreshes
        per job. ``layout_policy`` chooses a layout on each viable backend
        (default: ``TranspilerLayout``, which leaves it to the transpiler) and ``placement_policy``
        chooses the backend and layout to run on (default: best ``log_esp``). ``qem_policy`` chooses
        and configures the technique (default: ``HintedQEM``, the first technique hint with the
        submitted options, created from ``techniques``).
        """
        validate_nonnegative_real(poll_interval_s, "poll_interval_s")
        validate_nonnegative_real(recovery_timeout_s, "recovery_timeout_s")
        self._poll = poll_interval_s
        self._recovery_timeout = recovery_timeout_s
        self.backends = BackendRegistry(default_backends() if backends is None else backends)
        self.preferred_backends: list[str] = [] if preferred_backends is None else list(preferred_backends)
        self.task_queues = TaskQueues()
        self.result_queue = ResultQueue()
        fidelity = fidelity_checker or FidelityChecker()
        self.executor = Executor(self.result_queue, on_capacity=self.task_queues.notify)
        self.techniques = techniques or TechniqueRegistry()
        self.preprocessor = Preprocessor(self.backends, self.task_queues, fidelity,
                                         layout_policy or TranspilerLayout(), placement_policy or BestPlacement(),
                                         qem_policy or HintedQEM(self.techniques),
                                         max_refreshes=max_refreshes)
        self.drift_gate = drift_gate if drift_gate is not None else DriftGate()
        self.planner = Planner(self.task_queues, self.backends, self.executor,
                               on_job_changed=self.job_changed, drift_gate=self.drift_gate)
        self.profiler = profiler if profiler is not None else Profiler()
        self.postprocessor = PostProcessor(self.result_queue, self.task_queues, fidelity,
                                           on_job_changed=self.job_changed, profiler=self.profiler)
        self._lock = Lock()
        self._jobs: dict[str, JobContext] = {}
        self._finished: dict[str, Event] = {}
        self._stop_planning = Event()
        self._stop_results = Event()
        self._threads: tuple[Thread, ...] = ()
        self._state = "new"

        ###
        # Policy components
        ###

        # The backend selection policy, as of now we just default to all backends
        # TODO: Have this be configurable instead of hardcoded
        self.back_select: BaseBackendSelector = SelectAllBackends()

    @classmethod
    def from_config(cls, config: "RuntimeConfig", *, techniques: TechniqueRegistry | None = None,
                    **options: Any) -> Self:
        """Build a runtime from a ``RuntimeConfig``; ``options`` pass to the constructor."""
        from llqm.config import build_backends

        return cls(backends=build_backends(config), preferred_backends=config.preferred_backend, techniques=techniques,
                   poll_interval_s=config.poll_interval_s, recovery_timeout_s=config.recovery_timeout_s,
                   profiler=Profiler(config.observations_path), **options)

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.shutdown()

    @property
    def jobs(self) -> Mapping[str, JobContext]:
        """Return the jobs submitted to this runtime."""
        with self._lock:
            return dict(self._jobs)

    def start(self) -> Self:
        """Start the Planner and Post-processor listeners."""
        with self._lock:
            if self._state != "new":
                raise RuntimeError("runtime can only be started once")
            self._state = "running"
        self._threads = (Thread(target=self._plan_loop, name="llqm-planner", daemon=True),
                         Thread(target=self._result_loop, name="llqm-postprocessor", daemon=True))
        for thread in self._threads:
            thread.start()
        return self

    def submit(self, application: Application, *, technique_options: Mapping[str, JSONValue] | None = None,
               metadata: JSONObject | None = None,
               configuration_model: "ConfigurationModel | None" = None) -> JobContext:
        """Create a job for ``application``, admit it, and start its technique.

        A rejected request returns a job that has already ended as
        INFEASIBLE with the reasons. Classification is disabled, so the
        technique and backend come from the application's hints.
        """
        with self._lock:
            if self._state != "running":
                raise RuntimeError("runtime is not running")
            request = {"technique_options": dict(technique_options or {}),
                       "configuration_model": None if configuration_model is None else configuration_model.basis}
            job = JobContext(application, metadata={"request": request, **(metadata or {})},
                             recovery_timeout_s=self._recovery_timeout)

            # Before we do anything, we need to figure out the viable backends for this job
            self.publish_viable_backends(job)

            self._jobs[job.job_id] = job
            self._finished[job.job_id] = Event()
        self.preprocessor.start(job, technique_options=technique_options, configuration_model=configuration_model)
        self.job_changed(job)
        return job

    def publish_viable_backends(self, job: JobContext) -> None:
        """Publish the job's viable backends as its ``BACKEND_SELECTION`` artifact.

        The Preprocessor chooses among these, so a job started without
        ``submit`` needs this first.
        """
        # If any of these sets are empty, then we need to exclude it from the intersection
        all_backs = set(self.backends._adapters.keys())

        preferred_backs = set(self.preferred_backends) if self.preferred_backends else all_backs
        application_backs = set(job.application.hints.backends) if job.application.hints.backends else all_backs
        selected_backs = set(self.back_select.select(self.backends)) if self.back_select else all_backs

        # All backends that are allowed

        allowed = all_backs & preferred_backs & application_backs & selected_backs

        # Keep a deterministic order as set insertion can vary between runs.
        # This makes the backend ordering deterministic
        # By default we choose the backend hints order, but if not present then we use the order of the backends in the registry
        order = job.application.hints.backends or tuple(self.backends._adapters.keys())
        backs = [b for b in dict.fromkeys(order) if b in allowed]

        # Add the viable backends to the job data as an artifact
        # TODO: Are these provided values correct? Need to double check
        # Also, producer task ID may cause problems, either we hardcode an accepted ID for LLQM master,
        # or we relax the validation to allow for a None producer task ID

        jobs = Artifact(output_name="viable_backends", job_id=job.job_id, producer_task_id="LLQM_MASTER", plan_version=0, kind=ArtifactKind.BACKEND_SELECTION, data=list(backs))

        job.publish_artifact(jobs)

    def wait(self, job: JobContext, timeout: float | None = None) -> JobOutcome:
        """Block until ``job`` ends and return its outcome.

        The job's own status is checked at each poll interval as well, so a
        waiter returns even if the finish notification was never routed.
        """
        with self._lock:
            finished = self._finished.get(job.job_id)
        if finished is None:
            raise ValueError(f"job {job.job_id} was not submitted to this runtime")
        deadline = None if timeout is None else monotonic() + timeout
        while job.outcome is None:
            step = self._poll or None
            if deadline is not None:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"job {job.job_id} did not finish within {timeout} s")
                step = remaining if step is None else min(step, remaining)
            finished.wait(step)
        return job.outcome

    def run(self, application: Application, *, technique_options: Mapping[str, JSONValue] | None = None,
            timeout: float | None = None, **request: Any) -> JobContext:
        """Submit ``application`` (``request`` passes a configuration model) and wait for it to end."""
        job = self.submit(application, technique_options=technique_options, **request)
        self.wait(job, timeout)
        return job

    def job_changed(self, job: JobContext) -> None:
        """Drain and route a job's events until none remain.

        A failure while routing one event is logged and fails the job, and
        the remaining events are still routed. A job left with nothing to
        run and no submitted candidate is ended as FAILED, since nothing
        else would end it.
        """
        while True:
            events = job.drain_events()
            if not events:
                if not job.is_stalled():
                    return
                self._end(job, "technique finished all its work without submitting a candidate result")
                continue
            for event in events:
                try:
                    self._route(job, event)
                except Exception as exc:
                    logger.exception("Routing %s for job %s failed", event.kind, job.job_id)
                    self._end(job, f"handling the {event.kind} event for {event.subject_id} failed: "
                                   f"{type(exc).__name__}: {exc}")

    def _route(self, job: JobContext, event: JobEvent) -> None:
        """Send one job event to the service that handles it."""
        match event.kind:
            case "candidate_submitted":
                self.postprocessor.complete(job, event.subject_id)
            case "continuation_blocked":
                # A replacement may carry inputs that are already published,
                # so no new result would ever trigger its invocation.
                if self.preprocessor.recover(job, event):
                    self.postprocessor.request_advance(job)
            case "cancel_task":
                self.executor.cancel(job.job_id, event.subject_id)
            case "job_finished":
                self._job_finished(job)
            case "result_rejected" | "snapshot_assumed":
                logger.warning("Job %s %s %s: %s", job.job_id, event.kind, event.subject_id, event.reason)

    @staticmethod
    def _end(job: JobContext, reason: str) -> None:
        """Fail a job unless it has already ended."""
        if job.status is JobStatus.ACTIVE:
            try:
                job.terminate(JobStatus.FAILED, reason=reason)
            except ValueError:
                pass  # Ended concurrently.

    def _job_finished(self, job: JobContext) -> None:
        """Stop serving a finished job and wake its waiters."""
        try:
            self.task_queues.remove_job(job.job_id)
            self.preprocessor.forget(job.job_id)
            self.profiler.record_outcome(job)
            logger.info("Job %s %s: %s", job.job_id, job.outcome.status, job.outcome.reason)
        finally:
            with self._lock:
                finished = self._finished.setdefault(job.job_id, Event())
            finished.set()

    def _plan_loop(self) -> None:
        """Dispatch ready work whenever the queues signal or the poll interval passes."""
        while not self._stop_planning.is_set():
            self.task_queues.wait(self._poll)
            if self._stop_planning.is_set():
                break
            try:
                self.planner.dispatch_ready()
            except Exception:
                logger.exception("Planner iteration failed")

    def _result_loop(self) -> None:
        """Process results until shutdown has drained the Results Queue."""
        while True:
            try:
                if self.postprocessor.process_next(self._poll):
                    continue
                if self._stop_results.is_set() and self.result_queue.empty():
                    break
                for job in self.jobs.values():
                    if job.status is JobStatus.ACTIVE and job.check_recovery_timeouts():
                        self.job_changed(job)
            except Exception:
                logger.exception("Post-processor iteration failed")

    def shutdown(self, *, timeout: float | None = None) -> None:
        """Cancel unfinished jobs, stop dispatch, drain results, and join listeners.

        Submissions already running finish and still report their usage;
        queued backend work is cancelled.
        """
        with self._lock:
            state, self._state = self._state, "stopping"
        if state != "running":
            if state == "new":
                self.backends.shutdown(wait=True, cancel_pending=True)
            with self._lock:
                self._state = "stopped"
            return
        for job in self.jobs.values():
            if job.status is JobStatus.ACTIVE:
                try:
                    job.terminate(JobStatus.CANCELLED, reason="runtime shutdown")
                except ValueError:
                    pass  # Ended concurrently.
                self.job_changed(job)
        self._stop_planning.set()
        self.task_queues.notify()
        self._threads[0].join(timeout)
        self.backends.shutdown(wait=True, cancel_pending=True)
        self.result_queue.close()
        self._stop_results.set()
        self._threads[1].join(timeout)
        with self._lock:
            self._state = "stopped"
