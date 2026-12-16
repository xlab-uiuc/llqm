"""Result collection, artifact preparation, continuation invocation, and completion.

For each task result the Post-processor asks JobContext to record it,
wraps each declared output of an accepted success in an Artifact, publishes
them, and then claims and invokes the continuation they feed. Handlers run
outside the job lock; their outputs and new work stay staged until the
ContinuationRun reported here is accepted. A submitted candidate is passed
to the Fidelity Checker and finalized. An advance request, queued after
recovery registers a replacement whose inputs are already published, claims
and invokes that replacement without waiting for a new result. The
Post-processor never interprets technique phases or output payloads.
"""

import contextlib
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from time import monotonic, perf_counter, thread_time

from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.core.artifact import Artifact
from llqm.core.job import (
    BudgetAdmissionError,
    BudgetState,
    ContinuationClaim,
    ContinuationState,
    JobContext,
    JobStatus,
    ReportDisposition,
)
from llqm.core.result import ContinuationRun, ResourceUsage, TaskResult, TaskResultStatus, TaskTiming
from llqm.core.task import Task
from llqm.fidelity.checker import FidelityChecker
from llqm.orchestration.result_queue import ResultQueue
from llqm.orchestration.task_queue import TaskQueues
from llqm.profiler.profile import Profiler

__all__ = ["PostProcessor", "task_artifacts", "budget_refusal"]

logger = logging.getLogger(__name__)


def budget_refusal(job: JobContext, reason: str) -> tuple[JobContext, str, JobStatus]:
    """Classify a budget refusal: an observed overrun fails the job, a projected one is infeasible."""
    exceeded = sorted(name for name, a in job.budget_assessments().items() if a.state is BudgetState.EXCEEDED)
    if exceeded:
        return job, f"{reason}; budget exceeded: {', '.join(exceeded)} (observed)", JobStatus.FAILED
    return job, reason, JobStatus.INFEASIBLE


def task_artifacts(task: Task, result: TaskResult) -> tuple[Artifact, ...]:
    """Wrap each declared output of a successful result in an Artifact.

    Provenance comes from the task (inputs, plan, layout, configuration);
    placement and the execution snapshot come from the result. Metadata
    links the artifact to the result that carried its payload.
    """
    snapshots = list(task.calibration_snapshot_ids)
    if result.execution_calibration_snapshot_id is not None:
        snapshots.append(result.execution_calibration_snapshot_id)
    return tuple(Artifact(
        # Task.expected_outputs is still dict[str, str], so this kind is a plain string.
        kind=kind, output_name=name, data=result.outputs[name], job_id=task.job_id,  # pyright: ignore[reportArgumentType]
        plan_version=task.plan_version, producer_task_id=task.task_id,
        dependency_ids=tuple(dict.fromkeys(task.input_refs.values())), backend_id=result.backend_id,
        layout=task.layout, configuration=task.configuration,
        calibration_snapshot_ids=tuple(dict.fromkeys(snapshots)),
        metadata={"result_id": result.result_id},
    ) for name, kind in task.expected_outputs.items())


class PostProcessor:
    """Consume task results and advance their jobs.

    Handlers are invoked one at a time on the calling thread. Their wall
    time and LLQM wait (from input readiness to invocation) are observed;
    CPU time is unavailable because a handler may use helper threads, and
    the calling thread's CPU time is kept in metadata as a lower bound.
    ``on_job_changed`` is called after each state change so job events
    are handled.
    """

    def __init__(self, result_queue: ResultQueue, task_queues: TaskQueues,
                 fidelity_checker: FidelityChecker, *, on_job_changed: Callable[[JobContext], None],
                 clock: Callable[[], float] = monotonic, profiler: Profiler | None = None) -> None:
        """Create a post-processor reading ``result_queue``; ``profiler`` receives observations."""
        self._profiler = profiler
        self._results = result_queue
        self._queues = task_queues
        self._fidelity = fidelity_checker
        self._on_job_changed = on_job_changed
        self._clock = clock

    def process_next(self, timeout: float | None = None) -> bool:
        """Process one queued result; return False if none arrived in time."""
        entry = self._results.get(timeout)
        if entry is None:
            return False
        if entry.result is None:
            self.advance(entry.job, entry.ready_at)
        else:
            self.process(entry.job, entry.result)
        return True

    def request_advance(self, job: JobContext) -> None:
        """Queue an attempt to invoke ``job``'s ready continuations on this thread."""
        self._results.request_advance(job, self._clock())

    def advance(self, job: JobContext, ready_at: float) -> None:
        """Claim and invoke each waiting continuation whose inputs are ready.

        Continuations still waiting on results are left alone; the results
        will advance them. Orchestration errors fail the job.
        """
        try:
            for cid, state in job.continuation_states.items():
                if state is ContinuationState.WAITING and job.status is JobStatus.ACTIVE:
                    self._advance(job, cid, ready_at)
        except Exception as exc:
            logger.exception("Advancing job %s failed", job.job_id)
            self._end(job, f"advancing waiting continuations failed: {type(exc).__name__}: {exc}")
        self._on_job_changed(job)

    def process(self, job: JobContext, result: TaskResult) -> None:
        """Record a result and advance its job; orchestration errors fail the job."""
        try:
            self._process(job, result)
        except Exception as exc:
            logger.exception("Post-processing failed for task %s", result.task_id)
            self._end(job, f"post-processing of task {result.task_id} failed: {type(exc).__name__}: {exc}")
        self._on_job_changed(job)

    def _process(self, job: JobContext, result: TaskResult) -> None:
        """Accept the result, publish its artifacts, and try its continuation."""
        try:
            disposition = job.accept_result(result)
        except ValueError as exc:
            # Uncorrelated or conflicting reports must not enter this job's accounting.
            logger.warning("Rejected result %s for task %s: %s", result.result_id, result.task_id, exc)
            return
        if self._profiler is not None:
            self._profiler.record_task(job, job.tasks[result.task_id], result, disposition)
        if disposition is not ReportDisposition.ACCEPTED:
            if result.status is not TaskResultStatus.SUCCEEDED:
                logger.info("Task %s %s: %s", result.task_id, result.status, result.error)
            return
        task = job.tasks[result.task_id]
        job.publish_task_artifacts(task.task_id, task_artifacts(task, result))
        self._advance(job, job.active_continuation(task.continuation_id), self._clock())

    def _advance(self, job: JobContext, continuation_id: str, ready_at: float) -> None:
        """Claim a continuation if its inputs are ready and invoke its handler."""
        try:
            claim = job.claim_continuation(continuation_id)
        except BudgetAdmissionError as exc:
            self._end(*budget_refusal(job, f"continuation {continuation_id} was not admitted: {exc}"))
            return
        except ValueError:
            return  # The job ended after the result was accepted.
        if claim is None:
            return
        run = self._invoke(job, claim, ready_at)
        disposition = job.finish_continuation(claim, run)
        if self._profiler is not None:
            self._profiler.record_run(job, claim.continuation, run, disposition)
        if disposition is ReportDisposition.ACCEPTED:
            self._queues.notify(job)
        elif run.status is TaskResultStatus.SUCCEEDED:
            logger.info("Continuation %s output was not accepted", continuation_id)

    def _invoke(self, job: JobContext, claim: ContinuationClaim, ready_at: float) -> ContinuationRun:
        """Run a claimed handler and describe the invocation."""
        continuation = claim.continuation
        wait = Measurement(value=max(0.0, self._clock() - ready_at), status=MeasurementStatus.OBSERVED)
        started_at = datetime.now(UTC)
        wall, cpu = perf_counter(), thread_time()
        try:
            continuation.handler(claim.inputs)
            status, error = TaskResultStatus.SUCCEEDED, None
        except Exception as exc:
            logger.info("Continuation %s handler raised", continuation.continuation_id, exc_info=True)
            status = TaskResultStatus.FAILED
            error = f"{continuation.stage} handler failed: {type(exc).__name__}: {exc}"
        cpu, wall = thread_time() - cpu, perf_counter() - wall
        try:
            staged = job.staged_artifact_ids(claim)
        except ValueError:
            staged = ()
        return ContinuationRun(
            continuation_id=continuation.continuation_id, job_id=job.job_id,
            plan_version=continuation.plan_version, status=status, published_artifact_ids=staged,
            timing=TaskTiming(llqm_queue_wait_s=wait,
                              execution_time_s=Measurement(value=wall, status=MeasurementStatus.OBSERVED),
                              started_at=started_at, finished_at=datetime.now(UTC)),
            usage=ResourceUsage(), error=error,
            metadata={"calling_thread_cpu_time_s": cpu,
                      "cpu_time_note": "lower bound from the calling thread; not reported as usage"},
        )

    def complete(self, job: JobContext, artifact_id: str) -> None:
        """Assess a submitted candidate and finalize the job with the verdict.

        A candidate that cannot be finalized (for example, because work is
        still outstanding) fails the job, since additional runs are deferred.
        """
        if job.status is not JobStatus.ACTIVE:
            return
        try:
            verdict = self._fidelity.assess(job.application, job.artifacts[artifact_id])
            uncertain = sorted(name for name, a in job.budget_assessments().items()
                               if a.state is BudgetState.UNCERTAIN)
            # Without an observed overrun, uncertain evidence completes the job and is stated in the reason.
            reason = verdict.reason + (f"; budget compliance uncertain (estimated, missing, or pending "
                                       f"evidence): {', '.join(uncertain)}" if uncertain else "")
            job.finalize(artifact_id, fidelity_passed=verdict.passed, reason=reason,
                         assessment=verdict.assessment, allow_uncertain_budget=True)
        except ValueError as exc:
            self._end(job, f"candidate {artifact_id} could not be finalized: {exc}")

    @staticmethod
    def _end(job: JobContext, reason: str, status: JobStatus = JobStatus.FAILED) -> None:
        """End a job unless it has already ended."""
        if job.status is JobStatus.ACTIVE:
            with contextlib.suppress(ValueError):  # Ended concurrently.
                job.terminate(status, reason=reason)
