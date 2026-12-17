"""Job transitions across records: fan-in, accounting, refresh, and publication."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import cast

import pytest

from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.types import ResourceType
from llqm.core import (
    Application,
    Artifact,
    BudgetAdmissionError,
    BudgetState,
    CalibrationSnapshot,
    Classification,
    Constraints,
    Continuation,
    ContinuationRun,
    ContinuationState,
    JobContext,
    JobStatus,
    QPUOperation,
    ReportDisposition,
    ResourceUsage,
    Task,
    TaskReservation,
    TaskResult,
    TaskResultStatus,
    TaskState,
    TaskType,
)
from llqm.core.artifact import ArtifactKind

# Test-only kinds outside ArtifactKind; Artifact accepts any non-empty kind string.
MODEL = cast(ArtifactKind, "model")
ESTIMATE = cast(ArtifactKind, "estimate")


def observed(value):
    return Measurement(value=value, status=MeasurementStatus.OBSERVED)


def estimated(value):
    return Measurement(value=value, status=MeasurementStatus.ESTIMATED)


def job(**kwargs):
    constraints = kwargs.pop('constraints', Constraints())
    return JobContext(Application(program=object(), source_format='qiskit', constraints=constraints), **kwargs)


def group(context, cid='c', tids=('t',), *, common=False, qpu=False, snapshots=(), expected=None, predecessor=None):
    continuation = Continuation(
        continuation_id=cid, job_id=context.job_id, plan_version=context.plan_version,
        handler=lambda inputs: None, required_task_ids=tids, requires_common_snapshot=common,
        stage='estimate', expected_outputs=expected or {}, supersedes_continuation_id=predecessor,
    )
    tasks = tuple(Task(
        task_id=tid, job_id=context.job_id, application_id=context.application.application_id,
        plan_version=context.plan_version, stage='execute', continuation_id=cid,
        task_type=TaskType(resource=ResourceType.QPU if qpu else ResourceType.CPU,
                           interface='qiskit.sampler' if qpu else 'python'),
        operation=QPUOperation(circuit=object(), shots=10) if qpu else lambda: 1,
        expected_outputs={'value': 'counts'}, backend_id='qpu' if qpu else None,
        calibration_snapshot_ids=snapshots,
    ) for tid in tids if tid not in context.tasks)
    return continuation, tasks


def register(context, **kwargs):
    continuation, tasks = group(context, **kwargs)
    context.register(tasks=tasks, continuations=(continuation,))
    return continuation, tasks


def report(context, tid='t', **kwargs):
    task = context.tasks[tid]
    return TaskResult(**{
        'task_id': tid, 'job_id': context.job_id, 'plan_version': task.plan_version,
        'status': TaskResultStatus.SUCCEEDED, 'backend_id': task.backend_id or 'local',
        'outputs': {'value': object()}, **kwargs,
    })


def artifacts(context, result):
    task = context.tasks[result.task_id]
    snapshots = set(task.calibration_snapshot_ids)
    if result.execution_calibration_snapshot_id:
        snapshots.add(result.execution_calibration_snapshot_id)
    return tuple(Artifact(
        output_name=name, kind=task.expected_outputs[name], data=value,
        job_id=context.job_id, plan_version=task.plan_version, producer_task_id=task.task_id,
        dependency_ids=tuple(set(task.input_refs.values())), backend_id=result.backend_id,
        layout=task.layout, configuration=task.configuration, calibration_snapshot_ids=tuple(snapshots),
    ) for name, value in result.outputs.items())


def publish(context, tid='t', **kwargs):
    result = report(context, tid, **kwargs)
    assert context.accept_result(result) is ReportDisposition.ACCEPTED
    outputs = artifacts(context, result)
    context.publish_task_artifacts(tid, outputs)
    return result, outputs


def run(context, claim, **kwargs):
    return ContinuationRun(**{
        'continuation_id': claim.continuation.continuation_id, 'job_id': context.job_id,
        'plan_version': claim.continuation.plan_version, 'status': TaskResultStatus.SUCCEEDED,
        **kwargs,
    })


def test_registration_is_atomic_and_only_exposes_ready_typed_work():
    # An invalid member must not leave half a group or queue entries behind;
    # committed tasks become visible only in their declared resource/interface queue.
    context = job()
    continuation, tasks = group(context, tids=('a', 'b'))
    bad = replace(tasks[1], input_refs={'missing': 'unknown'})
    with pytest.raises(ValueError, match='input artifact'):
        context.register(tasks=(tasks[0], bad), continuations=(continuation,))
    assert not context.tasks and not context.continuations and not context.ready_tasks()
    context.register(tasks=tasks, continuations=(continuation,))
    assert context.ready_tasks(tasks[0].task_type) == tasks
    with pytest.raises(TypeError):
        context.tasks['new'] = tasks[0]


def test_result_publication_precedes_fan_in_and_claim_is_atomic():
    # Out-of-order results do not trigger partial fan-in; concurrent consumers
    # can obtain only one claim after every declared artifact is published.
    context = job()
    register(context, tids=('a', 'b'))
    publish(context, 'b')
    assert context.claim_continuation('c') is None
    result = report(context, 'a')
    context.accept_result(result)
    assert context.claim_continuation('c') is None
    context.publish_task_artifacts('a', artifacts(context, result))
    with ThreadPoolExecutor(max_workers=4) as executor:
        claims = list(executor.map(lambda _: context.claim_continuation('c'), range(8)))
    claim = next(c for c in claims if c is not None)
    assert sum(c is not None for c in claims) == 1
    assert set(claim.inputs) == {'a', 'b'}
    invocation = run(context, claim)
    assert context.finish_continuation(claim, invocation) is ReportDisposition.ACCEPTED
    assert context.finish_continuation(claim, invocation) is ReportDisposition.DUPLICATE
    assert context.claim_continuation('c') is None


def test_bad_outputs_keep_cost_but_cannot_publish_and_reports_deduplicate():
    # Malformed success payloads still cost resources; a repeated event or a
    # second terminal report for the same execution must never double-count it.
    context = job(constraints=Constraints(shot_budget=100))
    register(context, qpu=True)
    result = report(context, outputs={}, usage=ResourceUsage(shots=observed(12)))
    assert context.accept_result(result) is ReportDisposition.REJECTED
    assert context.accept_result(replace(result)) is ReportDisposition.DUPLICATE
    with pytest.raises(ValueError, match='terminal result'):
        context.accept_result(replace(result, result_id='other'))
    with pytest.raises(ValueError, match='correlate'):
        context.accept_result(replace(result, job_id='foreign'))
    assert context.budget_assessments()['shot_budget'].observed == 12
    assert context.continuation_states['c'] is ContinuationState.BLOCKED
    assert len(context.usage_entries) == 1


def test_artifact_provenance_and_output_sets_are_checked_before_commit():
    # A successful result cannot be republished with a different producer,
    # backend, kind, or payload; validation leaves the artifact store untouched.
    context = job()
    register(context)
    result = report(context)
    context.accept_result(result)
    artifact = artifacts(context, result)[0]
    for invalid in (replace(artifact, producer_task_id='wrong'), replace(artifact, kind='wrong'),
                    replace(artifact, backend_id='wrong'), replace(artifact, data=object())):
        with pytest.raises(ValueError):
            context.publish_task_artifacts('t', (invalid,))
        assert not context.artifacts
    context.publish_task_artifacts('t', (artifact,))
    assert context.artifacts[artifact.artifact_id].data is result.outputs['value']


@pytest.mark.parametrize('execution', ['s1', 's2', None])
def test_common_snapshot_checks_planned_basis_and_unknown_policy(execution, caplog):
    # Matching execution snapshots still fail when they disagree with planned
    # evidence; missing execution evidence warns without inventing an ID.
    context = job()
    for sid in ('s1', 's2'):
        context.register_snapshot(CalibrationSnapshot(snapshot_id=sid, backend_id='qpu', data={}))
    register(context, tids=('a', 'b'), qpu=True, common=True, snapshots=('s1',))
    for tid in ('a', 'b'):
        publish(context, tid, execution_calibration_snapshot_id=execution)
    claim = context.claim_continuation('c')
    assert (claim is None) == (execution == 's2')
    if execution is None:
        assert 'Unknown execution snapshot' in caplog.text
        assert all(r.execution_calibration_snapshot_id is None for r in context.results.values())


def test_snapshot_check_follows_upstream_artifact_evidence():
    # Classical preprocessing can carry a calibration dependency that differs
    # from later QPU execution even when the QPU task lists no direct snapshot.
    context = job()
    for sid in ('old', 'new'):
        context.register_snapshot(CalibrationSnapshot(snapshot_id=sid, backend_id='qpu', data={}))
    register(context, cid='prepare', tids=('model',), snapshots=('old',))
    _, model_outputs = publish(context, 'model')
    claim = context.claim_continuation('prepare')
    context.finish_continuation(claim, run(context, claim))
    continuation, tasks = group(context, cid='estimate', tids=('sample',), common=True, qpu=True)
    task = replace(tasks[0], input_refs={'model': model_outputs[0].artifact_id})
    context.register(tasks=(task,), continuations=(continuation,))
    publish(context, 'sample', execution_calibration_snapshot_id='new')
    assert context.claim_continuation('estimate') is None


def test_supersession_carries_inflight_and_completed_work_across_a_chain():
    # A retained execution keeps its original IDs/version but delivers to the
    # newest continuation; dropped executions are billed without publishing.
    context = job(constraints=Constraints(shot_budget=100))
    register(context, tids=('a', 'b', 'drop'), qpu=True)
    publish(context, 'a', usage=ResourceUsage(shots=observed(10)))
    context.dispatch('b', reservation=ResourceUsage(shots=estimated(10)))
    context.advance_plan()
    replacement, tasks = group(context, cid='c2', tids=('a', 'b', 'new'), qpu=True, predecessor='c')
    context.supersede(replacement, tasks=tasks)
    context.advance_plan()
    replacement2, tasks2 = group(context, cid='c3', tids=('a', 'b'), qpu=True, predecessor='c2')
    context.supersede(replacement2, tasks=tasks2)
    publish(context, 'b', usage=ResourceUsage(shots=observed(10)))
    assert context.active_continuation('c') == 'c3'
    assert context.tasks['b'].continuation_id == 'c'
    assert context.claim_continuation('c3') is not None
    late = report(context, 'drop', usage=ResourceUsage(shots=observed(5)))
    assert context.accept_result(late) is ReportDisposition.DISCARDED
    assert context.budget_assessments()['shot_budget'].observed == 25


def test_common_snapshot_supersession_rejects_carry_over():
    # Group-wide recomputation must not quietly retain old members when the
    # continuation requires a shared calibration state.
    context = job()
    register(context, common=True)
    context.advance_plan()
    replacement, _ = group(context, cid='new', common=True, predecessor='c')
    with pytest.raises(ValueError, match='cannot carry'):
        context.supersede(replacement)
    assert 'new' not in context.continuations


def test_reserved_tasks_are_created_by_a_successful_staged_handler():
    # A fixed future fan-in set can be registered before its tasks exist;
    # the producer's staged outputs/work enter stores and queues only on success.
    context = job()
    creator, tasks = group(context, cid='creator', tids=('seed',), expected={'model': 'model'})
    consumer, future = group(context, cid='consumer', tids=('future',))
    context.register(tasks=tasks, continuations=(creator, consumer), reservations=(
        TaskReservation(task_id='future', creator_continuation_id='creator'),
    ))
    _, outputs = publish(context, 'seed')
    claim = context.claim_continuation('creator')
    artifact = Artifact(kind=MODEL, output_name='model', data=object(), job_id=context.job_id,
                        plan_version=0, producer_continuation_id='creator',
                        dependency_ids=(outputs[0].artifact_id,))
    task = replace(future[0], input_refs={'model': artifact.artifact_id})
    context.stage_continuation(claim, artifacts=(artifact,), tasks=(task,))
    assert 'future' not in context.tasks and artifact.artifact_id not in context.artifacts
    invocation = run(context, claim, published_artifact_ids=(artifact.artifact_id,))
    assert context.finish_continuation(claim, invocation) is ReportDisposition.ACCEPTED
    assert context.ready_tasks() == (task,)
    assert context.artifact_is_usable(artifact.artifact_id)


@pytest.mark.parametrize('raises', [False, True])
def test_unfulfilled_creation_obligation_blocks_and_times_out(raises):
    # A missing promised task cannot leave the downstream continuation waiting
    # forever, whether its creator failed or returned without creating it.
    now = [0.0]
    context = job(clock=lambda: now[0], recovery_timeout_s=5)
    creator, tasks = group(context, cid='creator', tids=('seed',))
    consumer, _ = group(context, cid='consumer', tids=('future',))
    context.register(tasks=tasks, continuations=(creator, consumer), reservations=(
        TaskReservation(task_id='future', creator_continuation_id='creator'),
    ))
    publish(context, 'seed')
    claim = context.claim_continuation('creator')
    invocation = run(context, claim, status=TaskResultStatus.FAILED, error='handler raised') if raises else run(context, claim)
    context.finish_continuation(claim, invocation)
    assert context.continuation_states['consumer'] is ContinuationState.BLOCKED
    assert any(e.subject_id == 'consumer' for e in context.drain_events())
    now[0] = 5
    assert context.check_recovery_timeouts()
    assert context.status is JobStatus.FAILED


def test_creation_cycles_are_rejected_without_partial_registration():
    # A continuation cannot depend on the very task it must first create.
    context = job()
    continuation, _ = group(context, tids=('future',))
    with pytest.raises(ValueError, match='cyclic'):
        context.register(continuations=(continuation,), reservations=(
            TaskReservation(task_id='future', creator_continuation_id='c'),
        ))
    assert not context.continuations


@pytest.mark.parametrize('invalidate', [False, True])
def test_failed_or_invalidated_handler_discards_stage_but_counts_cost(invalidate):
    # Handler side effects stay staged if it raises or loses valid inputs;
    # its actual CPU cost is retained regardless of whether outputs are usable.
    context = job(constraints=Constraints(classical_time_budget_s=20))
    register(context, expected={'estimate': 'estimate'})
    _, outputs = publish(context, usage=ResourceUsage(cpu_time_s=observed(1)))
    claim = context.claim_continuation('c', allow_uncertain=True)
    artifact = Artifact(kind=ESTIMATE, output_name='estimate', data=1, job_id=context.job_id,
                        plan_version=0, producer_continuation_id='c', dependency_ids=(outputs[0].artifact_id,))
    context.stage_continuation(claim, artifacts=(artifact,))
    if invalidate:
        context.invalidate_artifacts((outputs[0].artifact_id,), reason='drift')
    invocation = run(context, claim, status=TaskResultStatus.SUCCEEDED if invalidate else TaskResultStatus.FAILED,
                     error=None if invalidate else 'handler raised', published_artifact_ids=(artifact.artifact_id,),
                     usage=ResourceUsage(cpu_time_s=observed(3), gpu_time_s=observed(0)))
    assert context.finish_continuation(claim, invocation) is ReportDisposition.DISCARDED
    assert artifact.artifact_id not in context.artifacts
    assert artifact.artifact_id in context.diagnostic_artifacts
    assert context.budget_assessments()['classical_time_budget_s'].observed == 4


def test_dispatch_reservations_prevent_concurrent_overspending():
    # Outstanding reservations compete for the same job budget; rejected
    # admission must leave the second task queued and preserve the first claim.
    context = job(constraints=Constraints(shot_budget=15))
    register(context, tids=('a', 'b'), qpu=True)
    reservation = ResourceUsage(shots=estimated(10))
    context.dispatch('a', reservation=reservation)
    with pytest.raises(ValueError, match='budget'):
        context.dispatch('b', reservation=reservation)
    assert context.task_states['b'] is TaskState.QUEUED
    assert context.budget_assessments()['shot_budget'].reserved == 10
    context.accept_result(report(context, 'a', usage=ResourceUsage(shots=observed(5))))
    context.dispatch('b', reservation=reservation)


def test_missing_and_estimated_zero_usage_remain_distinct():
    # Estimates of zero are still estimates; absent evidence must not be
    # collapsed into an observed zero when assessing a hard budget.
    context = job(constraints=Constraints(classical_time_budget_s=5))
    register(context, tids=('a', 'b'))
    context.accept_result(report(context, 'a', usage=ResourceUsage(cpu_time_s=estimated(0))))
    context.accept_result(report(context, 'b'))
    assessment = context.budget_assessments()['classical_time_budget_s']
    assert assessment.observed == assessment.estimated == 0
    assert assessment.estimated_count == 1 and assessment.missing == 1
    assert assessment.state is BudgetState.UNCERTAIN


def test_memory_peaks_are_not_added_as_an_observed_job_peak():
    # Per-task peaks only bound the job peak; whole-job telemetry is required
    # to establish concurrent memory usage with complete observed evidence.
    context = job(constraints=Constraints(memory_budget_bytes=100))
    register(context, tids=('a', 'b'))
    for tid in ('a', 'b'):
        context.accept_result(report(context, tid, usage=ResourceUsage(peak_memory_bytes=observed(40))))
    assessment = context.budget_assessments()['memory_budget_bytes']
    assert assessment.observed == 40 and assessment.state is BudgetState.UNCERTAIN
    context.record_memory_peak(observed(70))
    assert context.budget_assessments()['memory_budget_bytes'].state is BudgetState.WITHIN


def test_attempts_preserve_original_correlations_and_cumulative_cost():
    # Explicit retries advance plan IDs and retain earlier accounting; late
    # reports from the ended attempt cannot feed the replacement attempt.
    context = job(constraints=Constraints(shot_budget=100))
    register(context, qpu=True)
    context.end_attempt(reason='retry requested')
    attempt = context.start_attempt()
    assert attempt.attempt_id == 1 and context.plan_version == 1
    register(context, cid='new', tids=('new-task',), qpu=True)
    late = report(context, usage=ResourceUsage(shots=observed(8)))
    assert context.accept_result(late) is ReportDisposition.DISCARDED
    assert context.budget_assessments()['shot_budget'].observed == 8
    assert context.budget_assessments(attempt_id=0)['shot_budget'].observed == 8
    assert context.budget_assessments(attempt_id=1)['shot_budget'].observed == 0


@pytest.mark.parametrize('passed', [False, True])
def test_fidelity_finalization_retains_candidate_and_verdict(passed):
    # A failed checker verdict ends the job with the achieved output retained;
    # successful completion requires the continuation lifecycle to have finished.
    context = job()
    register(context)
    _, outputs = publish(context)
    claim = context.claim_continuation('c')
    context.finish_continuation(claim, run(context, claim))
    outcome = context.finalize(outputs[0].artifact_id, fidelity_passed=passed, reason='checker verdict')
    assert outcome.status is (JobStatus.COMPLETED if passed else JobStatus.FAILED)
    assert outcome.fidelity_passed is passed
    assert outcome.candidate_artifact_id == outputs[0].artifact_id
    assert context.artifacts[outputs[0].artifact_id] is outputs[0]


def test_cancelled_job_still_accounts_for_late_execution_without_restarting():
    # Cancellation preserves its outcome even when remote work completes later;
    # the resulting cost is recorded but outputs do not re-enter the pipeline.
    context = job(constraints=Constraints(shot_budget=100))
    register(context, qpu=True)
    context.dispatch('t', reservation=ResourceUsage(shots=estimated(10)))
    outcome = context.terminate(JobStatus.CANCELLED, reason='user cancelled')
    assert context.accept_result(report(context, usage=ResourceUsage(shots=observed(10)))) is ReportDisposition.DISCARDED
    assert context.outcome is outcome
    assert not context.ready_tasks()
    assert context.budget_assessments()['shot_budget'].observed == 10


def test_handler_can_stage_using_its_bound_id_and_inline_invalidation_requests_recovery():
    # The existing handler(inputs) signature can stage an inline final artifact;
    # invalidating that output requests recovery even without downstream tasks.
    context = job()
    continuation, tasks = group(context, expected={'final': 'estimate'})

    def handler(inputs):
        output = Artifact(output_name='final', kind=ESTIMATE, data=42, job_id=context.job_id,
                          plan_version=0, producer_continuation_id='c', artifact_id='final',
                          dependency_ids=(inputs['t'][0].artifact_id,))
        context.stage_continuation('c', artifacts=(output,))

    continuation = replace(continuation, handler=handler)
    context.register(tasks=tasks, continuations=(continuation,))
    publish(context)
    claim = context.claim_continuation('c')
    claim.continuation.handler(claim.inputs)
    invocation = run(context, claim, published_artifact_ids=('final',))
    assert context.finish_continuation(claim, invocation) is ReportDisposition.ACCEPTED
    context.invalidate_artifacts(('final',), reason='invalid inline estimate')
    assert not context.artifact_is_usable('final')
    # Execution progress and validity are separate: the run still succeeded.
    assert context.continuation_states['c'] is ContinuationState.SUCCEEDED
    assert any(e.kind == 'continuation_blocked' and e.deadline is not None for e in context.drain_events())


def test_superseded_handler_cannot_commit_staged_work():
    # A handler already running when replaced still contributes usage, but
    # its late success cannot publish artifacts or enqueue its staged tasks.
    context = job(constraints=Constraints(classical_time_budget_s=50))
    register(context)
    publish(context, usage=ResourceUsage(cpu_time_s=observed(1)))
    claim = context.claim_continuation('c', allow_uncertain=True)
    downstream, work = group(context, cid='downstream', tids=('child',))
    context.stage_continuation(claim, tasks=work, continuations=(downstream,))
    context.advance_plan()
    successor, tasks = group(context, cid='next', predecessor='c')
    context.supersede(successor, tasks=tasks)
    invocation = run(context, claim, usage=ResourceUsage(cpu_time_s=observed(3), gpu_time_s=observed(0)))
    assert context.finish_continuation(claim, invocation) is ReportDisposition.DISCARDED
    assert 'child' not in context.tasks and 'downstream' not in context.continuations
    assert context.budget_assessments()['classical_time_budget_s'].observed == 4
    assert context.claim_continuation('next', allow_uncertain=True) is not None


def test_invalid_staged_work_cannot_partially_publish_successful_outputs():
    # Validation of new tasks and inline outputs is one transaction; a missing
    # input rejects the whole stage while retaining the handler's execution cost.
    context = job()
    register(context, expected={'final': 'estimate'})
    _, outputs = publish(context)
    claim = context.claim_continuation('c')
    artifact = Artifact(output_name='final', kind=ESTIMATE, data=42, job_id=context.job_id,
                        plan_version=0, producer_continuation_id='c', dependency_ids=(outputs[0].artifact_id,))
    downstream, tasks = group(context, cid='downstream', tids=('child',))
    bad = replace(tasks[0], input_refs={'missing': 'missing'})
    context.stage_continuation(claim, artifacts=(artifact,), tasks=(bad,), continuations=(downstream,))
    invocation = run(context, claim, published_artifact_ids=(artifact.artifact_id,))
    assert context.finish_continuation(claim, invocation) is ReportDisposition.REJECTED
    assert artifact.artifact_id not in context.artifacts and 'child' not in context.tasks
    assert artifact.artifact_id in context.diagnostic_artifacts
    assert context.continuation_states['c'] is ContinuationState.BLOCKED


def test_conflicting_snapshot_redelivery_is_rejected_without_inspecting_payload():
    # Opaque backend payloads may not support equality or copying. Safe report
    # fields still detect a conflicting redelivery of the same result ID.
    class Opaque:
        def __eq__(self, other):
            raise AssertionError('opaque payload was compared')

        def __deepcopy__(self, memo):
            raise AssertionError('opaque payload was copied')

    context = job()
    for sid in ('s1', 's2'):
        context.register_snapshot(CalibrationSnapshot(snapshot_id=sid, backend_id='qpu', data={}))
    register(context, qpu=True)
    result, _ = publish(context, outputs={'value': Opaque()}, execution_calibration_snapshot_id='s1')
    assert context.accept_result(replace(result)) is ReportDisposition.DUPLICATE
    with pytest.raises(ValueError, match='conflicting result'):
        context.accept_result(replace(result, execution_calibration_snapshot_id='s2'))
    assert len(context.usage_entries) == 1


def test_invalidation_between_result_acceptance_and_publication_blocks_group():
    # Drift can arrive after execution is recorded but before artifacts exist;
    # the known execution snapshot must still invalidate the task and fan-in.
    context = job()
    context.register_snapshot(CalibrationSnapshot(snapshot_id='s', backend_id='qpu', data={}))
    register(context, qpu=True)
    result = report(context, execution_calibration_snapshot_id='s')
    context.accept_result(result)
    context.invalidate_snapshot('s', reason='drift')
    with pytest.raises(ValueError, match='cannot be published'):
        context.publish_task_artifacts('t', artifacts(context, result))
    assert context.continuation_states['c'] is ContinuationState.BLOCKED


def test_large_common_snapshot_group_invalidates_without_recursive_member_walk():
    # Sampling may create thousands of members; one failure invalidates the
    # entire group without exhausting Python's call stack.
    context = job()
    register(context, tids=tuple(f't{i}' for i in range(1100)), common=True)
    failure = report(context, 't0', status=TaskResultStatus.FAILED, error='execution failed', outputs={})
    context.accept_result(failure)
    assert not context.ready_tasks()
    assert context.continuation_states['c'] is ContinuationState.BLOCKED


@pytest.mark.parametrize('usage, expected_status', [(observed(8), JobStatus.FAILED), (estimated(3), JobStatus.COMPLETED)])
def test_finalization_distinguishes_observed_overrun_and_uncertain_budget(usage, expected_status):
    # Observed excess fails completion; estimates require an explicit policy
    # decision and are never silently reported as proven budget compliance.
    # Carry the completed member into a successor; its dropped peer reports
    # cost after the replacement handler has completed.
    context = job(constraints=Constraints(shot_budget=5))
    register(context, tids=('t', 'late-task'), qpu=True)
    _, outputs = publish(context, usage=ResourceUsage(shots=observed(0)))
    context.advance_plan()
    successor, tasks = group(context, cid='successor', tids=('t',), predecessor='c', qpu=True)
    context.supersede(successor, tasks=tasks)
    claim = context.claim_continuation('successor')
    context.finish_continuation(claim, run(context, claim))
    context.accept_result(report(context, 'late-task', usage=ResourceUsage(shots=usage)))
    if usage.status is MeasurementStatus.ESTIMATED:
        with pytest.raises(ValueError, match='uncertain'):
            context.finalize(outputs[0].artifact_id, fidelity_passed=True, reason='checker passed')
    outcome = context.finalize(outputs[0].artifact_id, fidelity_passed=True, reason='checker passed', allow_uncertain_budget=True)
    assert outcome.status is expected_status


@pytest.mark.parametrize('change', [
    {'job_id': 'foreign'}, {'application_id': 'foreign'},
    {'plan_version': 1}, {'continuation_id': 'foreign'},
])
def test_registration_rejects_foreign_ownership_and_associations(change):
    # Records from another job, application, plan, or continuation cannot
    # enter the registries or expose runnable work through the typed queues.
    context = job()
    continuation, tasks = group(context)
    with pytest.raises(ValueError):
        context.register(tasks=(replace(tasks[0], **change),), continuations=(continuation,))
    assert not context.tasks and not context.continuations and not context.ready_tasks()


def test_recorded_memory_overrun_cannot_be_erased_by_a_later_lower_sample():
    # Whole-job peaks are cumulative; a later lower telemetry value cannot
    # erase previously observed memory consumption or turn excess into compliance.
    context = job(constraints=Constraints(memory_budget_bytes=100))
    context.record_memory_peak(observed(120))
    context.record_memory_peak(observed(30))
    assessment = context.budget_assessments()['memory_budget_bytes']
    assert assessment.observed == 120 and assessment.state is BudgetState.EXCEEDED


def test_job_submission_metadata_is_detached_from_caller_state():
    # Submission metadata is JSON-validated and copied, so caller edits do
    # not silently change the job's stored identity/context.
    metadata = {'submission': {'source': 'test'}}
    context = job(metadata=metadata)
    metadata['submission']['source'] = 'changed'
    exposed = context.metadata
    exposed['submission']['source'] = 'changed again'
    assert context.metadata['submission']['source'] == 'test'
    assert context.created_at.utcoffset() is not None


def streaming_setup(context, *, common=True):
    # A construction continuation creates the QPU task an estimation
    # continuation has reserved, as in the streaming PEC example.
    estimate, _ = group(context, cid='est', tids=('q1',), common=common)
    build, build_tasks = group(context, cid='cons', tids=('build',))
    context.register(tasks=build_tasks, continuations=(build, estimate),
                     reservations=(TaskReservation(task_id='q1', creator_continuation_id='cons'),))
    publish(context, 'build')
    return context.claim_continuation('cons')


def test_creator_task_finishing_does_not_abandon_a_reservation():
    # Only continuation handlers create work, so a reservation stays pending
    # after the construction task succeeds, until its continuation has run.
    context = job()
    claim = streaming_setup(context)
    assert claim is not None
    assert context.continuation_states['est'] is ContinuationState.WAITING


def test_a_refresh_elsewhere_does_not_reject_work_created_by_an_active_branch():
    # Plan versions are job-wide; a plan advance for another branch must not
    # reject the task a still-active construction handler creates.
    context = job()
    claim = streaming_setup(context)
    context.advance_plan()
    task = replace(group(context, cid='est', tids=('q1',))[1][0], plan_version=0)
    context.stage_continuation(claim, tasks=(task,))
    assert context.finish_continuation(claim, run(context, claim)) is ReportDisposition.ACCEPTED
    assert context.task_states['q1'] is TaskState.QUEUED
    assert context.continuation_states['est'] is ContinuationState.WAITING


def test_work_from_an_ended_attempt_is_rejected():
    # Accepting any plan of the current attempt must not admit stale attempts.
    context = job()
    continuation, tasks = group(context, cid='old', tids=('o',))
    context.end_attempt(reason='retry')
    context.start_attempt()
    with pytest.raises(ValueError, match='current attempt'):
        context.register(tasks=tasks, continuations=(continuation,))


def test_several_kinds_of_evidence_for_one_backend_are_not_a_disagreement():
    # Provider properties and a measured readout calibration can both describe
    # one backend; executing under the planned properties snapshot is consistent.
    context = job()
    for sid in ('props1', 'readout1'):
        context.register_snapshot(CalibrationSnapshot(snapshot_id=sid, backend_id='qpu', data={}))
    register(context, common=True, qpu=True, snapshots=('props1', 'readout1'))
    publish(context, execution_calibration_snapshot_id='props1')
    assert context.claim_continuation('c') is not None


def test_execution_on_an_unplanned_snapshot_is_a_known_disagreement():
    # Planned against S1 but executed on S2: members can agree with each other
    # and still be inconsistent with the calibration their inputs assumed.
    context = job()
    for sid in ('s1', 's2'):
        context.register_snapshot(CalibrationSnapshot(snapshot_id=sid, backend_id='qpu', data={}))
    register(context, tids=('a', 'b'), common=True, qpu=True, snapshots=('s1',))
    for tid in ('a', 'b'):
        publish(context, tid, execution_calibration_snapshot_id='s2')
    assert context.claim_continuation('c') is None
    assert context.continuation_states['c'] is ContinuationState.BLOCKED


def test_classical_budget_is_within_when_all_applicable_usage_is_observed():
    # QPU tasks report no local CPU time and handlers declare no GPU use, so
    # neither counts as missing evidence for the classical budget.
    context = job(constraints=Constraints(classical_time_budget_s=100))
    register(context, qpu=True)
    context.dispatch('t', reservation=ResourceUsage(quantum_time_s=observed(1)), allow_uncertain=True)
    publish(context, usage=ResourceUsage(quantum_time_s=observed(1), shots=observed(10)))
    claim = context.claim_continuation('c', allow_uncertain=True)
    context.finish_continuation(claim, run(context, claim, usage=ResourceUsage(cpu_time_s=observed(2))))
    assessment = context.budget_assessments()['classical_time_budget_s']
    assert (assessment.state, assessment.observed, assessment.missing) == (BudgetState.WITHIN, 2, 0)


def test_unreported_cancellation_of_invalid_work_does_not_block_completion():
    # A superseded member's cancellation may never be reported; completion
    # proceeds while its reservation keeps the budget evidence uncertain.
    context = job()
    register(context, cid='g1', tids=('r1', 'r2'))
    context.dispatch('r2', allow_uncertain=True)
    publish(context, 'r1')
    context.advance_plan()
    replacement, tasks = group(context, cid='g2', tids=('r1', 'r3'), predecessor='g1',
                               expected={'final': 'estimate'})
    context.supersede(replacement, tasks=tasks)
    _, outputs = publish(context, 'r3')
    claim = context.claim_continuation('g2')
    final = Artifact(output_name='final', kind=ESTIMATE, data=1, job_id=context.job_id, plan_version=1,
                     producer_continuation_id='g2', artifact_id='final',
                     dependency_ids=tuple(a.artifact_id for group in claim.inputs.values() for a in group))
    context.stage_continuation(claim, artifacts=(final,))
    context.finish_continuation(claim, run(context, claim, published_artifact_ids=('final',)))
    outcome = context.finalize('final', fidelity_passed=True, reason='fidelity met')
    assert outcome.status is JobStatus.COMPLETED


def test_pending_reservation_can_be_carried_into_a_replacement():
    # A still-pending reserved member keeps its creator; the task created
    # later names the original continuation and reports to the replacement.
    context = job()
    claim = streaming_setup(context, common=False)
    context.advance_plan()
    replacement, _ = group(context, cid='est2', tids=('q1',), predecessor='est')
    context.supersede(replacement)
    task = replace(group(context, cid='est', tids=('q1',))[1][0], plan_version=0)
    context.stage_continuation(claim, tasks=(task,))
    assert context.finish_continuation(claim, run(context, claim)) is ReportDisposition.ACCEPTED
    publish(context, 'q1')
    assert context.claim_continuation('est2') is not None


def test_budget_overrun_is_named_in_the_outcome_reason():
    # Passing fidelity with an observed overrun fails, and the reason says why
    # rather than repeating the checker's verdict alone.
    context = job(constraints=Constraints(classical_time_budget_s=1))
    register(context, expected={'final': 'estimate'})
    _, outputs = publish(context, usage=ResourceUsage(cpu_time_s=observed(0)))
    claim = context.claim_continuation('c', allow_uncertain=True)
    final = Artifact(output_name='final', kind=ESTIMATE, data=1, job_id=context.job_id, plan_version=0,
                     producer_continuation_id='c', artifact_id='final',
                     dependency_ids=tuple(a.artifact_id for a in outputs))
    context.stage_continuation(claim, artifacts=(final,))
    context.finish_continuation(claim, run(context, claim, published_artifact_ids=('final',),
                                           usage=ResourceUsage(cpu_time_s=observed(5))))
    outcome = context.finalize('final', fidelity_passed=True, reason='fidelity met')
    assert outcome.status is JobStatus.FAILED
    assert 'budget exceeded: classical_time_budget_s' in outcome.reason


def test_superseding_a_creator_transfers_its_creation_obligation():
    # The replacement creator inherits the reserved task; if it finishes
    # without creating it, the waiting consumer is blocked, not left waiting.
    context = job()
    streaming_setup(context, common=False)
    context.advance_plan()
    replacement, _ = group(context, cid='cons2', tids=('build',), predecessor='cons')
    context.supersede(replacement)
    claim = context.claim_continuation('cons2')
    context.finish_continuation(claim, run(context, claim))
    assert context.continuation_states['est'] is ContinuationState.BLOCKED


def test_pending_memory_reservation_keeps_the_budget_uncertain():
    # An outstanding allocation below the historical peak adds nothing to the
    # projected peak, but the evidence is still unsettled.
    context = job(constraints=Constraints(memory_budget_bytes=1000))
    register(context, tids=('a', 'b'))
    context.dispatch('b', reservation=ResourceUsage(peak_memory_bytes=estimated(10)))
    publish(context, 'a', usage=ResourceUsage(peak_memory_bytes=observed(500)))
    context.record_memory_peak(observed(500))
    assert context.budget_assessments()['memory_budget_bytes'].state is BudgetState.UNCERTAIN


def test_qpu_reports_do_not_require_memory_evidence():
    # QPU tasks report no host or device memory, so their reports leave the
    # memory budget without missing evidence.
    context = job(constraints=Constraints(memory_budget_bytes=1000))
    register(context, qpu=True)
    context.dispatch('t', reservation=ResourceUsage(quantum_time_s=observed(1)))
    publish(context, usage=ResourceUsage(quantum_time_s=observed(1), shots=observed(10)))
    assessment = context.budget_assessments()['memory_budget_bytes']
    assert (assessment.state, assessment.missing) == (BudgetState.WITHIN, 0)


def test_classification_is_attached_before_work_without_changing_identity():
    # JobContext exists before classification (step 2); the classifier's output
    # replaces the application record while keeping its ID and constraints.
    context = job(constraints=Constraints(shot_budget=10))
    original = context.application
    context.set_classification(Classification(application_type='vqe', confidence=0.9))
    assert context.application.classification.application_type == 'vqe'
    assert context.application.application_id == original.application_id
    assert context.application.constraints is original.constraints
    register(context)
    with pytest.raises(ValueError, match='before work'):
        context.set_classification(Classification(application_type='qaoa'))


def completed_zne(context):
    # Three scaled circuits ran on s1 and the extrapolated result is published.
    context.register_snapshot(CalibrationSnapshot(snapshot_id='s1', backend_id='qpu', data={}))
    register(context, cid='zne', tids=('a', 'b', 'c'), common=True, qpu=True, snapshots=('s1',),
             expected={'final': 'estimate'})
    for tid in ('a', 'b', 'c'):
        publish(context, tid, execution_calibration_snapshot_id='s1')
    claim = context.claim_continuation('zne')
    final = Artifact(output_name='final', kind=ESTIMATE, data=1.0, job_id=context.job_id, plan_version=0,
                     producer_continuation_id='zne', artifact_id='final',
                     dependency_ids=tuple(a.artifact_id for g in claim.inputs.values() for a in g))
    context.stage_continuation(claim, artifacts=(final,))
    context.finish_continuation(claim, run(context, claim, published_artifact_ids=('final',)))


def test_expiry_keeps_work_that_ran_while_the_snapshot_was_current():
    # Routine recalibration after a consistent group finished does not
    # invalidate its result; only wrong evidence would.
    context = job()
    completed_zne(context)
    context.expire_snapshot('s1', reason='calibration expired')
    assert context.artifact_is_usable('final')
    assert context.finalize('final', fidelity_passed=True, reason='ok').status is JobStatus.COMPLETED


def test_wrong_evidence_still_invalidates_completed_work():
    context = job()
    completed_zne(context)
    context.invalidate_snapshot('s1', reason='readout calibration was wrong')
    assert not context.artifact_is_usable('final')


def test_expiry_of_a_queued_member_recomputes_its_common_snapshot_group():
    # ZNE case: a and b ran on s1, c is still queued when s1 expires. c must
    # be refreshed, so a and b are redone too and the group is blocked.
    context = job()
    context.register_snapshot(CalibrationSnapshot(snapshot_id='s1', backend_id='qpu', data={}))
    register(context, cid='zne', tids=('a', 'b', 'c'), common=True, qpu=True, snapshots=('s1',))
    for tid in ('a', 'b'):
        publish(context, tid, execution_calibration_snapshot_id='s1')
    context.expire_snapshot('s1', reason='calibration expired')
    assert context.continuation_states['zne'] is ContinuationState.BLOCKED
    assert context.ready_tasks() == ()
    assert not any(context.artifact_is_usable(a) for a in context.artifacts)


def test_expiry_leaves_dispatched_work_and_rejects_new_plans_against_the_snapshot():
    # Dispatched work is judged by its execution snapshot when it reports;
    # new work can no longer be planned against the expired snapshot.
    context = job()
    context.register_snapshot(CalibrationSnapshot(snapshot_id='s1', backend_id='qpu', data={}))
    register(context, qpu=True, snapshots=('s1',))
    context.dispatch('t', allow_uncertain=True)
    context.expire_snapshot('s1', reason='calibration expired')
    assert context.task_states['t'] is TaskState.DISPATCHED
    assert context.continuation_states['c'] is ContinuationState.WAITING
    with pytest.raises(ValueError, match='expired snapshot'):
        register(context, cid='later', tids=('later-t',), qpu=True, snapshots=('s1',))


def test_a_reservation_whose_creator_has_finished_cannot_be_carried():
    # The creator finished without creating q1, so the consumer is blocked;
    # carrying q1 into a replacement would wait forever with no deadline.
    context = job()
    claim = streaming_setup(context, common=False)
    context.finish_continuation(claim, run(context, claim))
    assert context.continuation_states['est'] is ContinuationState.BLOCKED
    context.advance_plan()
    replacement, _ = group(context, cid='est2', tids=('q1',), predecessor='est')
    with pytest.raises(ValueError, match='creator'):
        context.supersede(replacement)
    assert context.continuation_states['est'] is ContinuationState.BLOCKED


def noise_model(context):
    # A noise model learned against s1 on the 'qpu' backend.
    context.register_snapshot(CalibrationSnapshot(snapshot_id='s1', backend_id='qpu', data={}))
    register(context, cid='learn', tids=('nm',), snapshots=('s1',))
    _, outputs = publish(context, 'nm')
    return outputs[0].artifact_id


def using(context, cid, model, *, qpu):
    continuation, tasks = group(context, cid=cid, tids=(f'{cid}-t',), qpu=qpu)
    return continuation, tuple(replace(t, input_refs={'model': model}) for t in tasks)


def test_expiry_reaches_quantum_work_through_its_input_artifacts():
    # A QPU sampling task built on an s1 noise model depends on s1 even
    # without listing it; expiry invalidates it and rejects new such work.
    context = job()
    model = noise_model(context)
    continuation, tasks = using(context, 'sample', model, qpu=True)
    context.register(tasks=tasks, continuations=(continuation,))
    context.expire_snapshot('s1', reason='recalibrated')
    assert context.ready_tasks() == ()
    continuation, tasks = using(context, 'sample2', model, qpu=True)
    with pytest.raises(ValueError, match='expired snapshot'):
        context.register(tasks=tasks, continuations=(continuation,))


def test_classical_post_processing_of_expired_evidence_is_still_allowed():
    # Completed results from an expired snapshot can still be post-processed.
    context = job()
    model = noise_model(context)
    context.expire_snapshot('s1', reason='recalibrated')
    continuation, tasks = using(context, 'estimate', model, qpu=False)
    context.register(tasks=tasks, continuations=(continuation,))
    assert len(context.ready_tasks()) == 1


def test_a_success_reported_while_blocked_can_be_carried_and_used():
    # b succeeds after its sibling failed; its outputs stay publishable so the
    # replacement that carries b can become ready.
    context = job()
    register(context, tids=('a', 'b'))
    context.accept_result(report(context, 'a', status=TaskResultStatus.FAILED, error='boom', outputs={}))
    assert context.continuation_states['c'] is ContinuationState.BLOCKED
    publish(context, 'b')
    assert context.ready_tasks() == ()
    context.advance_plan()
    replacement, tasks = group(context, cid='c2', tids=('b', 'a2'), predecessor='c')
    context.supersede(replacement, tasks=tasks)
    publish(context, 'a2')
    assert context.claim_continuation('c2') is not None


def test_a_superseded_continuation_cannot_be_named_as_a_creator():
    context = job()
    register(context, cid='cons', tids=('build',))
    context.advance_plan()
    replacement, _ = group(context, cid='cons2', tids=('build', 'q9'), predecessor='cons')
    with pytest.raises(ValueError, match='superseded continuation cannot create'):
        context.supersede(replacement, reservations=(
            TaskReservation(task_id='q9', creator_continuation_id='cons'),))


def test_only_the_creator_can_register_a_reserved_task():
    # Another caller cannot take a reserved ID; the creator's own finish works.
    context = job()
    claim = streaming_setup(context, common=False)
    q1 = group(context, cid='est', tids=('q1',))[1][0]
    with pytest.raises(ValueError, match='reserved for creation by cons'):
        context.register(tasks=(q1,))
    context.stage_continuation(claim, tasks=(q1,))
    assert context.finish_continuation(claim, run(context, claim)) is ReportDisposition.ACCEPTED
    assert context.task_states['q1'] is TaskState.QUEUED


def test_a_late_result_on_invalidated_evidence_is_invalidated_even_while_blocked():
    # a ran on s1, which was invalidated while its continuation was blocked;
    # it must not be carried into a replacement that could never use it.
    context = job()
    context.register_snapshot(CalibrationSnapshot(snapshot_id='s1', backend_id='qpu', data={}))
    register(context, tids=('a', 'b'), qpu=True)
    context.accept_result(report(context, 'b', status=TaskResultStatus.FAILED, error='x', outputs={}))
    context.invalidate_snapshot('s1', reason='readout calibration was wrong')
    result = report(context, 'a', execution_calibration_snapshot_id='s1')
    assert context.accept_result(result) is ReportDisposition.DISCARDED
    context.advance_plan()
    replacement, tasks = group(context, cid='c2', tids=('a', 'b2'), qpu=True, predecessor='c')
    with pytest.raises(ValueError, match='cannot carry invalid tasks'):
        context.supersede(replacement, tasks=tasks)


def test_a_creator_can_fulfil_a_reservation_for_a_blocked_consumer():
    # est is blocked by a failed sibling; the creator's task for est is queued
    # but not dispatched, and its other consumer is unaffected.
    context = job()
    est, est_tasks = group(context, cid='est', tids=('q1', 'x'))
    other, _ = group(context, cid='other', tids=('q2',))
    cons, build = group(context, cid='cons', tids=('build',))
    context.register(tasks=build + tuple(t for t in est_tasks if t.task_id == 'x'),
                     continuations=(cons, est, other),
                     reservations=(TaskReservation(task_id='q1', creator_continuation_id='cons'),
                                   TaskReservation(task_id='q2', creator_continuation_id='cons')))
    publish(context, 'build')
    claim = context.claim_continuation('cons')
    context.accept_result(report(context, 'x', status=TaskResultStatus.FAILED, error='boom', outputs={}))
    q1 = group(context, cid='est', tids=('q1',))[1][0]
    q2 = group(context, cid='other', tids=('q2',))[1][0]
    context.stage_continuation(claim, tasks=(q1, q2))
    assert context.finish_continuation(claim, run(context, claim)) is ReportDisposition.ACCEPTED
    assert context.continuation_states['other'] is ContinuationState.WAITING
    assert {t.task_id for t in context.ready_tasks()} == {'q2'}


def test_a_reservation_dropped_by_supersession_does_not_fail_its_creator():
    context = job()
    claim = streaming_setup(context, common=False)
    context.advance_plan()
    replacement, tasks = group(context, cid='est2', tids=('q1-new',), predecessor='est')
    context.supersede(replacement, tasks=tasks)
    q1 = replace(group(context, cid='est', tids=('q1',))[1][0], plan_version=0)
    context.stage_continuation(claim, tasks=(q1,))
    assert context.finish_continuation(claim, run(context, claim)) is ReportDisposition.ACCEPTED
    assert 'q1' not in context.tasks


def test_termination_keeps_completed_common_snapshot_peers_usable():
    # Cancelling the job stops b, but a's completed artifact and the result
    # derived from it stay usable and consistent.
    context = job()
    register(context, cid='zne', tids=('a', 'b'), common=True)
    _, (a_out,) = publish(context, 'a')
    continuation, tasks = group(context, cid='post', tids=('u',))
    context.register(tasks=(replace(tasks[0], input_refs={'a': a_out.artifact_id}),),
                     continuations=(continuation,))
    _, (u_out,) = publish(context, 'u')
    context.terminate(JobStatus.CANCELLED, reason='user cancelled')
    assert context.artifact_is_usable(a_out.artifact_id) and context.artifact_is_usable(u_out.artifact_id)
    assert context.task_states['b'] is TaskState.CANCELLED


def staged_final(context, *, candidate=True, **kwargs):
    # Stage an inline final artifact for 'c', optionally submitting it as the candidate.
    publish(context)
    claim = context.claim_continuation('c')
    final = Artifact(output_name='final', kind=ESTIMATE, data=1, job_id=context.job_id, plan_version=0,
                     producer_continuation_id='c', artifact_id='final',
                     dependency_ids=(claim.inputs['t'][0].artifact_id,))
    context.stage_continuation(claim, artifacts=(final,),
                               candidate_artifact_id='final' if candidate else None, **kwargs)
    return claim


def test_candidate_is_announced_only_when_its_run_is_accepted():
    # Submitting a candidate does not complete the job; the runtime learns of it
    # through an event once the stage commits, and a failed run never announces it.
    for status, error in ((TaskResultStatus.SUCCEEDED, None), (TaskResultStatus.FAILED, 'handler raised')):
        context = job()
        register(context, expected={'final': 'estimate'})
        claim = staged_final(context)
        assert context.staged_artifact_ids(claim) == ('final',)
        context.drain_events()
        context.finish_continuation(claim, run(context, claim, status=status, error=error,
                                               published_artifact_ids=('final',)))
        announced = [e for e in context.drain_events() if e.kind == 'candidate_submitted']
        assert [(e.subject_id, e.reason) for e in announced] == ([('final', 'c')] if error is None else [])
        assert context.status is JobStatus.ACTIVE
        with pytest.raises(ValueError, match='already finished'):
            context.staged_artifact_ids(claim)


def test_candidate_must_be_one_staged_artifact():
    # A candidate names this handler's own output, and a stage holds at most one.
    context = job()
    register(context, expected={'final': 'estimate'})
    publish(context)
    claim = context.claim_continuation('c')
    with pytest.raises(ValueError, match='staged by this continuation'):
        context.stage_continuation(claim, candidate_artifact_id='elsewhere')
    final = Artifact(output_name='final', kind=ESTIMATE, data=1, job_id=context.job_id, plan_version=0,
                     producer_continuation_id='c', artifact_id='final',
                     dependency_ids=(claim.inputs['t'][0].artifact_id,))
    context.stage_continuation(claim, artifacts=(final,), candidate_artifact_id='final')
    with pytest.raises(ValueError, match='at most one candidate'):
        context.stage_continuation(claim, candidate_artifact_id='final')


def test_finalize_without_verdict_means_no_threshold_was_requested():
    # None completes a job only when no fidelity target exists, and the outcome
    # keeps None rather than claiming that fidelity was measured.
    context = job()
    register(context, expected={'final': 'estimate'})
    claim = staged_final(context)
    context.finish_continuation(claim, run(context, claim, published_artifact_ids=('final',)))
    outcome = context.finalize('final', fidelity_passed=None, reason='no fidelity threshold requested')
    assert (outcome.status, outcome.fidelity_passed, outcome.candidate_artifact_id) == (
        JobStatus.COMPLETED, None, 'final')

    targeted = job(constraints=Constraints(fidelity_target=0.9))
    register(targeted, expected={'final': 'estimate'})
    claim = staged_final(targeted)
    targeted.finish_continuation(claim, run(targeted, claim, published_artifact_ids=('final',)))
    with pytest.raises(ValueError, match='requires a fidelity verdict'):
        targeted.finalize('final', fidelity_passed=None, reason='unchecked')
    with pytest.raises(TypeError, match='bool or None'):
        targeted.finalize('final', fidelity_passed=1, reason='not a verdict')
    assert targeted.status is JobStatus.ACTIVE


def test_budget_refusals_are_distinguishable_from_undispatchable_tasks():
    # The Planner must tell a budget refusal (job infeasible) apart from a task
    # that simply stopped being dispatchable; both remain ValueErrors.
    context = job(constraints=Constraints(shot_budget=5))
    register(context, qpu=True)
    with pytest.raises(BudgetAdmissionError, match='shot_budget'):
        context.dispatch('t', reservation=ResourceUsage(shots=estimated(10)))
    assert context.task_states['t'] is TaskState.QUEUED
    context.terminate(JobStatus.CANCELLED, reason='stop')
    with pytest.raises(ValueError) as error:
        context.dispatch('t')
    assert not isinstance(error.value, BudgetAdmissionError)


def test_stall_means_no_live_work_recovery_or_candidate():
    # The runtime ends a stalled job itself, so anything that can still move
    # the job forward must keep it from counting as stalled.
    for candidate in (False, True):
        context = job()
        assert context.is_stalled()  # Nothing registered yet.
        register(context, expected={'final': 'estimate'})
        assert not context.is_stalled()
        context.dispatch('t')
        assert not context.is_stalled()
        claim = staged_final(context, candidate=candidate)
        assert not context.is_stalled()
        context.finish_continuation(claim, run(context, claim, published_artifact_ids=('final',)))
        assert context.is_stalled() is not candidate

    blocked = job()
    register(blocked)
    publish(blocked)
    claim = blocked.claim_continuation('c')
    blocked.finish_continuation(claim, run(blocked, claim, status=TaskResultStatus.FAILED, error='raised'))
    assert not blocked.is_stalled()  # A recovery decision is pending.
    blocked.terminate(JobStatus.FAILED, reason='no recovery')
    assert not blocked.is_stalled()
