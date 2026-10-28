"""Execution reports, raw payload ownership, and independent usage evidence."""

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.core import ContinuationRun, ResourceUsage, TaskResult, TaskResultStatus, TaskTiming


def observed(value) -> Measurement:
    return Measurement(value=value, status=MeasurementStatus.OBSERVED)


def make_result(**kwargs) -> TaskResult:
    return TaskResult(**{
        "task_id": "task-1", "job_id": "job-1", "plan_version": 0,
        "status": TaskResultStatus.SUCCEEDED, "backend_id": "worker-1", **kwargs,
    })


def test_minimal_success_preserves_correlations_without_inventing_telemetry():
    # A successful report identifies its execution but does not imply zero
    # usage, known timing, or execution-time calibration evidence.
    result = make_result()
    assert (result.task_id, result.job_id, result.plan_version) == ("task-1", "job-1", 0)
    assert result.outputs == {}
    assert result.error is result.execution_calibration_snapshot_id is None
    assert result.timing == TaskTiming()
    assert result.usage == ResourceUsage()
    assert result.usage.shots.status is MeasurementStatus.UNAVAILABLE


def test_mixed_usage_evidence_and_separate_timings_are_preserved():
    # Queue delays, wall time, and resource consumption describe different
    # quantities; every measurement retains its own observed/estimated status.
    # LLQM's own queue wait stays observed when the backend's wait is unknown.
    result = make_result(
        timing=TaskTiming(llqm_queue_wait_s=observed(90), execution_time_s=observed(5)),
        usage=ResourceUsage(
            quantum_time_s=Measurement(value=1.5, status=MeasurementStatus.ESTIMATED),
            shots=observed(1000), cpu_time_s=observed(8), peak_memory_bytes=observed(4096),
        ), execution_calibration_snapshot_id="snapshot-executed",
    )
    assert result.timing.llqm_queue_wait_s.value == 90
    assert result.timing.backend_queue_wait_s.status is MeasurementStatus.UNAVAILABLE
    assert result.timing.execution_time_s.value == 5
    assert result.usage.cpu_time_s.value == 8
    assert result.usage.quantum_time_s.status is MeasurementStatus.ESTIMATED
    assert result.usage.shots.status is MeasurementStatus.OBSERVED
    assert result.usage.gpu_time_s.value is None
    assert result.execution_calibration_snapshot_id == "snapshot-executed"


@pytest.mark.parametrize("status, error", [
    (TaskResultStatus.FAILED, "provider failed after partial execution"),
    (TaskResultStatus.CANCELLED, None),
])
def test_non_successful_work_keeps_consumed_usage_and_partial_outputs(status, error):
    # Failure or cancellation does not undo resource consumption; partial raw
    # outputs remain available without changing the unsuccessful status.
    result = make_result(status=status, error=error, outputs={"partial": [1]},
                         usage=ResourceUsage(shots=observed(7)))
    assert result.status is status
    assert result.usage.shots.value == 7
    assert result.outputs == {"partial": [1]}


@pytest.mark.parametrize("status, error", [
    (TaskResultStatus.FAILED, "submission rejected"),
    (TaskResultStatus.CANCELLED, "cancelled before dispatch"),
])
def test_pre_dispatch_outcomes_do_not_require_an_execution_backend(status, error):
    # Work can terminate before placement; unknown placement and consumption
    # must not be replaced by the task's intended backend or guessed zeros.
    result = make_result(status=status, error=error, backend_id=None)
    assert result.backend_id is None
    assert result.usage.quantum_time_s.value is None


def test_raw_payloads_are_not_copied_inspected_or_compared():
    # Results may contain SDK objects or large arrays whose copying, boolean
    # conversion, or equality would be unsafe or expensive.
    class Payload:
        def __bool__(self):
            raise AssertionError("Payload truth-tested")

        def __deepcopy__(self, memo):
            raise AssertionError("Payload copied")

        def __eq__(self, other):
            raise AssertionError("Payload compared")

    payload = Payload()
    first, second = (make_result(outputs={"raw": payload}) for _ in range(2))
    assert first.outputs["raw"] is second.outputs["raw"] is payload
    assert first != second


def test_outputs_and_metadata_detach_caller_containers():
    # Output values retain identity while their enclosing dictionary is copied;
    # JSON metadata is detached recursively to preserve recorded evidence.
    payload = []
    outputs, metadata = {"raw": payload, "empty": None}, {"source": {"tags": ["provider"]}}
    result = make_result(outputs=outputs, metadata=metadata)
    outputs.clear()
    metadata["source"]["tags"].clear()
    assert result.outputs["raw"] is payload
    assert "empty" in result.outputs and result.outputs["empty"] is None
    assert result.metadata == {"source": {"tags": ["provider"]}}


def test_execution_boundaries_do_not_invent_duration_measurements():
    # Absolute timestamps are retained separately from adapter-reported wall
    # time; the constructor does not turn their difference into observed usage.
    timing = TaskTiming(started_at=datetime(2020, 1, 1, tzinfo=UTC),
                        finished_at=datetime(2020, 1, 2, tzinfo=UTC))
    assert timing.execution_time_s == Measurement()
    assert timing.llqm_queue_wait_s == timing.backend_queue_wait_s == Measurement()


def test_execution_boundaries_use_chronological_order_across_dst():
    # A clock rollback reverses local wall-time ordering; compare execution
    # boundaries in UTC so valid intervals pass and reversed intervals fail.
    zone = ZoneInfo("America/Chicago")
    early = datetime(2026, 11, 1, 1, 30, fold=0, tzinfo=zone)
    late = datetime(2026, 11, 1, 1, 10, fold=1, tzinfo=zone)
    assert TaskTiming(started_at=early, finished_at=late).finished_at is late
    with pytest.raises(ValueError, match="finished_at"):
        TaskTiming(started_at=late, finished_at=early)


@pytest.mark.parametrize("field", [
    "quantum_time_s", "cpu_time_s", "gpu_time_s", "shots", "peak_memory_bytes", "peak_gpu_memory_bytes",
])
def test_usage_fields_keep_explicit_zero_and_reject_negative_values(field):
    # Each accounting field accepts a real observed zero without treating it
    # as missing, and rejects negative consumption in either evidence class.
    usage = ResourceUsage(**{field: observed(0)})
    assert getattr(usage, field).value == 0
    assert getattr(usage, field).status is MeasurementStatus.OBSERVED
    with pytest.raises(ValueError, match=field):
        ResourceUsage(**{field: Measurement(value=-1, status=MeasurementStatus.ESTIMATED)})


@pytest.mark.parametrize("field", ["shots", "peak_memory_bytes", "peak_gpu_memory_bytes"])
def test_discrete_usage_requires_integers_even_for_estimates(field):
    # Shot counts and byte counts retain integer units; fractional values
    # must be resolved by the producer rather than silently rounded here.
    with pytest.raises(TypeError, match=field):
        ResourceUsage(**{field: Measurement(value=1.5, status=MeasurementStatus.ESTIMATED)})


@pytest.mark.parametrize("kwargs, error, field", [
    ({"llqm_queue_wait_s": 1}, TypeError, "llqm_queue_wait_s"),
    ({"backend_queue_wait_s": observed(-1)}, ValueError, "backend_queue_wait_s"),
    ({"execution_time_s": observed(-1)}, ValueError, "execution_time_s"),
    ({"started_at": datetime(2020, 1, 1)}, ValueError, "started_at"),
    ({"finished_at": "2020-01-01"}, TypeError, "finished_at"),
])
def test_invalid_timing_evidence_is_rejected(kwargs, error, field):
    # Timing requires labelled nonnegative durations and timezone-aware
    # timestamps; ambiguous or unlabelled inputs cannot become observations.
    with pytest.raises(error, match=field):
        TaskTiming(**kwargs)


def test_unlabelled_usage_is_rejected():
    # A number alone cannot tell budget accounting whether it is an estimate
    # or an observation, so ResourceUsage requires a Measurement record.
    with pytest.raises(TypeError, match="shots"):
        ResourceUsage(shots=10)


@pytest.mark.parametrize("kwargs, error, field", [
    ({"task_id": ""}, ValueError, "task_id"),
    ({"job_id": None}, TypeError, "job_id"),
    ({"result_id": " "}, ValueError, "result_id"),
    ({"plan_version": -1}, ValueError, "plan_version"),
    ({"status": "succeeded"}, TypeError, "status"),
    ({"backend_id": None}, ValueError, "backend_id"),
    ({"error": "failed"}, ValueError, "error"),
    ({"status": TaskResultStatus.FAILED}, ValueError, "error"),
    ({"status": TaskResultStatus.CANCELLED, "backend_id": None,
      "execution_calibration_snapshot_id": "s"}, ValueError, "backend_id"),
    ({"execution_calibration_snapshot_id": ""}, ValueError, "execution_calibration_snapshot_id"),
    ({"timing": {}}, TypeError, "timing"),
    ({"usage": {}}, TypeError, "usage"),
    ({"outputs": []}, TypeError, "outputs"),
    ({"outputs": {"": 1}}, ValueError, "output name"),
    ({"created_at": datetime(2020, 1, 1)}, ValueError, "created_at"),
    ({"metadata": {"invalid": object()}}, TypeError, "metadata"),
])
def test_result_rejects_invalid_correlations_and_inconsistent_outcomes(kwargs, error, field):
    # Local validation catches malformed reports and contradictory status data;
    # matching an actual Task/backend/snapshot remains JobContext's responsibility.
    with pytest.raises(error, match=field):
        make_result(**kwargs)


@pytest.mark.parametrize("record, field", [
    (make_result(), "status"), (TaskTiming(), "execution_time_s"), (ResourceUsage(), "shots"),
])
def test_records_prevent_field_reassignment(record, field):
    # Once published, report fields cannot be reassigned; nested raw payloads
    # and JSON contents remain read-only by convention.
    with pytest.raises(FrozenInstanceError):
        setattr(record, field, None)


def make_run(**kwargs) -> ContinuationRun:
    return ContinuationRun(**{
        "continuation_id": "estimate-1", "job_id": "job-1", "plan_version": 0,
        "status": TaskResultStatus.SUCCEEDED, **kwargs,
    })


def test_continuation_run_records_inline_work_and_published_artifacts():
    # Inline handler compute is accounted like task work: its CPU time and the
    # delay before invocation are kept, and published artifacts are listed.
    published = ["estimate-artifact"]
    run = make_run(
        published_artifact_ids=published,
        timing=TaskTiming(llqm_queue_wait_s=observed(0.2), execution_time_s=observed(3)),
        usage=ResourceUsage(cpu_time_s=observed(2.5)),
    )
    published.clear()

    assert run.published_artifact_ids == ("estimate-artifact",)
    assert run.usage.cpu_time_s.value == 2.5
    assert run.timing.execution_time_s.value == 3
    assert run.run_id != make_run().run_id
    with pytest.raises(FrozenInstanceError):
        run.status = TaskResultStatus.FAILED


def test_failed_handler_is_recorded_with_its_consumed_usage():
    # A handler that raises still consumed classical time and must fail visibly.
    run = make_run(status=TaskResultStatus.FAILED, error="ValueError: fit diverged",
                   usage=ResourceUsage(cpu_time_s=observed(1)))
    assert run.status is TaskResultStatus.FAILED
    assert run.usage.cpu_time_s.value == 1


@pytest.mark.parametrize("kwargs, error, field", [
    ({"continuation_id": ""}, ValueError, "continuation_id"),
    ({"job_id": None}, TypeError, "job_id"),
    ({"run_id": " "}, ValueError, "run_id"),
    ({"plan_version": -1}, ValueError, "plan_version"),
    ({"status": "failed"}, TypeError, "status"),
    ({"error": "boom"}, ValueError, "error"),
    ({"status": TaskResultStatus.FAILED}, ValueError, "error"),
    ({"published_artifact_ids": ["a", "a"]}, ValueError, "published_artifact_ids"),
    ({"timing": {}}, TypeError, "timing"),
    ({"timing": TaskTiming(backend_queue_wait_s=observed(1))}, ValueError, "backend_queue_wait_s"),
    ({"usage": {}}, TypeError, "usage"),
    ({"usage": ResourceUsage(quantum_time_s=observed(1))}, ValueError, "quantum_time_s"),
    ({"usage": ResourceUsage(shots=observed(10))}, ValueError, "shots"),
    ({"created_at": datetime(2020, 1, 1)}, ValueError, "created_at"),
    ({"metadata": {"invalid": object()}}, TypeError, "metadata"),
])
def test_continuation_run_rejects_invalid_or_impossible_reports(kwargs, error, field):
    # Same outcome rules as task results; a handler never waits at a backend
    # or executes on a QPU, so those measurements must stay unavailable.
    with pytest.raises(error, match=field):
        make_run(**kwargs)
