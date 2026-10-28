"""Artifact provenance, calibration evidence, and payload ownership contracts."""

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from llqm.core import Artifact, CalibrationSnapshot


def make_artifact(**kwargs) -> Artifact:
    return Artifact(**{
        "kind": "noise_model", "data": object(), "job_id": "job-1",
        "producer_task_ids": ["task-1"], "plan_version": 0, **kwargs,
    })


def test_minimal_artifact_records_provenance_without_inventing_backend_evidence():
    # A classical output still has production provenance, but need not have
    # a backend, layout, calibration snapshot, or upstream artifact.
    artifact = make_artifact()

    assert artifact.producer_task_ids == ("task-1",)
    assert artifact.producer_continuation_id is None
    assert artifact.dependency_ids == artifact.calibration_snapshot_ids == ()
    assert artifact.backend_id is None
    assert artifact.layout == artifact.configuration == artifact.metadata == {}
    assert artifact.created_at.utcoffset() == timedelta(0)


def test_inline_continuation_output_names_the_continuation_as_producer():
    # An estimate computed inline by a handler is attributed to that
    # continuation; contributing tasks are reached through its input artifacts.
    artifact = make_artifact(
        kind="estimate", producer_task_ids=[], producer_continuation_id="estimate-1",
        dependency_ids=["counts-1", "counts-2"],
    )

    assert artifact.producer_continuation_id == "estimate-1"
    assert artifact.producer_task_ids == ()
    assert artifact.dependency_ids == ("counts-1", "counts-2")


def test_artifact_payload_may_be_none_but_snapshot_data_may_not():
    # Payload semantics belong to the producing algorithm, so None is a valid
    # artifact payload; a calibration snapshot without data records nothing.
    assert make_artifact(data=None).data is None
    with pytest.raises(ValueError, match="data"):
        CalibrationSnapshot(backend_id="qpu", data=None)


def test_payloads_are_not_inspected_copied_or_compared():
    # SDK payloads may prohibit truth tests, copying, and elementwise equality.
    # Records retain their identity and use record identity for equality.
    class Payload:
        def __bool__(self):
            raise AssertionError("Payload truth-tested")

        def __deepcopy__(self, memo):
            raise AssertionError("Payload copied")

        def __eq__(self, other):
            raise AssertionError("Payload compared")

    payload = Payload()
    snapshot = CalibrationSnapshot(backend_id="qpu", data=payload)
    first, second = make_artifact(data=payload), make_artifact(data=payload)

    assert first.data is snapshot.data is payload
    assert first != second
    assert snapshot != CalibrationSnapshot(backend_id="qpu", data=payload)


def test_input_containers_are_detached():
    # Caller edits must not alter recorded provenance or JSON descriptions,
    # including the snapshot IDs a fan-in output depends on.
    metadata = {"source": {"tags": ["measured"]}}
    snapshot = CalibrationSnapshot(backend_id="qpu", data=object(), metadata=metadata)
    producers, dependencies = ["task-1", "task-2"], ["layout-1"]
    snapshot_ids = [snapshot.snapshot_id]
    layout, configuration = {"physical_qubits": [3, 7]}, {"fit": {"order": 2}}
    artifact = make_artifact(
        producer_task_ids=producers, dependency_ids=dependencies,
        calibration_snapshot_ids=snapshot_ids, layout=layout,
        configuration=configuration, metadata=metadata,
    )
    producers.clear()
    dependencies.clear()
    snapshot_ids.clear()
    layout["physical_qubits"].clear()
    configuration["fit"]["order"] = 4
    metadata["source"]["tags"].clear()

    assert artifact.producer_task_ids == ("task-1", "task-2")
    assert artifact.dependency_ids == ("layout-1",)
    assert artifact.calibration_snapshot_ids == (snapshot.snapshot_id,)
    assert artifact.layout == {"physical_qubits": [3, 7]}
    assert artifact.configuration == {"fit": {"order": 2}}
    assert artifact.metadata == snapshot.metadata == {"source": {"tags": ["measured"]}}


def test_records_receive_distinct_ids():
    # Downstream tasks, dependencies, and drift checks refer to these records
    # only by ID, so every new record needs its own identity.
    assert make_artifact().artifact_id != make_artifact().artifact_id
    first, second = (CalibrationSnapshot(backend_id="qpu", data={}) for _ in range(2))
    assert first.snapshot_id != second.snapshot_id


@pytest.mark.parametrize("record", [
    make_artifact(), CalibrationSnapshot(backend_id="qpu", data={}),
])
def test_records_prevent_field_reassignment(record):
    # Shallow freezing protects field bindings; nested contents remain
    # read-only by convention, matching Application's ownership contract.
    with pytest.raises(FrozenInstanceError):
        record.data = None


def test_snapshot_preserves_old_calibration_and_unknown_freshness():
    # Recording an old calibration must not reset its source timestamp or
    # imply freshness; already-expired snapshots remain valid historical data.
    captured = datetime(2020, 1, 1, tzinfo=UTC)
    snapshot = CalibrationSnapshot(
        backend_id="qpu", data={}, captured_at=captured,
        valid_until=captured + timedelta(hours=1),
    )
    unknown = CalibrationSnapshot(backend_id="qpu", data={})

    assert snapshot.captured_at == captured
    assert snapshot.valid_until < snapshot.created_at
    assert unknown.captured_at is unknown.valid_until is None


# Clocks fall back in Chicago at 02:00 CDT on 2026-11-01, so 01:00-02:00
# occurs twice: fold=0 is CDT (UTC-5) and fold=1 is CST (UTC-6).
CHICAGO = ZoneInfo("America/Chicago")
FIRST_0130 = datetime(2026, 11, 1, 1, 30, fold=0, tzinfo=CHICAGO)   # 06:30 UTC
SECOND_0110 = datetime(2026, 11, 1, 1, 10, fold=1, tzinfo=CHICAGO)  # 07:10 UTC


def test_snapshot_interval_uses_chronological_order_across_dst():
    # Same-zone datetimes compare by local wall time in Python; the validity
    # bound must be checked in UTC, where 01:10 CST follows 01:30 CDT.
    snapshot = CalibrationSnapshot(
        backend_id="qpu", data={}, captured_at=FIRST_0130, valid_until=SECOND_0110,
    )
    assert snapshot.valid_until is SECOND_0110
    with pytest.raises(ValueError, match="valid_until"):
        CalibrationSnapshot(
            backend_id="qpu", data={}, captured_at=SECOND_0110, valid_until=FIRST_0130,
        )


@pytest.mark.parametrize("kwargs, error, field", [
    ({"artifact_id": " "}, ValueError, "artifact_id"),
    ({"kind": ""}, ValueError, "kind"),
    ({"job_id": None}, TypeError, "job_id"),
    ({"producer_task_ids": []}, ValueError, "producer_task_ids"),
    ({"producer_task_ids": "task"}, TypeError, "producer_task_ids"),
    ({"producer_continuation_id": "c"}, ValueError, "exactly one producer"),
    ({"producer_task_ids": [], "producer_continuation_id": ""},
     ValueError, "producer_continuation_id"),
    ({"dependency_ids": ["a", "a"]}, ValueError, "dependency_ids"),
    ({"artifact_id": "self", "dependency_ids": ["self"]}, ValueError, "dependency_ids"),
    ({"calibration_snapshot_ids": ["s", "s"]}, ValueError, "calibration_snapshot_ids"),
    ({"plan_version": -1}, ValueError, "plan_version"),
    ({"created_at": datetime(2020, 1, 1)}, ValueError, "created_at"),
    ({"backend_id": ""}, ValueError, "backend_id"),
    ({"layout": {"qubits": {1, 2}}}, TypeError, "layout"),
    ({"configuration": {"scale": float("nan")}}, ValueError, "configuration"),
    ({"metadata": []}, TypeError, "metadata"),
])
def test_artifact_rejects_invalid_records(kwargs, error, field):
    # Validate local provenance and schema invariants without resolving a job
    # graph or interpreting the algorithm-specific payload.
    with pytest.raises(error, match=field):
        make_artifact(**kwargs)


@pytest.mark.parametrize("kwargs, error, field", [
    ({"snapshot_id": ""}, ValueError, "snapshot_id"),
    ({"backend_id": None}, TypeError, "backend_id"),
    ({"created_at": "2020-01-01"}, TypeError, "created_at"),
    ({"captured_at": datetime(2020, 1, 1)}, ValueError, "captured_at"),
    ({"valid_until": datetime(2020, 1, 1)}, ValueError, "valid_until"),
    ({"captured_at": datetime(2020, 1, 2, tzinfo=UTC),
      "valid_until": datetime(2020, 1, 1, tzinfo=UTC)}, ValueError, "valid_until"),
    ({"metadata": {"raw": object()}}, TypeError, "metadata"),
])
def test_snapshot_rejects_invalid_records(kwargs, error, field):
    # Calibration evidence requires a backend and comparable timestamps; an
    # explicit validity bound cannot precede the calibration it describes.
    with pytest.raises(error, match=field):
        CalibrationSnapshot(**{"backend_id": "qpu", "data": {}, **kwargs})
