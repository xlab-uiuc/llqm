"""Layout and configuration decisions, and calibration drift recovery, on fake-device Aer."""

from dataclasses import replace

import pytest
from qiskit import QuantumCircuit

from llqm.applications.workloads import mirror_application
from llqm.backends.ibm.aer import AerAdapter
from llqm.backends.local import LocalAdapter
from llqm.core import Constraints, Hints, JobStatus
from llqm.frontends.qiskit import QiskitFrontend
from llqm.master import LLQMMaster
from llqm.profiler.models import build_configuration_model, calibration_key, circuit_fingerprint

pytestmark = pytest.mark.aer


def mirrored(layouts=(), target=0.0):
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    base = QiskitFrontend().convert(qc, hints=Hints(techniques=("unmitigated",), backends=("dev",), layouts=layouts))
    return replace(mirror_application(base), constraints=Constraints(fidelity_target=target))


def device():
    return AerAdapter(backend_id="dev", device="fake_guadalupe")


def test_layout_decision_task_selects_and_is_accounted():
    with LLQMMaster(backends=[LocalAdapter(), device()]) as master:
        job = master.run(mirrored(("esp_best",)), technique_options={"shots": 1000, "seed": 1}, timeout=300,
                         layout_options={"optimization_level": 1, "max_candidates": 4})
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        (decision_task,) = [t for t in job.tasks.values() if t.stage == "layout_selection"]
        decision = next(a for a in job.artifacts.values() if a.kind == "layout_decision").data
        final = job.artifacts[job.outcome.candidate_artifact_id]
        assert final.layout["initial_layout"] == decision["selected"]["layout"]
        # The decision's cost is the job's: its task result and observation exist.
        assert any(r.task_id == decision_task.task_id for r in job.results.values())
        assert any(o["stage"] == "layout_selection" for o in master.profiler.observations(job_id=job.job_id))
        none = master.run(mirrored(("esp_best",)), timeout=300, layout_options={"max_log10_gamma": 1e-9})
        assert none.status is JobStatus.INFEASIBLE and "no acceptable layout" in none.outcome.reason
        unknown = master.run(mirrored(("random",)), timeout=60)
        assert "unknown layout strategy" in unknown.outcome.reason


def test_configuration_model_selects_only_on_a_matching_basis():
    adapter = device()
    app = mirrored()
    with LLQMMaster(backends=[LocalAdapter(), adapter]) as master:
        runs = []
        for shots in (200, 2000):
            for seed in (1, 2):
                options = {"shots": shots, "initial_layout": [0, 1, 2]}
                runs.append((options, master.run(app, technique_options={**options, "seed": seed}, timeout=300)))
        basis = {"circuit_sha256": circuit_fingerprint(app.program), "backend_id": "dev", "technique": "unmitigated",
                 "implementation": "llqm.unmitigated_sampling", "layout": None,
                 "calibration": calibration_key(adapter.calibration_snapshot())}
        model = build_configuration_model(basis, runs)
        assert {row["repetitions"] for row in model.rows} == {2}
        job = master.run(app, timeout=300, configuration_model=model)
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        (decision,) = master.preprocessor.decisions.get(job.job_id, [{}]) or [{}]
        assert decision["configuration"]["selected"] in ([r["options"] for r in model.rows])
        other = replace(model, basis={**basis, "layout": [5, 6, 7]})
        mismatch = master.run(app, timeout=60, configuration_model=other)
        assert mismatch.status is JobStatus.INFEASIBLE and "basis does not match" in mismatch.outcome.reason


def step_until_qpu_ready(master, job):
    assert master.planner.dispatch_ready() == 1
    assert master.postprocessor.process_next(60)
    master.job_changed(job)


def test_recalibration_before_dispatch_refreshes_the_attempt():
    adapter = device()
    master = LLQMMaster(backends=[LocalAdapter(), adapter]).start()
    master._stop_planning.set()  # Step the Planner by hand.
    master.task_queues.notify()
    job = master.submit(mirrored(), technique_options={"shots": 500, "seed": 3})
    step_until_qpu_ready(master, job)
    old = adapter.calibration_snapshot()
    new = adapter.recalibrate(error_scale=1.5)
    master.planner.dispatch_ready()  # The gate expires the old calibration instead of dispatching.
    assert master.drift_gate.expirations and master.drift_gate.expirations[0]["snapshot_id"] == old.snapshot_id
    master.job_changed(job)
    assert job.attempt_id == 1 and job.status is JobStatus.ACTIVE
    while job.status is JobStatus.ACTIVE:
        master.planner.dispatch_ready()
        master.postprocessor.process_next(1)
    assert job.status is JobStatus.COMPLETED, job.outcome.reason
    final = job.artifacts[job.outcome.candidate_artifact_id]
    assert new.snapshot_id in final.calibration_snapshot_ids and old.snapshot_id not in final.calibration_snapshot_ids
    # The discarded first preparation still counts toward the job's usage.
    prepares = [t for t in job.tasks.values() if t.stage == "prepare_measurement_circuits"]
    assert len(prepares) == 2 and all(any(r.task_id == t.task_id for r in job.results.values()) for t in prepares)
    master.shutdown()


class RecalibratesDuringExecution(AerAdapter):
    """Recalibrates once, between dispatch and execution of the first QPU task."""

    def _execute(self, task, inputs):
        if not getattr(self, "_done", False):
            self._done = True
            self.recalibrate(error_scale=1.2)
        return super()._execute(task, inputs)


def test_disagreement_after_execution_refreshes_then_succeeds_and_refreshes_are_bounded():
    adapter = RecalibratesDuringExecution(backend_id="dev", device="fake_guadalupe")
    with LLQMMaster(backends=[LocalAdapter(), adapter]) as master:
        job = master.run(mirrored(), technique_options={"shots": 500, "seed": 3}, timeout=300)
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        assert job.attempts[0].status is JobStatus.FAILED and "calibration" in job.attempts[0].reason
    adapter = RecalibratesDuringExecution(backend_id="dev", device="fake_guadalupe")
    with LLQMMaster(backends=[LocalAdapter(), adapter], max_refreshes=0) as master:
        job = master.run(mirrored(), technique_options={"shots": 500, "seed": 3}, timeout=300)
        assert job.status is JobStatus.FAILED and "calibration disagreement" in job.outcome.reason


def test_stale_calibration_without_a_newer_one_is_infeasible():
    from llqm.orchestration.drift import DriftGate

    # fake_guadalupe's calibration is years old, so an age limit expires it with nothing newer to use.
    with LLQMMaster(backends=[LocalAdapter(), device()], drift_gate=DriftGate(max_age_s=3600)) as master:
        job = master.run(mirrored(), technique_options={"shots": 200}, timeout=120)
    assert job.status is JobStatus.INFEASIBLE and "reports no newer calibration" in job.outcome.reason
