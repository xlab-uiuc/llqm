"""ZNE: folding semantics, extrapolation weights, pipelining, and failure paths."""

from dataclasses import replace
from pathlib import Path

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from llqm.applications.workloads import mirror_application, qasm_benchmark
from llqm.backends.ibm.aer import AerAdapter
from llqm.backends.local import LocalAdapter
from llqm.core import Constraints, Hints, JobContext, JobStatus, TaskState
from llqm.master import LLQMMaster
from llqm.techniques.estimation import measurement_plan
from llqm.techniques.zne import ZNE, extrapolate, fold_and_prepare

ROOT = Path(__file__).resolve().parents[2]
VQE_N4 = ROOT / "qem_profiler" / "experiments" / "vqe_n4.qasm"


def test_linear_and_richardson_weights_propagate_errors():
    value, error = extrapolate("linear", [1, 3], [0.8, 0.6], [0.01, 0.02])
    assert value == pytest.approx(0.9) and error == pytest.approx(((1.5 * 0.01) ** 2 + (0.5 * 0.02) ** 2) ** 0.5)
    # Richardson through three exact points of a quadratic recovers its intercept.
    value, error = extrapolate("richardson", [1, 2, 3], [1 - 0.1 + 0.01, 1 - 0.2 + 0.04, 1 - 0.3 + 0.09],
                               [0.0, 0.0, 0.0])
    assert value == pytest.approx(1.0) and error == pytest.approx(0.0)
    assert extrapolate("exponential", [1, 3, 5], [0.9, 0.5, 0.3], [0.01] * 3)[1] is None
    with pytest.raises(ValueError):
        extrapolate("cubic", [1, 3], [1, 1], [0, 0])


def test_folding_scales_gates_and_preserves_the_unitary():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.4, 1)
    qc.cx(1, 0)
    plan = measurement_plan((SparsePauliOp("ZZ"),))
    ideal = Statevector(qc)
    for method, scale in (("global", 3.0), ("global", 5.0), ("random", 3.0)):
        prepared = fold_and_prepare(qc, plan, method=method, scale_factor=scale, fold_seed=4, parameters={},
                                    target=None, initial_layout=None, seed_transpiler=None)["prepared"]
        assert prepared.description["achieved_two_qubit_scale"] == pytest.approx(scale)
        assert Statevector(prepared.compiled).equiv(ideal)
    again = fold_and_prepare(qc, plan, method="random", scale_factor=3.0, fold_seed=4, parameters={},
                             target=None, initial_layout=None, seed_transpiler=None)["prepared"]
    assert again.compiled == prepared.compiled


def test_options_are_validated():
    with pytest.raises(ValueError, match="at least two distinct"):
        ZNE({"scale_factors": [1]})
    with pytest.raises(ValueError, match="folding_methods"):
        ZNE({"folding_methods": ["left"]})
    with pytest.raises(ValueError, match="mode"):
        ZNE({"mode": "eager"})
    assert ZNE({"scale_factors": [3, 5]})._circuits()[0] == ("none", 1.0, 0)


def mirrored(**constraints):
    app = mirror_application(qasm_benchmark(VQE_N4, hints=Hints(techniques=("zne",), backends=("dev",))))
    return replace(app, constraints=Constraints(**constraints))


@pytest.fixture
def device():
    return AerAdapter(backend_id="dev", device="fake_manila")


@pytest.mark.aer
def test_zne_reduces_the_mirror_error_and_records_every_extrapolation(device):
    with LLQMMaster(backends=[LocalAdapter(), device]) as master:
        job = master.run(mirrored(), timeout=300, technique_options={
            "shots": 8000, "seed": 3, "folding_methods": ["global", "random"], "num_trials": 2,
            "extrapolators": ["linear", "richardson", "exponential"]})
    assert job.status is JobStatus.COMPLETED, job.outcome.reason
    data = job.artifacts[job.outcome.candidate_artifact_id].data
    assert data["primary"] == "global/linear" and set(data["extrapolations"]) | set(data["failed_extrapolations"]) == {
        f"{m}/{e}" for m in ("global", "random") for e in ("linear", "richardson", "exponential")}
    # The mitigated value is the primary one, not whichever lies closest to the ideal 1.
    assert data["values"] == data["extrapolations"]["global/linear"]["values"]
    assert abs(data["values"][0] - 1) < abs(data["raw_values"][0] - 1)
    curve = data["curves"]["global"]["values"][0]
    assert curve[0] > curve[1] > curve[2]  # Noise grows with the scale factor.
    qpu = [t for t in job.tasks.values() if t.task_type.resource == "qpu"]
    assert len(qpu) == 9 and data["shots"] == 9 * 8000
    assert sum(r.usage.shots.value for r in job.results.values() if r.usage.shots.value) == 9 * 8000


def stepped(device, mode):
    """Run fold tasks one at a time, returning the job after the first fold's continuation."""
    master = LLQMMaster(backends=[LocalAdapter(max_concurrency=1), device])
    job = JobContext(mirrored())
    master.publish_viable_backends(job)
    assert master.preprocessor.start(job, technique_options={"shots": 100, "seed": 1, "mode": mode})
    for _ in ("layout_selection", "placement_selection", "qem_selection"):  # The decisions run one CPU task each first.
        assert master.planner.dispatch_ready() == 1
        assert master.postprocessor.process_next(60)
    assert master.planner.dispatch_ready() == 1
    assert master.postprocessor.process_next(60)
    return master, job


@pytest.mark.aer
def test_pipelined_mode_executes_before_every_fold_finishes(device):
    master, job = stepped(device, "pipelined")
    folds = [t for t in job.tasks.values() if t.stage == "zne_fold"]
    qpu = [t for t in job.tasks.values() if t.task_type.resource == "qpu"]
    assert len(qpu) == 1 and sum(job.task_states[t.task_id] is TaskState.QUEUED for t in folds) == 2
    master.shutdown()
    master, job = stepped(device, "barrier")
    assert not [t for t in job.tasks.values() if t.task_type.resource == "qpu"]
    master.shutdown()


class FailingScale(AerAdapter):
    """Fails the execution of scale factor 5."""

    def _execute(self, task, inputs):
        if task.configuration.get("scale_factor") == 5.0:
            raise RuntimeError("scale 5 lost")
        return super()._execute(task, inputs)


@pytest.mark.aer
def test_failure_budget_and_cancellation_never_produce_partial_extrapolation(device):
    with LLQMMaster(backends=[LocalAdapter(), FailingScale(backend_id="dev", device="fake_manila")]) as master:
        job = master.run(mirrored(), technique_options={"shots": 200}, timeout=300)
    assert job.status is JobStatus.FAILED and "scale 5 lost" in job.outcome.reason
    assert job.outcome.candidate_artifact_id is None
    assert not [a for a in job.artifacts.values() if a.kind == "expectation_values"]

    with LLQMMaster(backends=[LocalAdapter(), device]) as master:
        job = master.run(mirrored(shot_budget=599), technique_options={"shots": 200}, timeout=60)
        assert job.status is JobStatus.INFEASIBLE and "requests 600 shots" in job.outcome.reason
        job = master.submit(mirrored(), technique_options={"shots": 200})
        job.terminate(JobStatus.CANCELLED, reason="user cancelled")
        master.job_changed(job)
        assert master.wait(job, 60).status is JobStatus.CANCELLED
        assert job.outcome.candidate_artifact_id is None
