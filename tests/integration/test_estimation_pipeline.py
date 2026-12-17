"""Observable estimation through the LLQM pipeline on noiseless and fake-device Aer."""

from dataclasses import replace

import pytest
from qiskit import QuantumCircuit

from llqm.applications.workloads import with_exact_references
from llqm.backends.ibm.aer import AerAdapter
from llqm.backends.local import LocalAdapter
from llqm.common.measurement import MeasurementStatus
from llqm.core import Constraints, Hints, JobStatus
from llqm.frontends.openqasm import OpenQASMFrontend
from llqm.frontends.qiskit import QiskitFrontend
from llqm.master import LLQMMaster

pytestmark = pytest.mark.aer
TIMEOUT = 120
OBSERVABLES = ["ZZI", {"XXX": 0.5, "IYZ": 0.3, "III": 0.2}, {"XIY": 1.0, "ZII": -0.4}]
QASM = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
h q[0];
cx q[0],q[1];
ry(0.7) q[2];
cx q[1],q[2];
rx(0.3) q[0];
"""


def circuit():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(0.7, 2)
    qc.cx(1, 2)
    qc.rx(0.3, 0)
    return qc


@pytest.fixture(scope="module")
def runtime():
    backends = [LocalAdapter(), AerAdapter(), AerAdapter(backend_id="manila", device="fake_manila")]
    with LLQMMaster(backends=backends) as master:
        yield master


def app(backend="aer", source=None, **constraints):
    hints = Hints(techniques=("unmitigated",), backends=(backend,))
    if source is None:
        application = QiskitFrontend().convert(circuit(), observables=OBSERVABLES, hints=hints,
                                               constraints=Constraints(**constraints))
    else:
        application = OpenQASMFrontend().convert(source, observables=OBSERVABLES, hints=hints,
                                                 constraints=Constraints(**constraints))
    return with_exact_references(application)


def final(job):
    assert job.status is JobStatus.COMPLETED, job.outcome.reason
    return job.artifacts[job.outcome.candidate_artifact_id]


def test_qiskit_and_openqasm_inputs_estimate_the_exact_values(runtime):
    for application in (app(), app(source=QASM)):
        job = runtime.run(application, technique_options={"shots": 20_000, "seed": 4}, timeout=TIMEOUT)
        data = final(job).data
        for value, error, ref in zip(data["values"], data["std_errors"], application.ideal_expectation_values, strict=False):
            assert abs(value - ref) < 5 * error + 1e-9
        # Every basis circuit is its own QPU task, and all of its shots are counted.
        qpu = [t for t in job.tasks.values() if t.task_type.resource == "qpu"]
        assert len(qpu) == data["num_bases"] and data["shots"] == 20_000 * len(qpu)
        observed = sum(r.usage.shots.value for r in job.results.values()
                       if r.usage.shots.status is MeasurementStatus.OBSERVED)
        assert observed == data["shots"]


def test_shot_budget_counts_every_measurement_basis(runtime):
    application = app(shot_budget=50_000)
    job = runtime.run(application, technique_options={"shots": 20_000}, timeout=TIMEOUT)
    assert job.status is JobStatus.INFEASIBLE and "exceeding shot_budget=50000" in job.outcome.reason
    job = runtime.run(app(shot_budget=80_000), technique_options={"shots": 20_000}, timeout=TIMEOUT)
    assert job.budget_assessments()["shot_budget"].observed == 80_000


def test_fake_device_layout_snapshot_and_reproducibility(runtime):
    options = {"shots": 4000, "seed": 9, "initial_layout": [4, 2, 3], "optimization_level": 1}
    first = runtime.run(app("manila"), technique_options=options, timeout=TIMEOUT)
    second = runtime.run(app("manila"), technique_options=options, timeout=TIMEOUT)
    assert final(first).data["values"] == final(second).data["values"]
    assert final(first).layout["initial_layout"] == [4, 2, 3]
    (snapshot,) = first.snapshots.values()
    assert snapshot.metadata["device"] == "fake_manila" and snapshot.captured_at is not None
    for task in first.tasks.values():
        # The placement task inherits its calibration through its input layouts instead.
        expected = () if task.stage == "placement_selection" else (snapshot.snapshot_id,)
        assert task.calibration_snapshot_ids == expected
    for result in first.results.values():
        if result.backend_id == "manila":
            assert result.execution_calibration_snapshot_id == snapshot.snapshot_id
    # Noise lowers the GHZ-like correlations relative to the exact values.
    exact = app("manila").ideal_expectation_values
    assert abs(final(first).data["values"][0]) < abs(exact[0])


def test_twirling_conserves_the_shots_of_each_basis(runtime):
    options = {"shots": 1001, "seed": 2, "twirling": {"num_twirls": 4}}
    job = runtime.run(app("manila"), technique_options=options, timeout=TIMEOUT)
    data = final(job).data
    assert data["num_randomizations"] == 4 and data["shots"] == 1001 * data["num_bases"]
    by_basis = {}
    for task in job.tasks.values():
        if task.task_type.resource == "qpu":
            by_basis.setdefault(task.layout["basis_index"], []).append(task.operation.shots)
    assert all(sorted(shots) == [250, 250, 250, 251] for shots in by_basis.values())


def test_unsupported_requests_are_rejected(runtime):
    job = runtime.run(app(), technique_options={"initial_layout": [0, 1]}, timeout=TIMEOUT)
    assert job.status is JobStatus.INFEASIBLE and "initial_layout lists 2 qubits" in job.outcome.reason
    sampling = QiskitFrontend().convert(circuit(), hints=Hints(techniques=("unmitigated",), backends=("aer",)))
    job = runtime.run(sampling, technique_options={"twirling": {"num_twirls": 2}}, timeout=TIMEOUT)
    assert job.status is JobStatus.INFEASIBLE and "twirling applies to observable estimation" in job.outcome.reason
    with pytest.raises(ValueError, match="unknown fake device"):
        AerAdapter(device="fake_unknown")


def test_fidelity_target_is_assessed_against_the_mirror_reference(runtime):
    from llqm.applications.workloads import mirror_application

    base = QiskitFrontend().convert(circuit(), hints=Hints(techniques=("unmitigated",), backends=("manila",)))
    for target, status in ((0.5, JobStatus.COMPLETED), (0.9999, JobStatus.FAILED)):
        mirrored = mirror_application(replace(base, constraints=Constraints(fidelity_target=target)))
        job = runtime.run(mirrored, technique_options={"shots": 4000, "seed": 1}, timeout=TIMEOUT)
        assert job.status is status
        assessment = job.outcome.fidelity_assessment
        assert assessment["metric"] == "reference_agreement"
        assert assessment["reference_source"] == "mirror_identity"
        (entry,) = assessment["per_observable"]
        assert entry["score"] == pytest.approx(max(0.0, 1 - abs(entry["value"] - 1.0)))
        assert job.outcome.candidate_artifact_id is not None  # Kept even when the target fails.
    # Without a reference, a target is rejected before any work.
    job = runtime.run(replace(app(), constraints=Constraints(fidelity_target=0.5),
                              ideal_expectation_values=()), timeout=TIMEOUT)
    assert job.status is JobStatus.INFEASIBLE and "no independent reference" in job.outcome.reason
