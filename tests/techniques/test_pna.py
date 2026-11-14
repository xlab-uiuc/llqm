"""PNA: exact propagation reference, tier allocation, and both pipeline variants."""


import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, SparsePauliOp, Statevector

from llqm.applications.workloads import mirror_application
from llqm.backends.ibm.aer import AerAdapter
from llqm.backends.local import LocalAdapter
from llqm.core import Hints, JobStatus
from llqm.frontends.qiskit import QiskitFrontend
from llqm.master import LLQMMaster
from llqm.techniques import noise as noise_module
from llqm.techniques.pna import PNA, compact_observable, partition_tiers, pna_prepare, pna_propagate

PROPAGATION = dict(max_err_terms=10_000, max_obs_terms=10_000, search_step=4, atol=1e-12, num_processes=1,
                   batch_size=1, num_terms_to_measure=None, tier_fractions=(), base_precision=0.03,
                   match_uniform_variance=True, max_precision_ratio=8.0, shots=1000)


def program():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.4, 1)
    qc.cx(1, 2)
    qc.sx(2)
    qc.cx(0, 2)
    return qc


def test_mitigating_observable_recovers_the_ideal_value_exactly():
    observable = SparsePauliOp(["IZZ", "XXX", "ZII"], [0.5, 0.3, 0.2])
    assert abs(Statevector(program()).expectation_value(observable).real) > 0.1
    out = pna_prepare(program(), (observable,), parameters={}, target=None, optimization_level=0,
                      seed_transpiler=None, initial_layout=None, twirling=None, measured_qubits="all",
                      fallback_1q_error=2e-3, fallback_2q_error=3e-2)
    model = out["noise_model"]
    (entry,) = pna_propagate(out["problem"], model, **PROPAGATION)["mitigating"]
    # Independent reference: the density matrix of the noisy circuit the model describes.
    noisy = DensityMatrix(model.to_noisy_circuit())
    ideal = Statevector(program()).expectation_value(observable).real
    assert abs(noisy.expectation_value(observable).real - ideal) > 0.01
    assert noisy.expectation_value(entry["measured"]).real == pytest.approx(ideal, abs=1e-6)
    assert entry["truncated_one_norm"] == 0.0 and entry["outside_measured_one_norm"] == 0.0


def test_tier_precisions_follow_the_legacy_rule():
    op = SparsePauliOp(["ZI", "IZ", "XX", "YY", "ZZ"], [1.0, 0.8, 0.1, 0.05, 0.02])
    tiers = partition_tiers(op, [0.7, 0.2], 0.05)
    norms = np.array([np.abs(t.coeffs).sum() for t, _ in tiers])
    eps = np.array([e for _, e in tiers])
    # Matching the uniform variance: sum (lambda_t eps_t)^2 == sum lambda_t^2 * base^2 (no clipping here).
    assert np.sum((norms * eps) ** 2) == pytest.approx(np.sum(norms ** 2) * 0.05 ** 2)
    assert sum(len(t) for t, _ in tiers) == 5 and eps[0] < eps[-1]
    assert partition_tiers(op, [], 0.05) == [(op, None)]


def test_compact_observable_drops_terms_outside_the_measured_qubits():
    compact, dropped = compact_observable(SparsePauliOp(["IIZ", "ZII", "IXZ"], [1.0, 0.5, 0.25]), [0, 1])
    assert dropped == 0.5 and compact == SparsePauliOp(["IZ", "XZ"], [1.0, 0.25])


def test_options():
    with pytest.raises(ValueError, match="variant"):
        PNA({"variant": "middle"})
    with pytest.raises(ValueError, match="pre variant"):
        PNA({"variant": "post", "precision_tier_fractions": [0.5]})
    assert PNA({"batch_size": 4}).configuration["approximate_propagation"] is True


def application():
    base = QiskitFrontend().convert(program(), hints=Hints(techniques=("pna",), backends=("dev",)))
    return mirror_application(base)


def run(**options):
    with LLQMMaster(backends=[LocalAdapter(), AerAdapter(backend_id="dev", device="fake_manila")]) as master:
        return master.run(application(), timeout=600, technique_options={"shots": 8000, "seed": 2, **options})


@pytest.mark.aer
@pytest.mark.parametrize("options", [{"variant": "pre"}, {"variant": "post"},
                                     {"variant": "pre", "precision_tier_fractions": [0.9]}])
def test_pna_variants_mitigate_the_mirror_circuit(options):
    job = run(**options)
    assert job.status is JobStatus.COMPLETED, job.outcome.reason
    data = job.artifacts[job.outcome.candidate_artifact_id].data
    # Gate noise is absorbed; readout error is not part of the model, so the result stays below 1.
    assert abs(data["values"][0] - 1) < abs(data["raw_values"][0] - 1) - 3 * data["std_errors"][0]
    qpu = [r for r in job.results.values() if r.backend_id == "dev"]
    assert data["shots"] == sum(r.usage.shots.value for r in qpu) and data["num_qpu_tasks"] == len(qpu)
    (evidence,) = data["mitigating"]
    if options["variant"] == "post":
        assert "uncovered_one_norm_fraction" in evidence and evidence["num_bases"] >= 1
        # Post measures only the original observable's bases: the same job count as unmitigated.
        assert len(qpu) == 1
    stages = {t.stage for t in job.tasks.values()}
    assert {"pna_prepare", "pna_propagate", "pna_execute"} <= stages


@pytest.mark.aer
def test_unrepresentable_overhead_is_infeasible(monkeypatch):
    monkeypatch.setattr(noise_module, "MAX_LOG_FLOAT", 1e-3)
    job = run()
    assert job.status is JobStatus.INFEASIBLE and "not representable" in job.outcome.reason
    assert not [t for t in job.tasks.values() if t.stage == "pna_propagate"]


def test_tiers_keep_one_shot_per_randomization():
    observable = SparsePauliOp(["IZZ", "XXX", "ZII"], [0.5, 0.3, 0.2])
    out = pna_prepare(program(), (observable,), parameters={}, target=None, optimization_level=0,
                      seed_transpiler=None, initial_layout=None, twirling=None, measured_qubits="all",
                      fallback_1q_error=2e-3, fallback_2q_error=3e-2)
    settings = {**PROPAGATION, "tier_fractions": (0.9,), "base_precision": 1 / 32, "shots": 1024}
    (entry,) = pna_propagate(out["problem"], out["noise_model"], **settings, min_shots_per_basis=32)["mitigating"]
    assert min(per_basis for _, _, per_basis, _ in entry["tiers"]) >= 32


def test_identity_only_observables_are_rejected():
    from llqm.backends.base import BackendDescription, QISKIT_SAMPLER
    from llqm.techniques.base import circuit_problems

    app = QiskitFrontend().convert(program(), observables=["III"])
    backend = BackendDescription(backend_id="b", provider="p", task_types=(QISKIT_SAMPLER,), num_qubits=5)
    assert any("only identity terms" in p for p in circuit_problems(app, backend, layout=None, seeded=False,
                                                                     needs_observables=True))
