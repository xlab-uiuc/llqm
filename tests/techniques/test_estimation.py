"""Measurement plans and sampling-based estimation against exact references."""

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator

from llqm.techniques.estimation import (
    derive_seed,
    estimate,
    measure_in_basis,
    measurement_plan,
    prepare_measured_circuits,
    split_shots,
)


def circuit():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(0.7, 2)
    qc.cx(1, 2)
    qc.rx(0.3, 0)
    return qc


OBSERVABLES = (SparsePauliOp("ZZI"), SparsePauliOp(["XXX", "IYZ", "III"], [0.5, 0.3, 0.2]),
               SparsePauliOp(["XIY", "ZII"], [1.0, -0.4]))


def test_plan_groups_qubitwise_commuting_terms_and_covers_everything():
    plan = measurement_plan(OBSERVABLES)
    assert plan.num_qubits == 3 and plan.uncovered_one_norm == (0.0, 0.0, 0.0)
    for op, assignment in zip(OBSERVABLES, plan.assignment, strict=False):
        for label, basis_index in zip(op.paulis.to_labels(), assignment, strict=False):
            if set(label) == {"I"}:
                assert basis_index == -1
                continue
            basis = plan.bases[basis_index]
            assert all(p in ("I", b) for p, b in zip(label, basis, strict=False))


def test_explicit_bases_report_uncovered_terms():
    plan = measurement_plan((SparsePauliOp(["ZZ", "XX"], [1.0, 0.25]),), bases=("ZZ",))
    assert plan.bases == ("ZZ",) and plan.uncovered_one_norm == (0.25,)



def test_estimates_match_exact_values_on_a_permuted_layout():
    # Logical qubits sit on physical qubits 3, 0, 4 of a 5-qubit register; the
    # observables stay in logical order and the measurement map undoes the layout.
    plan = measurement_plan(OBSERVABLES)
    out = prepare_measured_circuits(circuit(), plan, parameters={}, target=None, optimization_level=0,
                                    seed_transpiler=None)
    prepared = out["prepared"]
    simulator = AerSimulator(seed_simulator=7)
    counts = [[simulator.run(c, shots=40_000).result().get_counts() for c in prepared.circuits[0]]]
    result = estimate(OBSERVABLES, plan, counts)
    exact = [Statevector(circuit()).expectation_value(op).real for op in OBSERVABLES]
    for value, error, ref in zip(result.values, result.std_errors, exact, strict=False):
        assert 0 < error < 0.01
        assert abs(value - ref) < 5 * error + 1e-9
    assert result.shots == 40_000 * plan.num_bases

    layout = [3, 0, 4]
    compiled = transpile(circuit(), basis_gates=["cx", "rz", "sx", "x", "h", "ry", "rx", "sdg"],
                         coupling_map=[[i, j] for i in range(5) for j in range(5) if i != j],
                         initial_layout=layout, optimization_level=0)
    out = prepare_measured_circuits(circuit(), plan, parameters={}, target=None, optimization_level=0,
                                    seed_transpiler=None, compiled=compiled)
    assert list(out["prepared"].layout) == layout
    counts = [[simulator.run(c, shots=40_000).result().get_counts() for c in out["prepared"].circuits[0]]]
    permuted = estimate(OBSERVABLES, plan, counts)
    for value, error, ref in zip(permuted.values, permuted.std_errors, exact, strict=False):
        assert abs(value - ref) < 5 * error + 1e-9


def test_exact_distribution_gives_exact_value():
    # Feeding counts proportional to the exact distribution recovers the exact value.
    qc = QuantumCircuit(2)
    qc.ry(1.1, 0)
    qc.cx(0, 1)
    op = SparsePauliOp(["ZZ", "ZI", "XX"], [1.0, 0.5, 0.25])
    plan = measurement_plan((op,))
    counts = []
    for basis in plan.bases:
        measured = measure_in_basis(qc, basis, [0, 1])
        probs = Statevector(measured.remove_final_measurements(inplace=False)).probabilities_dict()
        counts.append({k: int(round(v * 10**6)) for k, v in probs.items() if v > 1e-12})
    result = estimate((op,), plan, [counts])
    assert result.values[0] == pytest.approx(Statevector(qc).expectation_value(op).real, abs=1e-5)


def test_shot_split_and_seed_derivation():
    assert split_shots(10, 3) == [4, 3, 3] and sum(split_shots(4097, 8)) == 4097
    with pytest.raises(ValueError):
        split_shots(2, 3)
    assert derive_seed(None, 1) is None
    assert derive_seed(5, 1, 2) == derive_seed(5, 1, 2) != derive_seed(5, 2, 1)


def test_imaginary_coefficients_are_rejected():
    with pytest.raises(ValueError, match="real coefficients"):
        measurement_plan((SparsePauliOp(["XY"], [1j]),))
