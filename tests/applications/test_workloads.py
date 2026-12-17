"""Workload generators, explicit mirroring, and exact references."""

from pathlib import Path

import pytest
from qiskit.quantum_info import Statevector

from llqm.applications.workloads import (
    average_z_observable,
    exact_expectation_values,
    mirror_application,
    qasm_benchmark,
    trotter_circuit,
    with_exact_references,
)

ROOT = Path(__file__).resolve().parents[2]
VQE_N4 = ROOT / "qem_profiler" / "experiments" / "vqe_n4.qasm"


def test_qasm_benchmark_is_not_mirrored_implicitly():
    app = qasm_benchmark(VQE_N4)
    assert app.program.num_qubits == 4 and "preparation" not in app.metadata
    assert app.observables == (average_z_observable(4),)
    assert app.ideal_expectation_values == ()
    assert qasm_benchmark(VQE_N4, observable=None).observables == ()


def test_mirror_has_exact_identity_reference_and_provenance():
    app = qasm_benchmark(VQE_N4)
    mirrored = mirror_application(app)
    assert mirrored.application_id != app.application_id
    assert app.program.size() == 89 and "barrier" not in app.program.count_ops()
    assert mirrored.ideal_expectation_values == (1.0,) and mirrored.ideal_bitstring == "0000"
    assert mirrored.metadata["preparation"]["transform"] == "mirror"
    assert mirrored.metadata["preparation"]["source_application_id"] == app.application_id
    assert mirrored.metadata["reference"]["source"] == "mirror_identity"
    probabilities = Statevector(mirrored.program).probabilities_dict()
    assert probabilities["0000"] == pytest.approx(1.0)
    assert exact_expectation_values(mirrored.program, mirrored.observables) == pytest.approx((1.0,))


def test_trotter_matches_the_legacy_structure():
    circuit = trotter_circuit(4, steps=2)
    # Per step: 4 rx, then bonds (0,1),(2,3) and (1,2), each Sdg on both qubits and a CZ.
    assert circuit.count_ops() == {"rx": 8, "sdg": 12, "cz": 6}
    with pytest.raises(ValueError):
        trotter_circuit(1)


def test_exact_references_record_their_source():
    app = with_exact_references(qasm_benchmark(VQE_N4))
    expected = Statevector(app.program).expectation_value(app.observables[0]).real
    assert app.ideal_expectation_values == pytest.approx((expected,))
    assert app.metadata["reference"]["source"] == "statevector"
