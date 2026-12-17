"""Pauli twirling keeps the computation on the |0...0> input."""

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector

from llqm.backends.ibm.aer import fake_device
from llqm.techniques.twirling import twirl


def reduced(circuit, qubits):
    index = {q: i for i, q in enumerate(qubits)}
    out = QuantumCircuit(len(qubits), global_phase=circuit.global_phase)
    for inst in circuit.data:
        if inst.operation.name != "barrier":
            out.append(inst.operation, [index[circuit.find_bit(q).index] for q in inst.qubits])
    return out


def test_randomizations_prepare_the_same_state_and_are_seeded():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.3, 2)
    qc.cx(0, 2)
    compiled = transpile(qc, backend=fake_device("fake_manila"), optimization_level=1, seed_transpiler=1)
    active = sorted({compiled.find_bit(q).index for inst in compiled.data for q in inst.qubits})
    ideal = Statevector(reduced(compiled, active))
    circuits, description = twirl(compiled, num_twirls=4, seed=7)
    assert description["num_twirls"] == 4 and description["seed"] == 7 and not description["untwirled"]
    for circuit in circuits:
        # samplomatic draws angles in single precision, so states agree to about 1e-8.
        overlap = abs(Statevector(reduced(circuit, active)).inner(ideal))
        assert overlap == pytest.approx(1.0, abs=1e-6)
    again, _ = twirl(compiled, num_twirls=4, seed=7)
    assert [c == d for c, d in zip(circuits, again, strict=False)] == [True] * 4
    with pytest.raises(ValueError):
        twirl(compiled, num_twirls=0)
