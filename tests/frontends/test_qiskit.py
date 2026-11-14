"""Qiskit inputs and the frontend registry."""

from pathlib import Path

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from llqm.core import Hints
from llqm.frontends.qiskit import QiskitFrontend
from llqm.frontends.registry import FrontendRegistry

ROOT = Path(__file__).resolve().parents[2]
VQE_N4 = ROOT / "qem_profiler" / "experiments" / "vqe_n4.qasm"


def bell():
    circuit = QuantumCircuit(2, name="bell")
    circuit.h(0)
    circuit.cx(0, 1)
    return circuit


def test_circuit_is_copied_and_observables_are_converted():
    circuit = bell()
    app = QiskitFrontend().convert(circuit, observables=["ZZ", {"XX": 0.5, "II": 0.5}],
                                   hints=Hints(techniques=("unmitigated",)))
    circuit.x(0)  # A later change to the caller's circuit does not reach the application.
    assert app.program.count_ops() == {"h": 1, "cx": 1}
    assert app.source_format == "qiskit" and app.name == "bell"
    assert app.observables[0] == SparsePauliOp("ZZ")
    assert app.observables[1] == SparsePauliOp(["XX", "II"], [0.5, 0.5])


def test_single_observable_and_width_mismatch():
    app = QiskitFrontend().convert(bell(), observables=SparsePauliOp("XZ"))
    assert len(app.observables) == 1
    with pytest.raises(ValueError, match="acts on 3 qubits"):
        QiskitFrontend().convert(bell(), observables=["ZZZ"])
    with pytest.raises(TypeError, match="QuantumCircuit"):
        QiskitFrontend().convert("OPENQASM 2.0;")


def test_registry_routes_qiskit_and_openqasm_to_the_same_program():
    registry = FrontendRegistry()
    from_file = registry.convert(VQE_N4)
    from_circuit = registry.convert(from_file.program)
    assert (from_file.source_format, from_circuit.source_format) == ("openqasm2", "qiskit")
    assert from_circuit.program == from_file.program
    with pytest.raises(ValueError, match="no frontend accepts"):
        registry.convert(3.5)
    with pytest.raises(ValueError, match="unknown input format"):
        registry.convert(VQE_N4, format="cirq")
