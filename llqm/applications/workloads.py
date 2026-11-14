"""Workload preparation used by experiments: generators, mirroring, and references.

These helpers build Applications for the experiment workflows: QASM
benchmarks, the kicked-Ising Trotter circuit, and explicitly requested
mirror transformations. A transformation always returns a new Application
whose metadata describes it (``metadata["preparation"]``); a submitted
program is never mirrored implicitly.

Reference values are recorded with their source in
``metadata["reference"]``: ``mirror_identity`` for a mirrored program, whose
ideal output is exactly |0...0>, and ``statevector`` for an exact
simulation. The Fidelity Checker reads that source; it never infers one.
"""

from collections.abc import Sequence
from dataclasses import replace
from math import pi
from pathlib import Path
from typing import Any

from llqm.core.application import Application, Constraints, Hints
from llqm.frontends.openqasm import OpenQASMFrontend
from llqm.frontends.qiskit import QiskitFrontend

__all__ = [
    "average_z_observable", "trotter_circuit", "trotter_application", "qasm_benchmark",
    "mirror_application", "exact_expectation_values", "with_exact_references",
]

# Exact references need the full statevector; keep them to small programs.
MAX_STATEVECTOR_QUBITS = 24


def average_z_observable(num_qubits: int) -> Any:
    """Return (1/n) * sum_i Z_i, whose value on |0...0> is exactly 1."""
    from qiskit.quantum_info import SparsePauliOp

    if num_qubits < 1:
        raise ValueError("num_qubits must be positive")
    return SparsePauliOp.from_sparse_list([("Z", [i], 1 / num_qubits) for i in range(num_qubits)],
                                          num_qubits=num_qubits)


def trotter_circuit(num_qubits: int, steps: int = 10, rx_angle: float = pi / 8) -> Any:
    """Return the kicked-Ising Trotter circuit used by the legacy experiments.

    Each step applies Rx(``rx_angle``) to every qubit, then an Rzz(-pi/2)
    equivalent (Sdg on both qubits and CZ) on even and then odd bonds of a
    chain.
    """
    from qiskit import QuantumCircuit

    if num_qubits < 2:
        raise ValueError("the Trotter circuit needs at least 2 qubits")
    if steps < 1:
        raise ValueError("steps must be positive")
    circuit = QuantumCircuit(num_qubits, name=f"trotter_n{num_qubits}_d{steps}")
    for _ in range(steps):
        circuit.rx(rx_angle, range(num_qubits))
        for first in (1, 2):
            for qubit in range(first, num_qubits, 2):
                circuit.sdg([qubit - 1, qubit])
                circuit.cz(qubit - 1, qubit)
    return circuit


def trotter_application(num_qubits: int, steps: int = 10, *, rx_angle: float = pi / 8,
                        hints: Hints = Hints(), constraints: Constraints = Constraints()) -> Application:
    """Return the Trotter circuit with the average-Z observable, without a reference."""
    circuit = trotter_circuit(num_qubits, steps, rx_angle)
    app = QiskitFrontend().convert(circuit, name=circuit.name, hints=hints, constraints=constraints,
                                   observables=(average_z_observable(num_qubits),))
    return replace(app, metadata={"workload": {"family": "trotter", "num_qubits": num_qubits,
                                               "steps": steps, "rx_angle": rx_angle}})


def qasm_benchmark(path: str | Path, *, hints: Hints = Hints(), constraints: Constraints = Constraints(),
                   observable: str | None = "average_z") -> Application:
    """Load a QASM benchmark with the average-Z observable (or none, for sampling).

    Unlike the legacy loader, the program is not mirrored here; call
    ``mirror_application`` explicitly when the experiment needs it.
    """
    app = OpenQASMFrontend().convert(Path(path), hints=hints, constraints=constraints)
    if observable is None:
        return app
    if observable != "average_z":
        raise ValueError(f"unknown benchmark observable: {observable}")
    return replace(app, observables=(average_z_observable(app.program.num_qubits),))


def mirror_application(application: Application) -> Application:
    """Return a new Application running U followed by its inverse.

    The program becomes U, a barrier, and U^-1, so its ideal output is
    |0...0>. The observable becomes the average Z, with the exact reference
    1.0, and the ideal bitstring is all zeros. The original program is left
    unchanged and the preparation is recorded in metadata.
    """
    from qiskit import QuantumCircuit

    original = application.program
    n = original.num_qubits
    mirror = QuantumCircuit(*original.qregs, name=f"mirror_{original.name}")
    mirror.compose(original, inplace=True)
    mirror.barrier()
    mirror.compose(original.inverse(), inplace=True)
    metadata = dict(application.metadata)
    metadata["preparation"] = {"transform": "mirror", "source_application_id": application.application_id,
                               "source_name": application.name, "original_depth": original.depth(),
                               "original_size": original.size()}
    metadata["reference"] = {"source": "mirror_identity",
                             "note": "U followed by U^-1 is the identity, so the ideal state is |0...0>"}
    name = f"mirror_{application.name}" if application.name else None
    return Application(program=mirror, source_format=application.source_format, name=name,
                       observables=(average_z_observable(n),), parameters=application.parameters,
                       hints=application.hints, constraints=application.constraints,
                       ideal_expectation_values=(1.0,), ideal_bitstring="0" * n, metadata=metadata)


def exact_expectation_values(circuit: Any, observables: Sequence[Any],
                             parameters: dict[str, Any] | None = None) -> tuple[float, ...]:
    """Return exact noiseless expectation values from a statevector simulation."""
    from qiskit.quantum_info import Statevector

    if circuit.num_qubits > MAX_STATEVECTOR_QUBITS:
        raise ValueError(f"exact references are limited to {MAX_STATEVECTOR_QUBITS} qubits")
    if circuit.parameters:
        values = parameters or {}
        circuit = circuit.assign_parameters({p: values[p.name] for p in circuit.parameters})
    state = Statevector(circuit)
    return tuple(float(state.expectation_value(op).real) for op in observables)


def with_exact_references(application: Application) -> Application:
    """Return a copy carrying exact expectation-value references and their source."""
    values = exact_expectation_values(application.program, application.observables,
                                      application.parameters)
    metadata = dict(application.metadata)
    metadata["reference"] = {"source": "statevector",
                             "note": "exact noiseless expectation values of the submitted program"}
    return replace(application, ideal_expectation_values=values, metadata=metadata)
