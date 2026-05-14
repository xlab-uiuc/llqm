"""
Diverse circuit transformations.

A *mirror circuit* appends the inverse of the original circuit so that
the ideal output is always the all-zeros state |0…0⟩.  This is useful
for benchmarking because:
  - The ideal expectation value is trivially known.
  - Deviations from |0…0⟩ are entirely due to noise / mitigation imperfections.
"""

from __future__ import annotations

from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Pauli

from qem_profiler.src.workloads.generators.base import GeneratedProblem


def make_mirror_circuit(problem: GeneratedProblem) -> GeneratedProblem:
    """Return a new GeneratedProblem whose circuit is the mirror of the original.

    The observable is set to the average Z operator on all qubits,
    so that the ideal value is +1 for the all-zeros state.
    
    Parameters
    ----------
    problem : GeneratedProblem
        The original problem to mirror.

    Returns
    -------
    GeneratedProblem
        New problem with ``circuit = U · U†``, observable = 1/n * Σ Z_i, ideal = 1.0.
    """
    original = problem.circuit.copy()
    n = original.num_qubits

    # Build mirror: original followed by its inverse
    mirror = QuantumCircuit(n, name=f"mirror_{original.name}")
    mirror.compose(original, inplace=True)
    mirror.barrier()
    mirror.compose(original.inverse(), inplace=True)
    # mirror.measure_active()

    # Observable: Averaging Z on all qubits to get a single scalar ideal value of +1 for the all-zeros state
    id_pauli = Pauli("I" * n)
    observable = SparsePauliOp([id_pauli.dot(Pauli("Z"), [i]) for i in range(n)]) / n

    return GeneratedProblem(
        config=problem.config,
        circuit=mirror,
        observable=observable,
        ideal_bitstring="0" * mirror.num_qubits,
        ideal_measurement_value=1.0,
        extra_params={
            **problem.extra_params,
            "mirror": True,
            "original_depth": original.depth(),
        },
    )


# TODO: Implement other circuit transformations for benchmarking:
#   - Randomized compiling (Pauli twirling)
#   - Cycle benchmarking circuits
#   - Loschmidt echo circuits (forward-evolve then reverse)
#   - Randomized mirror circuits (with random Pauli layers between U and U†)