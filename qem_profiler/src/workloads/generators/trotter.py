"""
Trotter-evolution circuit generator.

Implements a first-order Lie-Trotter decomposition of the 1-D
transverse-field Ising model (TFIM) on a chain of ``num_qubits`` sites:

    H = -J * Σ_i Z_i Z_{i+1}  -  h * Σ_i X_i

One Trotter step of duration ``dt`` is

    U(dt) = [Π_i exp(-i dt h X_i)] · [Π_i exp(-i dt J Z_i Z_{i+1})]

which decomposes into single-qubit Rx rotations and two-qubit ZZ
rotations - the same primitive used in IBM's utility-scale Trotter
benchmarks.
"""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, SparsePauliOp
import numpy as np

from qem_profiler.src.utils.config import ProblemConfig
from qem_profiler.src.workloads.generators.helpers import make_mirror_circuit
from qem_profiler.src.workloads.generators.base import (
    GeneratedProblem,
    ProblemGenerator,
)

#TODO: Fix it to be more general later
class TrotterGenerator(ProblemGenerator):
    """Construct mirrored Trotterized kicked-Ising model and target observable."""

    def __init__(
        self,
        config: ProblemConfig,
        rx_angle: float = np.pi / 8,
    ) -> None:
        super().__init__(config)
        self.rx_angle = rx_angle

    def generate(self) -> GeneratedProblem:
        n = self.config.num_qubits
        if n < 2:
            raise ValueError(f"TrotterGenerator requires num_qubits >= 2, got {n}.")

        num_trotter_steps = self.config.depth if self.config.depth is not None else 10
        if num_trotter_steps < 1:
            raise ValueError(f"Trotter num_steps must be >= 1, got {num_trotter_steps}.")

        qc = QuantumCircuit(n, name=f"trotter_n{n}_d{num_trotter_steps}")
        # Implement Trotterized kicked-Ising model
        for _step in range(num_trotter_steps):
            qc.rx(self.rx_angle, range(n))
            for first_qubit in (1, 2):
                for idx in range(first_qubit, n, 2):
                    # equivalent to Rzz(-pi/2):
                    qc.sdg([idx - 1, idx])
                    qc.cz(idx - 1, idx)
        
        id_pauli = Pauli("I" * n)
        observable = SparsePauliOp([id_pauli.dot(Pauli("Z"), [i]) for i in range(n)]) / n

        problem = GeneratedProblem(
            config=self.config,
            circuit=qc,
            observable=observable,
            ideal_bitstring=None,
            ideal_measurement_value=None,
            extra_params={
                "problem_type": "trotter",
                "num_qubits": n,
                "num_steps": num_trotter_steps,
                "rx_angle": self.rx_angle,
            },
        )

        if self.config.generate_mirror:
            problem = make_mirror_circuit(problem)

        return problem