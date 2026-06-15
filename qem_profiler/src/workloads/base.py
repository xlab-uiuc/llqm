"""
Abstract base class for quantum problem / circuit generators.

Every concrete generator must produce:
  1. A QuantumCircuit (possibly parameterized)
  2. A list of observables (SparsePauliOp) to measure
  3. An optional "ideal value" for accuracy benchmarking
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from qem_profiler.src.utils.config import ProblemConfig

# -- Generated Problem (Quantum Program) --

@dataclass
class GeneratedProblem:
    """Container returned by every generator."""
    config: ProblemConfig
    circuit: QuantumCircuit
    observable: SparsePauliOp
    ideal_bitstring: str | None = None                 # For calculating exp value and accuracy (if using sampler)
    ideal_measurement_value: float | None = None       # For accuracy benchmarking; None if not known (if using estimator)   

    # Optional extra_params dictionary for storing any additional params for the problem instance
    extra_params: dict[str, Any] = field(default_factory=dict)

    def replace_observable(self, pauli_strings: dict[str, complex], ideal_value: float | None) -> None:
        """Replace the default observable with user-supplied Pauli strings.

        Parameters
        ----------
        pauli_strings : list[str]
            Each string must match the qubit count of ``self.circuit``.
            E.g. ``["ZZII", "IIZZ"]`` for a 4-qubit circuit.
        """
        if pauli_strings:
            n = self.circuit.num_qubits
            labels = []
            coeffs = []
            for ps in pauli_strings.keys():
                if len(ps) != n:
                    raise ValueError(
                        f"Pauli string {ps!r} has length {len(ps)} but circuit "
                        f"has {n} qubits."
                    )
                labels.append(ps)
                coeffs.append(pauli_strings[ps])
            self.observable = SparsePauliOp(labels, np.array(coeffs, dtype=complex))

            # Ideal values are no longer valid after replacing observables
            self.ideal_measurement_value = None

        if ideal_value:
            self.ideal_measurement_value = ideal_value

# -- Problem Generator Abstract Class --

class ProblemGenerator(ABC):
    """Interface that every problem family must implement."""

    def __init__(self, config: ProblemConfig) -> None:
        self.config = config
    
    @abstractmethod
    def generate(self) -> GeneratedProblem:
        """Generates a quantum problem instance."""
        ...
    
    def generate_with_overrides(
        self,
        custom_observables: dict[str, complex] | None = None,
        ideal_measurement_value: float | None = None,
        generate_mirror: bool | None = None,
    ) -> GeneratedProblem:
        """Generate and then apply user overrides from config or arguments."""
        problem = self.generate()

        obs = custom_observables or self.config.observables
        if obs is not None:
            problem.replace_observable(obs, ideal_measurement_value)

        mirror = generate_mirror if generate_mirror is not None else self.config.generate_mirror
        if mirror:
            from qem_profiler.src.workloads.applications.helpers import make_mirror_circuit
            problem = make_mirror_circuit(problem)

        return problem