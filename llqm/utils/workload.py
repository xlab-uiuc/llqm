"""
Components for representing workloads.

A 'workload' is a description of a quantum execution.
This includes the circuit, family, QEM technique/configuration, ect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from llqm.utils.config import ProblemConfig, QEMTechnique, AnyQEMProvider, TechniqueConfigType, AnyWorkloadType

@dataclass
class Workload:
    """Container returned by every generator."""
    config: ProblemConfig
    circuit: QuantumCircuit
    observable: SparsePauliOp
    ideal_bitstring: str | None = None                 # For calculating exp value and accuracy (if using sampler)
    ideal_measurement_value: float | None = None       # For accuracy benchmarking; None if not known (if using estimator)   
    workload_family: AnyWorkloadType | None = None     # The family of the workload (e.g., VQE, QAOA, etc.)

    qem_technique: QEMTechnique = QEMTechnique.NONE    # The QEM technique to be used for this workload
    qem_provider: AnyQEMProvider | None = None         # The provider of the QEM technique to be used for this workload
    qem_config: TechniqueConfigType | None = None      # The configuration of the QEM technique to be used for this workload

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
