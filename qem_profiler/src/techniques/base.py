"""
Abstract base class for quantum error mitigation techniques.

A technique is responsible for:
  1. *Preparing* circuits: transforming the input circuit(s) into the set of
     circuits that must actually be executed on the backend (e.g. noise-scaled
     copies for ZNE, sampled circuits for PEC).
  2. *Post-processing* raw results into mitigated expectation values.

Crucially, a technique does **not** choose or modify the backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from qem_profiler.src.utils.config import QEMProvider, MitigationConfig
from qem_profiler.src.backends.base import BackendInfo, ExecutionResult
from qem_profiler.src.workloads.generators.base import GeneratedProblem


@dataclass
class MitigatedResult:
    """Output of a single mitigated estimation run."""
    # Mitigation Technique used
    technique: QEMProvider

    # Result of Execution (if needed)
    results: list[ExecutionResult] = field(default_factory=list)

    # Mitigated expectation value (single observable)
    mitigated_value: float
    # Raw (unmitigated) value for comparison
    raw_value: float | None = None
    # Standard error / uncertainty of the mitigated value
    std_error: float | None = None

    # Number of circuits actually executed
    num_circuits_executed: int = 0
    # Total shots consumed
    total_shots: int = 0
    # Technique-specific metadata (e.g. which extrapolator, scale factors used)
    metadata: dict[str, Any] = field(default_factory=dict)


class QEMTechniqueBase(ABC):
    """Interface for all QEM technique implementations."""

    def __init__(self, backend_info: BackendInfo, config: MitigationConfig) -> None:
        """
        Parameters
        ----------
        backend_info : BackendInfo
            The backend (and its noise model) selected for this experiment.
        params : dict
            A single point from the parameter grid (not the full grid).
            E.g. {"scale_factors": [1, 3, 5], "extrapolator": "linear"}.
        """
        self.backend_info = backend_info
        self.config = config

    @abstractmethod
    def run(
        self,
        problem: GeneratedProblem
    ) -> MitigatedResult:
        """Execute the full mitigated estimation pipeline.

        This method encapsulates:
          1. Circuit preparation (noise scaling / sampling)
          2. Execution on the backend (provided by backends interface)
          3. Post-processing of raw results

        Returns
        -------
        MitigatedResult
        """
        ...
    

    @property
    def technique_name(self) -> str:
        return self.config.technique


class NoMitigation(QEMTechniqueBase):
    """Baseline: run without any error mitigation."""

    def run(
        self,
        problem: GeneratedProblem,
    ) -> MitigatedResult:
        
        # Required mitigation
        assert(self.config.technique == QEMProvider.UNMITIGATED)

        from qem_profiler.src.backends.ibm import IBMBackendProvider

        result = IBMBackendProvider.execute_estimator(self.backend_info, problem)

        return MitigatedResult(
            technique=self.config.technique,
            results=[result],
            mitigated_values=result.data.evs[0],
            raw_values=result.data.evs[0],
            num_circuits_executed=len(problem.observable),
            total_shots=problem.config.shots * len(problem.observable),
            metadata={"technique": "none"},
        )