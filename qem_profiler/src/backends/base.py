"""
Abstract base for backend providers.

A backend provider is responsible for:
  1. Constructing and returning a Qiskit Backend object
  2. Exposing the noise model (if any) for techniques that need it
  3. Providing metadata (coupling map, basis gates, etc.)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from qiskit.circuit import QuantumCircuit
from qiskit_ibm_runtime import EstimatorOptions, QiskitRuntimeService

if TYPE_CHECKING:
    from qiskit.providers import BackendV2
    from qiskit_aer.noise import NoiseModel

from qem_profiler.src.utils.config import (
    BackendConfig,
    AnyBackendType,
    ResultType,
    QEMTechnique,
    AnyQEMProvider,
)
from qem_profiler.src.workloads.base import GeneratedProblem                                         

@dataclass
class BackendInfo:
    """Metadata bundle returned alongside the backend object."""
    backend: Any                            # BackendV2 or BackendV1
    source_backend: Any                     # BackendV2 or BackendV1
    service: QiskitRuntimeService | None    # QiskitRuntimeService used to access the session for backend
    kind: AnyBackendType
    config: BackendConfig
    name: str
    num_qubits: int
    is_noisy: bool
    noise_model: Any | None = None     # NoiseModel when available
    coupling_map: Any | None = None
    basis_gates: list[str] = field(default_factory=list)
    supported_qem_techniques: dict[QEMTechnique, list[AnyQEMProvider]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class ExecutionResult:
    """Standardized execution result returned by every backend provider."""
    job_id: str                                             # The RuntimeJobV2 id for fetching data in future
    raw_result: Any                                         # The original result object returned by the backend's execute method
    result_type: ResultType                                 # The type of result
    measurement_value: float                                # The resultant measurement value

    # Fidelity (based on ideal_measurement_value)
    fidelity: float                                         # The resultant fidelity or expectation value

    # Backend data when returning from the job
    backend_data: dict[str, Any] = field(default_factory=dict)  # Backend info (e.g., backend name, calibration data, etc.)

    # Quantum Usage data
    quantum_usage_data: dict[str, Any] = field(default_factory=dict)  # Quantum usage data (e.g., time, shots, etc.)

    metadata: dict[str, Any] = field(default_factory=dict)  # Any additional info about the execution

class BackendProvider(ABC):
    """Interface every backend family must implement."""

    def __init__(self, config: BackendConfig) -> None:
        self.config = config

    @abstractmethod
    def get_backend(self) -> BackendInfo:
        """Return a ready-to-use backend plus its metadata."""
        ...
    
    @staticmethod
    @abstractmethod
    def execute_sampler(
        backend_info: BackendInfo,
        circuits: list[QuantumCircuit],
        shots: int,
        ideal_bitstring: str | None = None,
        options: Any | None = None,
    ) -> ExecutionResult:
        """Execute measured circuits on the provided backend and return raw bitstrings.

        Techniques that post-process shot data (rather than asking the backend for
        an expectation value) go through here; all the circuits are submitted as
        one job so a many-basis measurement plan costs one job, not one per basis.
        """
        ...

    @staticmethod
    @abstractmethod
    def transpiler(backend_info: BackendInfo, problem: GeneratedProblem) -> GeneratedProblem:
        """Transpile the given problem on the provided backend and return the transpiled problem."""
        ...

    @staticmethod
    @abstractmethod
    def execute_estimator(backend_info: BackendInfo, problem: GeneratedProblem, options: EstimatorOptions) -> ExecutionResult:
        """Execute a given problem on the provided backend and return observable values."""
        ...