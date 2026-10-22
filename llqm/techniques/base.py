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
from qiskit_ibm_runtime import EstimatorOptions
from qiskit_ibm_runtime.options.utils import Unset

from qem_profiler.src.utils.config import (
    ResultType,
    QEMTechnique,
    QEMProvider,
    AnyQEMProvider,
    TechniqueConfig,
    REMTechnique,
    REMConfig,
    TwirlingTechnique,
    TwirlingConfig,
)
from qem_profiler.src.backends.base import BackendInfo, ExecutionResult
from qem_profiler.src.workloads.base import GeneratedProblem

def set_shot_budget(options: EstimatorOptions, shots: int) -> None:
    """Give the Estimator its shot budget, unless a precision was already asked for.

    ``default_shots`` overrides ``default_precision`` (see the EstimatorOptions
    docs), so writing it unconditionally would silently discard a precision the
    caller had set: PNA allocates a per-tier precision this way. When a precision
    is already on the options, it owns the budget and the shot count is left unset.
    """
    if options.default_precision is not Unset:  # type: ignore[misc]
        return
    options.default_shots = shots               # type: ignore[misc]


@dataclass
class ConsolidatedExecutionResult:
    """Consolidated result from multiple executions of the same circuit for mitigation."""
    job_ids: list[str]                  # List of job IDs for the executions
    raw_results: list[Any]              # Raw results from each execution
    result_type: ResultType             # The type of result
    measurement_values: list[float]     # List of measurement values from each execution
    backend_data: list[dict[str, Any]]  # List of backend info for different executions
    quantum_usage_data: dict[str, Any]  # Consolidated quantum_usage_data
    metadata: dict[str, Any]            # Consolidated additional data which might be useful

@dataclass
class TwirledCircuits:
    """Output of a twirling pass over a single circuit.

    Twirling is a circuit transformation rather than a mitigation technique, so
    it returns circuits rather than a mitigated value. The technique that asked
    for it decides how to spend its shot budget across the randomizations.
    """
    # Randomizations to execute; always at least one circuit
    circuits: list[QuantumCircuit]

    # The layer-boxed circuit the randomizations were drawn from, when the
    # twirler produced one. Techniques that need the executed layer structure
    # (PNA builds its noise model from it) read this; None when untwirled.
    boxed_circuit: QuantumCircuit | None = None

    technique: TwirlingTechnique | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_randomizations(self) -> int:
        return len(self.circuits)


@dataclass
class MitigatedResult:
    """Output of a single mitigated estimation run."""
    # Mitigation Technique used
    technique_provider: AnyQEMProvider
    config: TechniqueConfig

    # REM Technique used (if enabled)
    rem_technique: REMTechnique | None = None
    rem_config: REMConfig | None = None

    # Results of Execution (if needed)
    # Multiple iterations might be added as different results
    results: list[ExecutionResult] = field(default_factory=list)

    # Mitigated expectation value (single observable in a problem)
    mitigated_value: float = -1.0
    # Raw (unmitigated) value for comparison
    raw_value: float | None = None
    # Standard error / uncertainty of the mitigated value
    std_error: float | None = None

    # Fidelity
    mitigated_fidelity: float = 0.0

    # Number of circuits actually executed
    num_circuits_executed: int = 0
    # Total shots consumed
    total_shots: int = 0
    
    # Technique-specific metadata (e.g. which extrapolator, scale factors used)
    metadata: dict[str, Any] = field(default_factory=dict)


class QEMTechniqueBase(ABC):
    """Interface for all QEM technique implementations."""

    def __init__(self, backend_info: BackendInfo, config: TechniqueConfig) -> None:
        """
        Parameters
        ----------
        backend_info : BackendInfo
            The backend (and its noise model) selected for this experiment.
        config : TechniqueConfig
            The config parameters for initializing and running the mitigation.
        """
        self.backend_info = backend_info
        self.config = config

    @property
    def technique_name(self) -> str:
        return self.config.technique
    
    @property
    def technique_provider(self) -> str:
        return self.config.provider

    @abstractmethod
    def run(
        self,
        problem: GeneratedProblem
    ) -> MitigatedResult:
        """Execute the full mitigated estimation pipeline.

        This method encapsulates:
          1. Circuit preparation (noise scaling / sampling)
          2. Execution on the backend (provided by backends interface)
          3. Removing measurement errors if REM is enabled
          4. Post-processing of raw results

        Returns
        -------
        MitigatedResult
        """
        ...


class REMTechniqueBase(ABC):
    """Interface for all REM technique implementations."""

    def __init__(self, backend_info: BackendInfo, config: REMConfig) -> None:
        """
        Parameters
        ----------
        backend_info : BackendInfo
            The backend (and its noise model) selected for this experiment.
        config : REMConfig
            The config parameters for initializing and running the REM.
        """
        self.backend_info = backend_info
        self.config = config

    @property
    def rem_technique_name(self) -> REMTechnique:
        if not self.config.enabled:
            raise ValueError("REM is not enabled")
        assert(self.config.technique is not None)
        return self.config.technique
    
    @abstractmethod
    def run(
        self,
        problem: GeneratedProblem,
        options: EstimatorOptions
    ) -> ExecutionResult:
        """Execute the full REM pipeline.

        This method encapsulates:
          1. Execution on the backend (provided by backends interface)
          2. Removing measurement errors if REM is enabled

        Returns
        -------
        MeasurementErrorMitigatedResult
        """
        ...
    
    @staticmethod
    def call_method(
        backend_info: BackendInfo,
        config: REMConfig,
        problem: GeneratedProblem,
        options: EstimatorOptions
    ) -> ExecutionResult:
        """Pick the relevant method to execute the problem on the backend."""

        if not config.enabled:
            return NoMeasurementMitigation(backend_info, config).run(problem, options)
        else:
            match config.technique:
                case REMTechnique.QISKIT:
                    from qem_profiler.src.techniques.rem.ibm import TREX_IBM
                    return TREX_IBM(backend_info, config).run(problem, options)
                case REMTechnique.MITIQ:
                    raise ValueError("Mitiq REM technique is not implemented yet")
                case REMTechnique.CUDAQ:
                    raise ValueError("CUDAQ REM technique is not implemented yet")
                case _:
                    raise ValueError(f"Unsupported REM technique: {config.technique}")


class NoMeasurementMitigation(REMTechniqueBase):
    """Baseline: run without any measurement error mitigation."""

    def run(
        self,
        problem: GeneratedProblem,
        options: EstimatorOptions
    ) -> ExecutionResult:
        
        # Required mitigation
        assert(self.config.enabled == False)
        assert(self.config.technique == None)

        from qem_profiler.src.backends.ibm import IBMBackendProvider

        set_shot_budget(options, problem.config.shots)
        # Set the resilience level to 0 (no error mitigation)
        # Will be overridden by specific QEM techniques if needed like ZNE
        options.resilience_level = 0                  # type: ignore[misc]

        result = IBMBackendProvider.execute_estimator(self.backend_info, problem, options)
        result.metadata["measurement_mitigation"] = None
        return result


class TwirlingTechniqueBase(ABC):
    """Interface for all Pauli twirling implementations."""

    def __init__(self, backend_info: BackendInfo, config: TwirlingConfig) -> None:
        """
        Parameters
        ----------
        backend_info : BackendInfo
            The backend (and its noise model) selected for this experiment.
        config : TwirlingConfig
            The config parameters for initializing and running the twirling.
        """
        self.backend_info = backend_info
        self.config = config

    @property
    def twirling_technique_name(self) -> TwirlingTechnique:
        if not self.config.enabled:
            raise ValueError("Twirling is not enabled")
        assert(self.config.technique is not None)
        return self.config.technique

    @abstractmethod
    def run(
        self,
        circuit: QuantumCircuit
    ) -> TwirledCircuits:
        """Draw the twirled randomizations of a transpiled circuit.

        Every randomization implements the same unitary as the input circuit,
        so an observable measured on the input is equally valid on each of them.

        Returns
        -------
        TwirledCircuits
        """
        ...

    @staticmethod
    def call_method(
        backend_info: BackendInfo,
        config: TwirlingConfig,
        circuit: QuantumCircuit
    ) -> TwirledCircuits:
        """Pick the relevant method to twirl the circuit."""

        if not config.enabled:
            return NoTwirling(backend_info, config).run(circuit)
        else:
            match config.technique:
                case TwirlingTechnique.SAMPLOMATIC:
                    from qem_profiler.src.techniques.twirling.samplomatic import Twirling_Samplomatic
                    return Twirling_Samplomatic(backend_info, config).run(circuit)
                case _:
                    raise ValueError(f"Unsupported twirling technique: {config.technique}")


class NoTwirling(TwirlingTechniqueBase):
    """Baseline: run the circuit as transpiled, without twirling."""

    def run(
        self,
        circuit: QuantumCircuit
    ) -> TwirledCircuits:

        # Required twirling
        assert(self.config.enabled == False)
        assert(self.config.technique == None)

        return TwirledCircuits(
            circuits=[circuit],
            boxed_circuit=None,
            technique=None,
            metadata={"twirling": None},
        )


class NoMitigation(QEMTechniqueBase):
    """Baseline: run without any error mitigation."""

    def run(
        self,
        problem: GeneratedProblem,
    ) -> MitigatedResult:
        
        # Required mitigation
        assert(self.config.technique == QEMTechnique.NONE)
        assert(self.config.provider == QEMProvider.Custom.UNMITIGATED)

        from qem_profiler.src.backends.ibm import IBMBackendProvider
        transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, problem)
        options = EstimatorOptions()
        result = REMTechniqueBase.call_method(self.backend_info, self.config.rem_config, transpiled_problem, options)

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=[result],
            mitigated_value=result.raw_result.data.evs,
            raw_value=result.raw_result.data.evs,
            std_error=result.raw_result.data.stds,
            mitigated_fidelity=result.fidelity,
            num_circuits_executed=len(transpiled_problem.observable),
            total_shots=transpiled_problem.config.shots * len(transpiled_problem.observable),
            metadata={"technique": "none", "results_metadata": result.metadata},
        )