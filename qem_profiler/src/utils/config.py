"""
Global configuration dataclasses for the QEM Profiler framework.

Every configurable aspect of an experiment is captured here so that
runs are fully reproducible from a single config object / YAML file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TypeAlias

# --Types--

class WorkloadType:
    """Supported workload types."""
    class Application(str, Enum):
        """Supported application types."""
        VQE = "vqe"
        QAOA = "qaoa"
        SQD = "sqd"
        TROTTER = "trotter" 

    class Benchmark(str, Enum):
        """Supported benchmark types."""
        QASMBench = "qasm_bench"

AnyWorkloadType: TypeAlias = WorkloadType.Application | WorkloadType.Benchmark

class BackendType:
    """Supported backend types."""
    class IBM(str, Enum):
        """Supported IBM backend types."""
        REAL_IBM = "real_ibm"               # Live IBM Quantum hardware
        FAKE_IBM = "fake_ibm"               # qiskit-ibm-runtime FakeBackend (local noisy sim)
        AER_FROM_NOISE = "aer_from_noise"   # AerSimulator seeded with a real device's noise model
        IDEAL = "ideal"                     # Noiseless AerSimulator (statevector / qasm)

AnyBackendType: TypeAlias = BackendType.IBM

class ResultType(str, Enum):
    """Supported Result Types."""
    OBSERVABLE = "observable_result"    # Calculating the value of the observable rather than raw bitstrings!
    BITSTRINGS = "raw_bitstring_data"   # Output the raw bitstring measurements for each run!
    EIGEN      = "eigenvalues"                   # For SQD: output the eigenvalues of the mitigated subspace Hamiltonian

class QEMTechnique(str, Enum):
    """Supported quantum error mitigation techniques."""
    ZNE  = "zne"        # Zero Noise Extrapolation
    PEC  = "pec"        # Probabilistic Error Cancellation
    PNA  = "pna"        # Propagated Noise Absorption
    SQD =  "sqd"        # Sample-based Quantum Diagonalization
    NONE = "none"       # No error mitigation (baseline)

class QEMProvider:
    """Supported QEM provider libraries."""
    class Custom(str, Enum):
        """Techniques implemented in-house (no external provider dependency)."""
        UNMITIGATED = "no_mitigation"

    class Mitiq(str, Enum):
        """Supported Mitiq techniques."""
        ZNE = "mitiq_zne"
        PEC = "mitiq_pec"
        REM = "mitiq_rem"
        PNA = "mitiq_pna"

    class Qiskit(str, Enum):
        """Supported Qiskit techniques."""
        ZNE = "qiskit_zne"
        PEC = "qiskit_pec"
        PNA = "qiskit_pna"
        REM = "qiskit_rem"
        SQD = "qiskit_sqd"
    
    class Cudaq(str, Enum):
        """Supported Cudaq techniques."""
        REM = "cudaq_rem"

class REMTechnique(str, Enum):
    """Supported REM techniques/providers."""
    QISKIT = QEMProvider.Qiskit.REM
    MITIQ = QEMProvider.Mitiq.REM
    CUDAQ = QEMProvider.Cudaq.REM


AnyQEMProvider: TypeAlias = QEMProvider.Custom | QEMProvider.Mitiq | QEMProvider.Qiskit | QEMProvider.Cudaq

# -- Problem generator config --

@dataclass
class ProblemConfig:
    """Describes *what* quantum program to generate."""
    problem_type: AnyWorkloadType
    num_qubits: int = 30
    num_gates: int | None = None            # Number of gates in the circuit; None = use problem default
    depth: int | None = None                # Circuit depth hint; None = use problem default
    num_layers: int | None = None           # For variational circuits (VQE / QAOA)

    # Observables
    # If None, the generator picks sensible defaults for the problem type.
    # Otherwise supply a list of Pauli strings (e.g. ["ZZI", "IXZ", ...]) to specify the observables to measure.
    # Each string is associated with a complex coefficient (e.g. {"ZZI": 1.0, "IXZ": 0.5 - 0.5j}) to support linear combinations of Paulis.
    observables: dict[str, complex] | None = None

    # Number of iterations to run
    shots: int = 4096

    # Mirror Circuit transformation (needed for accuracy testing)
    # Append inverse so ideal output state is |0>^n
    generate_mirror: bool = False

    # For benchmark programs
    qasm_file: str | None = None          # Path to the QASM file to be used for the benchmark

    # Add more as needed


# -- Backend config --

@dataclass
class BackendConfig:
    """Describes *where* to run the experiment."""
    backend_type: AnyBackendType

    backend_name: str | None = None         # e.g. "ibm_fez" for real IBM backend, or "FakeFez" for fake backend
    use_fractional_gates: bool = False      # Whether to use fractional gates

    # Add more as needed (e.g. IBMQ account credentials, Aer simulator options, etc.)
    apikey: str | None = None               # API key for IBM Quantum account (if needed for backend access)

    # Transpilation
    optimization_level: int = 0             # Qiskit transpiler optimization level (0-3)

    # qubit-picking criteria
    # TODO add algorithms for the same, currently picked by IBM by default
    qubit_picking_strategy: str | None = None  # e.g. "not specified", "best", "worst"

    # TODO: Allow specifying a custom PassManager for advanced transpilation control


# -- Mitigation config --

@dataclass
class ZNEConfig:
    """ZNE Parameters"""
    scale_factors:      list[float]                             # e.g. [1,3,5] or [1,2,3,4,5]
    extrapolator:       list[str]                               # e.g. ("linear", "polynomial", "exponential")
    folding_method:     list[str]                               # e.g. ["global", "local", "random"]
    num_trials_per_sf:  list[int] = field(default_factory=list) # (for random folding)

    # Add more as needed

@dataclass
class PECConfig:
    """PEC Parameters"""
    # Mitiq specific parameters
    max_num_samples: int         # "maximum number of Monte-Carlo samples"

    # IBM specific parameters
    # https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-runtime/options-pec-options
    # max_overhead seems to be same as max_num_samples for IBM
    max_overhead: float | None = None   # "maximum overhead for PEC"
    noise_gain:   float | None = None   # "noise gain for PEC"

    # Noise model used to build the quasi-probability representations:
    #   "local_depolarizing" - one depolarizing channel per gate, rate taken
    #                          from the backend's reported gate error (Mitiq's
    #                          built-in representation).
    #   "pauli_lindblad"     - sparse Pauli-Lindblad model per circuit layer
    #                          (arXiv:2201.09866), the same model PNA consumes.
    noise_model: str = "local_depolarizing"

    # Where the Pauli-Lindblad rates come from when noise_model="pauli_lindblad":
    #   "calibration" - synthesized from reported gate errors (works offline)
    #   "learned"     - NoiseLearner job on the circuit's layers (real backends)
    #   "auto"        - learn on real hardware, synthesize otherwise
    noise_model_source: str = "auto"

    # Add more as needed

@dataclass
class PNAConfig:
    """PNA Parameters"""
    # qiskit-addon-pna parameters
    # https://qiskit.github.io/qiskit-addon-pna/
    max_err_terms:   int = 10_000            # max terms of each anti-noise generator while propagating
    max_obs_terms:   int = 10_000            # max terms of the noise-mitigating observable
    search_step:     int = 4                # speeds up the largest-term search by search_step**3
    atol:            float = 1e-8           # terms below this are dropped while propagating
    num_processes:   int = 1                # worker processes (spawned, needs a __main__ guard)
    batch_size:      int = 1                # generators applied to the observable per batch
    mp_start_method: str | None = "spawn"   # multiprocessing start method
    print_progress:  bool = False           # print propagation progress

    # Measure only this many largest-|coeff| terms of the noise-mitigating observable (None = all)
    num_terms_to_measure: int | None = None

    # Pauli twirling of the executed circuit with samplomatic, so the noise is Pauli like the model
    # The problem's shots are split evenly across the twirls
    num_twirls:        int = 0              # twirl randomizations, 0 runs the circuit untwirled
    twirling_strategy: str = "active"       # "active", "active_accum", "active_circuit" or "all"
    twirling_seed:     int | None = None    # seed for drawing the twirls

    # Pauli twirling of the executed circuit with samplomatic, so the noise is Pauli like the model
    # The problem's shots are split evenly across the twirls
    num_twirls:        int = 0              # twirl randomizations, 0 runs the circuit untwirled
    twirling_strategy: str = "active"       # "active", "active_accum", "active_circuit" or "all"
    twirling_seed:     int | None = None    # seed for drawing the twirls

    # Noise model whose inverse is propagated into the observable:
    #   "pauli_lindblad"     - sparse Pauli-Lindblad model per circuit layer
    #                          (arXiv:2201.09866), the same model PEC can consume.
    #   "local_depolarizing" - one depolarizing channel per gate (Mitiq's model,
    #                          rewritten in Pauli-Lindblad form).
    noise_model: str = "pauli_lindblad"

    # Noise level of every gate when noise_model="local_depolarizing"
    # (None = each gate's reported gate error, matching PEC_Mitiq)
    depolarizing_noise_level: float | None = None

    # Where the Pauli-Lindblad rates come from when noise_model="pauli_lindblad":
    #   "calibration" - synthesized from reported gate errors (works offline)
    #   "learned"     - NoiseLearner job on the circuit's layers (real backends)
    #   "auto"        - learn on real hardware, synthesize otherwise
    noise_model_source: str = "calibration"
    fallback_1q_error:  float = 1e-4            # gate error for 1q gates without calibration
    fallback_2q_error:  float = 1e-2            # gate error for 2q gates without calibration
    idle_qubit_rate:    float | None = None     # weight-1 rate added to idle qubits in a layer

    # Add more as needed

TechniqueConfigType: TypeAlias = ZNEConfig | PECConfig | PNAConfig

@dataclass
class REMConfig:
    """REM Parameters"""
    # TODO Add REM-specific parameters here
    enabled: bool = False
    technique: REMTechnique | None = None

    # Add more as needed

@dataclass
class TechniqueConfig:
    """Describes *what* mitigation technique and parameters to use."""
    technique: QEMTechnique
    provider: AnyQEMProvider
    technique_config: TechniqueConfigType | None

    # REM config parameters when enabled
    rem_config: REMConfig = field(default_factory=REMConfig)

    # TODO Number of independent repetitions per parameter combo (for statistics)
    # repetitions: int = 3

    # Add more common configuration parameters as needed