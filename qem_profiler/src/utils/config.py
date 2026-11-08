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

    class Qiskit(str, Enum):
        """Supported Qiskit techniques."""
        ZNE = "qiskit_zne"
        PEC = "qiskit_pec"
        PNA = "qiskit_pna"
        PNA_POST = "qiskit_pna_post"
        REM = "qiskit_rem"
        SQD = "qiskit_sqd"
        TWIRLING = "qiskit_twirling"
    
    class Cudaq(str, Enum):
        """Supported Cudaq techniques."""
        REM = "cudaq_rem"

class REMTechnique(str, Enum):
    """Supported REM techniques/providers."""
    QISKIT = QEMProvider.Qiskit.REM
    MITIQ = QEMProvider.Mitiq.REM
    CUDAQ = QEMProvider.Cudaq.REM

class TwirlingTechnique(str, Enum):
    """Supported Pauli twirling techniques/providers."""
    SAMPLOMATIC = QEMProvider.Qiskit.TWIRLING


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
    seed_transpiler: int | None = None      # Reproduce layout search/routing in controlled experiments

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

    # Optimized Mitiq ZNE (ZNE_MitiqOptimized) parameters; it only uses global folding
    # Folding stays sequential (a few seconds in total, and threads would serialize on the
    # GIL); only executions run concurrently, capped at the number of scale factors.
    num_execution_workers: int = 4     # threads executing folded circuits (one job in flight each)
    pipelined: bool = True             # overlap folding and execution; False adds a barrier between
                                       # them so profiled resource samples belong to a single phase

    # Add more as needed

@dataclass
class PECConfig:
    """PEC Parameters"""
    # Mitiq specific parameters
    # The sample count is derived as Mitiq does, (one_norm / precision)**2, where one_norm
    # (gamma) comes from the noise model's representations, then capped at max_num_samples.
    max_num_samples: int         # "maximum number of Monte-Carlo samples" (upper bound)
    precision: float = 0.03      # target precision for observables bounded by 1 (Mitiq's default)

    # Pipelined Mitiq (PEC_MitiqOptimized) parameters
    # Mitiq's sampling is pure Python and holds the GIL, so it only scales across processes;
    # threads would serialize on one core. Execution waits on QPU jobs, so threads suffice there.
    sampling_backend: str = "process"  # "process" (spawned workers) or "thread"
    num_sampling_workers: int = 8      # sampling workers; each process holds its own copy (~0.4 GB + representations)
    num_execution_workers: int = 8     # threads executing sampled circuits (one job in flight each)
    pipelined: bool = True             # overlap sampling and execution; False adds a barrier between
                                       # them so profiled resource samples belong to a single phase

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
    noise_model: str = "pauli_lindblad"

    # Where the Pauli-Lindblad rates come from when noise_model="pauli_lindblad":
    #   "calibration" - synthesized from reported gate errors (works offline)
    #   "learned"     - NoiseLearner job on the circuit's layers (real backends)
    #   "auto"        - learn on real hardware, use calibration data otherwise
    noise_model_source: str = "calibration"

    # Add more as needed

@dataclass
class PNAConfig:
    """PNA Parameters"""
    # qiskit-addon-pna parameters (https://qiskit.github.io/qiskit-addon-pna/)
    max_err_terms:   int = 10_000            # max terms of each anti-noise generator while propagating
    max_obs_terms:   int = 10_000            # max terms of the noise-mitigating observable
    search_step:     int = 4                 # speeds up the largest-term search by search_step**3
    atol:            float = 1e-8            # terms below this are dropped while propagating
    num_processes:   int = 1                 # worker processes (spawned, needs a __main__ guard); PNA_Open_Post only
    batch_size:      int = 1                 # generators applied to the observable per batch; PNA_Open_Post only
    mp_start_method: str | None = "spawn"    # multiprocessing start method
    print_progress:  bool = False            # print propagation progress

    # Measure only this many largest-|coeff| terms of the noise-mitigating observable (None = all)
    # This is the dominant quantum-cost knob: the Estimator executes one circuit per
    # qubit-wise-commuting measurement basis, and the basis count grows with the number
    # of measured terms. Truncating here (after a full-accuracy propagation) costs far
    # less accuracy than lowering ``max_obs_terms``, which prunes mid-propagation and
    # compounds the error through every later layer.
    num_terms_to_measure: int | None = None

    # -- Shot allocation across the measured observable (PNA_OpenOptimized only) --
    # PNA_Open measures every basis with the same shots, as the reference workflow does.
    # A tier's contribution to the variance of the total scales with its 1-norm, so
    # spending the same number of shots on the tail terms as on the leading ones wastes
    # most of the budget. Splitting the measured observable into tiers by |coeff| and
    # giving each tier its own Estimator precision puts the shots where the variance is.
    #
    # Fraction of the measured 1-norm each tier covers; the final tier takes whatever
    # is left. () means a single tier at ``base_precision`` (uniform, the old behaviour).
    precision_tier_fractions: tuple[float, ...] = ()
    # Target standard error per measurement basis; None uses the Estimator's own default.
    base_precision: float | None = None
    # Rescale the tier precisions so the predicted standard error of the total matches
    # what uniform ``base_precision`` would have given, making the tiering a pure shot
    # saving rather than an accuracy trade.
    match_uniform_variance: bool = True
    # Bound on how far a tier's precision may move from ``base_precision`` either way.
    max_precision_ratio: float = 8.0

    # -- Parallelism (PNA_OpenOptimized only) --
    # PNA_Open propagates on one worker process with batch_size=1 and runs its Estimator
    # jobs one after another. The addon applies the evolved generators to the observable
    # one at a time, so extra processes only speed up the forward evolution; a batch
    # size above 1 applies a whole batch to the same observable, which is faster but
    # drops the products of generators within a batch, so it changes the result.
    # 16 workers with batches of 4 roughly halve the propagation time on the larger
    # circuits; against batch_size=1 it moved the exact noisy mitigated value by at
    # most 0.0003 (four simulable programs) and ⟨0|Õ|0⟩ by 0.002 on ising_n98. Larger
    # batches are no faster and shift the result further (0.008 at batch 15).
    optimized_num_processes: int | None = 16  # propagation workers; None = every available core
    optimized_batch_size:    int = 4          # generators applied to the observable per batch
    num_execution_workers:   int = 8         # threads running the Estimator jobs concurrently

    # Where the Pauli-Lindblad rates come from:
    #   "calibration" - synthesized from reported gate errors (works offline)
    #   "learned"     - NoiseLearner job on the circuit's layers (real backends)
    #   "auto"        - learn on real hardware, use calibration data otherwise
    noise_model_source: str = "calibration"

    # Add more as needed

@dataclass
class PNAPostConfig(PNAConfig):
    """Parameters for the post-QPU-execution-heavy PNA implementation.

    The pre-QPU variant (:class:`PNAConfig` with ``PNA_Open``) computes the
    noise-mitigating observable first and then asks the Estimator to measure it,
    so the quantum job cannot start until the classical propagation has finished
    and its cost grows with the number of terms kept.

    The post-QPU variant executes first: it samples raw bitstrings in a set of
    measurement bases fixed by the *original* observable, and only afterwards
    propagates the antinoise, builds the mitigating observable and contracts it
    against the already-collected data. Every field below describes that
    measurement plan; the inherited fields still describe the propagation, which
    now happens after the QPU job rather than before it.
    """

    # How the measurement bases are chosen, without knowing the mitigating observable:
    #   "observable" - one basis per qubit-wise-commuting group of the original
    #                  observable, with idle qubits measured in Z. This is what the
    #                  PNA paper's hardware demonstration did (all qubits read out in
    #                  the computational basis), and it makes the quantum cost of the
    #                  mitigated run identical to that of the unmitigated run.
    #   "randomized" - the bases above plus ``num_random_bases`` uniformly random
    #                  Pauli bases, which lets terms outside the observable's own
    #                  bases be estimated too, at a 3**weight coverage cost.
    measurement_plan: str = "observable"

    # Which qubits are read out in every basis:
    #   "active"     - qubits any operation of the executed circuit acts on, plus the
    #                  observable's own support. Idle qubits carry no propagated
    #                  weight, and leaving them out keeps a simulator's idle-qubit
    #                  truncation working, which a full-width readout would disable.
    #   "all"        - every qubit of the transpiled circuit (free on hardware)
    #   "observable" - only the original observable's support, the narrowest plan
    # Terms of the mitigating observable supported outside this set cannot be
    # estimated and count towards the dropped 1-norm.
    measured_qubits: str = "active"

    # Extra random Pauli bases drawn when measurement_plan="randomized"
    num_random_bases: int = 0
    # Seed for drawing those bases
    basis_seed: int | None = None

    # Shots per executed (randomization, basis) circuit; None splits the problem's
    # shot budget evenly across the randomizations, matching the pre-QPU variant.
    shots_per_basis: int | None = None

    # Terms of the mitigating observable whose Pauli is not covered by any measured
    # basis cannot be estimated from the collected data and are dropped. Raise a
    # warning once the dropped 1-norm exceeds this fraction of the total, since that
    # is where the truncation bias of this variant comes from.
    coverage_warning_threshold: float = 0.05

    # Add more as needed

TechniqueConfigType: TypeAlias = ZNEConfig | PECConfig | PNAConfig | PNAPostConfig

@dataclass
class TwirlingConfig:
    """Pauli twirling parameters.

    Twirling tailors coherent and other non-Pauli noise into stochastic Pauli
    noise, which is the noise the Pauli-Lindblad models behind PEC and PNA
    describe. It is independent of the mitigation technique, so like REM it is
    configured alongside one rather than inside it.
    """
    enabled: bool = False
    technique: TwirlingTechnique | None = None

    # Randomizations to draw; the problem's shots are split evenly across them
    num_twirls: int = 0
    # samplomatic layering: "active", "active_accum", "active_circuit" or "all"
    strategy: str = "active"
    # Seed for drawing the twirls
    seed: int | None = None

    # Add more as needed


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

    # Pauli twirling config parameters when enabled; applies to any technique
    twirling_config: TwirlingConfig = field(default_factory=TwirlingConfig)

    # TODO Number of independent repetitions per parameter combo (for statistics)
    # repetitions: int = 3

    # Add more common configuration parameters as needed
