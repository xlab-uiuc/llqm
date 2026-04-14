"""
Global configuration dataclasses for the QEM Profiler framework.

Every configurable aspect of an experiment is captured here so that
runs are fully reproducible from a single config object / YAML file.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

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

class BackendType:
    """Supported backend types."""
    class IBM(str, Enum):
        """Supported IBM backend types."""
        REAL_IBM = "real_ibm"               # Live IBM Quantum hardware
        FAKE_IBM = "fake_ibm"               # qiskit-ibm-runtime FakeBackend (local noisy sim)
        AER_FROM_NOISE = "aer_from_noise"   # AerSimulator seeded with a real device's noise model
        IDEAL = "ideal"                     # Noiseless AerSimulator (statevector / qasm)        

class QEMTechnique:
    """Supported quantum error mitigation techniques."""
    class ZeroNoiseExtrapolation(str, Enum):
        """Supported zero-noise extrapolation (ZNE) implementations."""
        IBM = "ibm"                         # IBM Quantum's ZNE implementation (real backends only)
        MITIQ = "mitiq"                     # Mitiq's ZNE implementation (all backends)

    class ProbabilisticErrorCancellation(str, Enum):
        """Supported probabilistic error cancellation (PEC) implementations."""
        IBM = "ibm"                         # IBM Quantum's PEC implementation (real backends only)
        MITIQ = "mitiq"                     # Mitiq's PEC implementation (all backends) 
    
    class PropagatedNoiseAbsorption(str, Enum):
        """Supported propagated noise absorption (PNA) implementations."""
        IBM = "ibm"                         # IBM Quantum's PNA implementation

# -- Problem generator config --

@dataclass
class ProblemConfig:
    """Describes *what* quantum program to generate."""
    problem_type: WorkloadType = WorkloadType.Application.TROTTER
    num_qubits: int = 30
    depth: int | None = 10                # Circuit depth hint; None = use problem default
    num_layers: int | None = 10           # For variational circuits (VQE / QAOA)

    # Observables
    # If None, the generator picks sensible defaults for the problem type.
    # Otherwise supply a list of Pauli strings (e.g. ["ZZI", "IXZ", ...]) to specify the observables to measure.
    # Each string is associated with a complex coefficient (e.g. {"ZZI": 1.0, "IXZ": 0.5 - 0.5j}) to support linear combinations of Paulis.
    observables: dict[str, complex] | None = None

    # Mirror Circuit transformation
    # Append inverse so ideal output state is |0>^n
    generate_mirror: bool = False

    # Add more as needed


# -- Backend config --

@dataclass
class BackendConfig:
    """Describes *where* to run the experiment."""
    backend_type: BackendType = BackendType.IBM.FAKE_IBM

    backend_name: str | None = None       # e.g. "ibm_fez" for real IBM backend, or "FakeFez" for fake backend
    use_fractional_gates: bool = False    # Whether to use fractional gates

    # Required for real IBM backends; optional for fake backends (ignored if backend doesn't require it)
    # Also needed for fetching noise models from real backends to use with AerSimulator
    ibm_token: str | None = None

    # Add more as needed (e.g. IBMQ account credentials, Aer simulator options, etc.)
    apikey: str | None = None              # API key for IBM Quantum account (if needed for backend access)

    # Number of iterations to run
    shots: int = 4096

    # Transpilation
    optimization_level: int = 3           # Qiskit transpiler optimization level (0-3)
    # TODO: Allow specifying a custom PassManager for advanced transpilation control