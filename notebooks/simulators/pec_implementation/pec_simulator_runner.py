"""
PEC Runner for Local Simulators (Testing without Real QPU)

This is a simulator-based version of the PEC runner that allows you to test
PEC mitigation locally before running on real IBM hardware. It uses:
- AerSimulator with noise models from FakeBackends
- No IBM Quantum API token required
- Faster execution for development and testing

Once you've validated your circuits with this simulator, you can switch to
the real QPU version (pec_real_ibm_qpu.py) with minimal code changes.
"""

from typing import List, Optional, Tuple
import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager

from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
from qiskit_ibm_runtime import EstimatorV2 as Estimator

from mitiq import pec
from mitiq.pec.representations.depolarizing import (
    represent_operation_with_local_depolarizing_noise,
)


class SimulatorPECRunner:
    """
    Run PEC mitigation on local noisy simulators using Mitiq.
    
    This class provides the same interface as IBMPECRunner but uses
    local simulators with noise models from FakeBackends, allowing
    you to test PEC without consuming IBM Quantum credits.
    """
    
    # Operations that should not be mitigated
    _SKIP_OPS = {"barrier", "measure", "reset", "delay", "snapshot"}
    
    def __init__(
        self,
        fake_backend_name: str = "fake_kyoto",
        optimization_level: int = 1,
        verbose: bool = True,
    ):
        """
        Initialize the PEC runner for a local simulator.
        
        Args:
            fake_backend_name: Name of the fake backend to use for noise model
                              (e.g., "fake_kyoto", "fake_sherbrooke", "fake_brisbane")
            optimization_level: Transpilation optimization level (0-3)
            verbose: Whether to print detailed information
        """
        self.backend_name = fake_backend_name
        self.optimization_level = optimization_level
        self.verbose = verbose
        
        # Get the fake backend
        provider = FakeProviderForBackendV2()
        available_backends = {be.name: be for be in provider.backends()}
        
        if fake_backend_name not in available_backends:
            if self.verbose:
                print(f"Available fake backends: {list(available_backends.keys())}")
            raise ValueError(f"Fake backend '{fake_backend_name}' not found")
        
        self.fake_backend = available_backends[fake_backend_name]
        
        # Extract noise model
        self.noise_model = NoiseModel.from_backend(self.fake_backend)
        
        # Create noisy simulator
        self.backend = AerSimulator(noise_model=self.noise_model)
        
        # Get backend properties for error rates
        self.properties = self.fake_backend.properties()
        
        if self.verbose:
            print(f"Initialized PEC runner with {fake_backend_name}")
            print(f"Backend has {self.fake_backend.num_qubits} qubits")
            print(f"Using local AerSimulator with noise model")
    
    def build_representations(
        self,
        transpiled_circuit: QuantumCircuit,
        fallback_1q_error: float = 1e-4,
        fallback_2q_error: float = 1e-2,
    ) -> List:
        """
        Build PEC representations from fake backend calibration data.
        
        For each unique (gate, qubits) pair in the transpiled circuit, we:
        1. Look up the gate error from fake backend properties
        2. Approximate the noise as a local depolarizing channel
        3. Build a quasi-probability representation using Mitiq
        
        Args:
            transpiled_circuit: Circuit transpiled to backend's native gates
            fallback_1q_error: Default error for 1-qubit gates without calibration
            fallback_2q_error: Default error for 2-qubit gates without calibration
            
        Returns:
            List of OperationRepresentation objects for PEC
        """
        cache = {}
        representations = []
        
        # Map circuit qubits to integer indices
        qubit_to_index = {q: i for i, q in enumerate(transpiled_circuit.qubits)}
        num_qubits = transpiled_circuit.num_qubits
        
        if self.verbose:
            print(f"\nBuilding PEC representations for {num_qubits}-qubit circuit...")
        
        for instr in transpiled_circuit.data:
            op = instr.operation
            name = op.name
            
            # Skip non-unitary operations
            if name in self._SKIP_OPS:
                continue
            
            # Get physical qubit indices
            phys_qubits = tuple(qubit_to_index[q] for q in instr.qubits)
            
            # Create cache key (gate name, qubits, parameters)
            params_key = tuple(np.round(op.params, 10)) if op.params else ()
            key = (name, phys_qubits, params_key)
            
            # Skip if already processed
            if key in cache:
                continue
            
            # Look up gate error from calibration data
            try:
                error_rate = self.properties.gate_error(name, list(phys_qubits))
            except Exception:
                error_rate = None
            
            # Use fallback if no calibration data available
            if error_rate is None or not (0.0 <= error_rate < 1.0):
                error_rate = (
                    fallback_2q_error if len(phys_qubits) >= 2 
                    else fallback_1q_error
                )
                if self.verbose:
                    print(f"  [warn] No calibration for {name}{phys_qubits}, "
                          f"using fallback ε={error_rate:.5g}")
            
            # Build a single-operation circuit on the full register
            single_op_circ = QuantumCircuit(num_qubits)
            single_op_circ.append(op, instr.qubits)
            
            # Create quasi-probability representation
            rep = represent_operation_with_local_depolarizing_noise(
                ideal_operation=single_op_circ,
                noise_level=error_rate,
            )
            
            cache[key] = rep
            representations.append(rep)
            
            if self.verbose:
                print(f"  ✓ {name}{phys_qubits}  ε={error_rate:.5g}")
        
        if self.verbose:
            print(f"\nTotal unique representations: {len(representations)}")
        
        return representations
    
    def execute_with_pec(
        self,
        circuit: QuantumCircuit,
        observable: SparsePauliOp,
        shots: int = 4096,
        num_samples: Optional[int] = None,
        max_overhead: int = 50,
        random_state: Optional[int] = None,
    ) -> Tuple[float, float, dict]:
        """
        Execute a circuit with PEC mitigation on the local simulator.
        
        Args:
            circuit: Quantum circuit to execute (will be transpiled)
            observable: Observable to measure (SparsePauliOp)
            shots: Number of shots per circuit execution
            num_samples: Number of PEC samples (if None, uses max_overhead * shots)
            max_overhead: Maximum sampling overhead if num_samples not specified
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (mitigated_value, unmitigated_value, metadata)
        """
        # Set num_samples if not provided
        if num_samples is None:
            num_samples = max_overhead * shots
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Executing PEC on {self.backend_name} (simulator)")
            print(f"Circuit: {circuit.num_qubits} qubits, {len(circuit)} gates")
            print(f"Shots per circuit: {shots}")
            print(f"PEC samples: {num_samples}")
            print(f"{'='*60}")
        
        # Transpile circuit to backend's native gate set
        pm = generate_preset_pass_manager(
            backend=self.fake_backend,
            optimization_level=self.optimization_level,
        )
        transpiled_circuit = pm.run(circuit)
        transpiled_observable = observable.apply_layout(transpiled_circuit.layout)
        
        if self.verbose:
            print(f"\nTranspiled circuit: {len(transpiled_circuit)} gates")
        
        # Build PEC representations from calibration data
        representations = self.build_representations(transpiled_circuit)
        
        # Create estimator for the noisy simulator
        # Note: For simulators, we don't need sessions
        estimator = Estimator(mode=self.backend)
        estimator.options.default_shots = shots
        
        # Create executor function for Mitiq
        def executor(qc: QuantumCircuit) -> float:
            """Execute a circuit and return expectation value."""
            job = estimator.run([(qc, transpiled_observable)])
            result = job.result()[0]
            return float(result.data.evs)
        
        # Get unmitigated baseline
        if self.verbose:
            print("\nRunning unmitigated baseline...")
        unmitigated_value = executor(transpiled_circuit)
        
        if self.verbose:
            print(f"Unmitigated value: {unmitigated_value:.6f}")
        
        # Run PEC mitigation
        if self.verbose:
            print(f"\nRunning PEC with {num_samples} samples...")
        
        mitigated_value = pec.execute_with_pec(
            circuit=transpiled_circuit,
            executor=executor,
            representations=representations,
            num_samples=num_samples,
            random_state=random_state,
        )
        
        if self.verbose:
            print(f"Mitigated value: {mitigated_value:.6f}")
            improvement = abs(mitigated_value - unmitigated_value)
            print(f"Absolute improvement: {improvement:.6f}")
        
        # Collect metadata
        metadata = {
            "backend": self.backend_name,
            "backend_type": "simulator",
            "num_qubits": circuit.num_qubits,
            "circuit_depth": len(circuit),
            "transpiled_depth": len(transpiled_circuit),
            "shots_per_circuit": shots,
            "num_pec_samples": num_samples,
            "num_representations": len(representations),
            "unmitigated_value": unmitigated_value,
            "mitigated_value": mitigated_value,
        }
        
        return mitigated_value, unmitigated_value, metadata


def list_available_fake_backends():
    """List all available fake backends for testing."""
    provider = FakeProviderForBackendV2()
    backends = [be.name for be in provider.backends()]
    print("Available fake backends:")
    for name in sorted(backends):
        print(f"  - {name}")
    return backends


# Example usage
if __name__ == "__main__":
    from qiskit.quantum_info import Pauli
    
    print("Available fake backends:")
    list_available_fake_backends()
    
    # Create a simple Bell state circuit
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    
    observable = SparsePauliOp([Pauli("ZZ")])
    
    # Run PEC on simulator
    runner = SimulatorPECRunner(
        fake_backend_name="fake_kyoto",
        verbose=True,
    )
    
    mitigated, unmitigated, metadata = runner.execute_with_pec(
        circuit=circuit,
        observable=observable,
        shots=4096,
        max_overhead=50,
        random_state=42,
    )
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Expected (ideal):  1.0000")
    print(f"Unmitigated:       {unmitigated:.6f}")
    print(f"Mitigated (PEC):   {mitigated:.6f}")
    print(f"{'='*60}")

# Made with Bob
