"""
Probabilistic Error Cancellation (PEC) for Real IBM QPUs using Mitiq

This implementation addresses the challenge of running PEC on real IBM hardware
where we don't have direct access to the noise model. The solution:

1. Uses IBM's calibration data (gate errors from backend.properties()) to 
   approximate the noise as local depolarizing channels
2. Builds quasi-probability representations using Mitiq's analytical methods
3. Executes PEC-mitigated circuits on real IBM QPUs

Reference: https://github.com/unitaryfundation/mitiq/issues/2740
"""

from typing import Callable, List, Optional, Tuple
import functools
import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager

from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator
from qiskit_ibm_runtime import Session

from mitiq import pec
from mitiq.pec.representations.depolarizing import (
    represent_operation_with_local_depolarizing_noise,
)


class IBMPECRunner:
    """
    Run PEC mitigation on real IBM QPUs using Mitiq.
    
    This class handles:
    - Learning quasi-probability representations from IBM calibration data
    - Transpiling circuits to the backend's native gate set
    - Executing PEC-mitigated expectation values on real hardware
    """
    
    # Operations that should not be mitigated
    _SKIP_OPS = {"barrier", "measure", "reset", "delay", "snapshot"}
    
    def __init__(
        self,
        backend_name: str,
        token: Optional[str] = None,
        use_fractional_gates: bool = True,
        optimization_level: int = 1,
        verbose: bool = True,
    ):
        """
        Initialize the PEC runner for a specific IBM backend.
        
        Args:
            backend_name: Name of the IBM backend (e.g., "ibm_kyoto")
            token: IBM Quantum API token (if None, uses saved credentials)
            use_fractional_gates: Whether to use fractional gates on the backend
            optimization_level: Transpilation optimization level (0-3)
            verbose: Whether to print detailed information
        """
        self.backend_name = backend_name
        self.optimization_level = optimization_level
        self.verbose = verbose
        
        # Initialize IBM Quantum service
        if token:
            self.service = QiskitRuntimeService(token=token)
        else:
            self.service = QiskitRuntimeService()
        
        # Get the backend
        self.backend = self.service.backend(
            backend_name,
            use_fractional_gates=use_fractional_gates
        )
        
        # Get backend properties for error rates
        self.properties = self.backend.properties()
        
        if self.verbose:
            print(f"Initialized PEC runner for {backend_name}")
            print(f"Backend has {self.backend.num_qubits} qubits")
    
    def build_representations(
        self,
        transpiled_circuit: QuantumCircuit,
        fallback_1q_error: float = 1e-4,
        fallback_2q_error: float = 1e-2,
    ) -> List:
        """
        Build PEC representations from IBM calibration data.
        
        For each unique (gate, qubits) pair in the transpiled circuit, we:
        1. Look up the gate error from backend.properties()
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
            # This ensures qubit indices match the transpiled circuit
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
        Execute a circuit with PEC mitigation on the real IBM QPU.
        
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
            print(f"Executing PEC on {self.backend_name}")
            print(f"Circuit: {circuit.num_qubits} qubits, {len(circuit)} gates")
            print(f"Shots per circuit: {shots}")
            print(f"PEC samples: {num_samples}")
            print(f"{'='*60}")
        
        # Transpile circuit to backend's native gate set
        pm = generate_preset_pass_manager(
            backend=self.backend,
            optimization_level=self.optimization_level,
        )
        transpiled_circuit = pm.run(circuit)
        transpiled_observable = observable.apply_layout(transpiled_circuit.layout)
        
        if self.verbose:
            print(f"\nTranspiled circuit: {len(transpiled_circuit)} gates")
        
        # Build PEC representations from calibration data
        representations = self.build_representations(transpiled_circuit)
        
        # IMPORTANT: Create a single session for ALL PEC samples to minimize costs
        # Sessions are billed based on usage time, so keeping one session open
        # for all samples is more efficient than creating a new session per sample
        if self.verbose:
            print("\nOpening IBM Runtime Session for all PEC executions...")
        
        with Session(service=self.service, backend=self.backend) as session:
            estimator = Estimator(mode=session)
            estimator.options.default_shots = shots
            
            # Create executor function that uses the shared session
            def executor(qc: QuantumCircuit) -> float:
                """Execute a circuit and return expectation value.
                
                This executor reuses the session created in the outer scope,
                ensuring all PEC samples run within a single session for
                cost efficiency.
                """
                job = estimator.run([(qc, transpiled_observable)])
                result = job.result()[0]
                return float(result.data.evs)
            
            # Get unmitigated baseline
            if self.verbose:
                print("Running unmitigated baseline...")
            unmitigated_value = executor(transpiled_circuit)
            
            if self.verbose:
                print(f"Unmitigated value: {unmitigated_value:.6f}")
            
            # Run PEC mitigation (all samples within the same session)
            if self.verbose:
                print(f"\nRunning PEC with {num_samples} samples...")
            
            mitigated_value = pec.execute_with_pec(
                circuit=transpiled_circuit,
                executor=executor,
                representations=representations,
                num_samples=num_samples,
                random_state=random_state,
            )
        
        # Session automatically closes here when exiting the 'with' block
        
        if self.verbose:
            print(f"Mitigated value: {mitigated_value:.6f}")
            improvement = abs(mitigated_value - unmitigated_value)
            print(f"Absolute improvement: {improvement:.6f}")
        
        # Collect metadata
        metadata = {
            "backend": self.backend_name,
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


def create_bell_circuit() -> Tuple[QuantumCircuit, SparsePauliOp]:
    """Create a simple Bell state circuit for testing."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    
    # Measure ZZ observable (should be +1 for |00⟩ + |11⟩)
    from qiskit.quantum_info import Pauli
    observable = SparsePauliOp([Pauli("ZZ")])
    
    return qc, observable


def create_ghz_circuit(n: int = 3) -> Tuple[QuantumCircuit, SparsePauliOp]:
    """Create a GHZ state circuit."""
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    
    # Measure Z⊗Z⊗...⊗Z observable
    from qiskit.quantum_info import Pauli
    observable = SparsePauliOp([Pauli("Z" * n)])
    
    return qc, observable


def example_usage():
    """Example of using IBMPECRunner with a real IBM QPU."""
    
    # Initialize the PEC runner
    # Note: Make sure you have IBM Quantum credentials configured
    runner = IBMPECRunner(
        backend_name="ibm_kyoto",  # or any available backend
        optimization_level=1,
        verbose=True,
    )
    
    # Create a test circuit
    circuit, observable = create_bell_circuit()
    
    # Run PEC mitigation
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
    print(f"Unmitigated: {unmitigated:.6f}")
    print(f"Mitigated:   {mitigated:.6f}")
    print(f"Improvement: {abs(mitigated - unmitigated):.6f}")
    print(f"{'='*60}")
    
    return metadata


if __name__ == "__main__":
    # Run the example
    metadata = example_usage()

# Made with Bob
