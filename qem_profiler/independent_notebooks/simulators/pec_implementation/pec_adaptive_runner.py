"""
Adaptive PEC Runner with Early Stopping

This module extends the PEC runners with adaptive execution that can stop
early when a target fidelity threshold is reached, saving time and costs.

Key features:
- Incremental PEC sampling with convergence checking
- Early stopping when target fidelity is achieved
- Progress monitoring and statistics
- Works with both simulator and real QPU backends
"""

from typing import Optional, Tuple, Callable, Dict, List
import numpy as np
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from pec_real_ibm_qpu import IBMPECRunner
from pec_simulator_runner import SimulatorPECRunner


@dataclass
class AdaptivePECResult:
    """Results from adaptive PEC execution."""
    mitigated_value: float
    unmitigated_value: float
    samples_used: int
    max_samples: int
    converged: bool
    convergence_iteration: Optional[int]
    target_threshold: Optional[float]
    ideal_value: Optional[float]
    history: List[Dict]
    metadata: Dict


class AdaptivePECRunner:
    """
    Adaptive PEC execution with early stopping.
    
    This wrapper adds adaptive sampling to PEC runners, allowing execution
    to stop early when a target fidelity threshold is reached or when
    the estimate has converged.
    """
    
    def __init__(
        self,
        base_runner,  # IBMPECRunner or SimulatorPECRunner
        verbose: bool = True,
    ):
        """
        Initialize adaptive PEC runner.
        
        Args:
            base_runner: An instance of IBMPECRunner or SimulatorPECRunner
            verbose: Whether to print progress information
        """
        self.base_runner = base_runner
        self.verbose = verbose
    
    def execute_with_adaptive_pec(
        self,
        circuit: QuantumCircuit,
        observable: SparsePauliOp,
        shots: int = 4096,
        max_samples: int = 100,
        batch_size: int = 10,
        target_fidelity: Optional[float] = None,
        ideal_value: Optional[float] = None,
        convergence_threshold: float = 0.01,
        min_samples: int = 20,
        random_state: Optional[int] = None,
    ) -> AdaptivePECResult:
        """
        Execute PEC with adaptive sampling and early stopping.
        
        Args:
            circuit: Quantum circuit to execute
            observable: Observable to measure
            shots: Shots per circuit execution
            max_samples: Maximum number of PEC samples
            batch_size: Number of samples per batch (check convergence after each batch)
            target_fidelity: Target fidelity to achieve (0-1). If provided with ideal_value,
                           stops when |mitigated - ideal| / |ideal| < (1 - target_fidelity)
            ideal_value: Known ideal expectation value (for fidelity calculation)
            convergence_threshold: Stop if change between batches < this threshold
            min_samples: Minimum samples before allowing early stopping
            random_state: Random seed for reproducibility
            
        Returns:
            AdaptivePECResult with execution details and history
        """
        if self.verbose:
            print(f"\n{'='*70}")
            print("ADAPTIVE PEC EXECUTION")
            print(f"{'='*70}")
            print(f"Max samples: {max_samples}")
            print(f"Batch size: {batch_size}")
            print(f"Min samples: {min_samples}")
            if target_fidelity is not None and ideal_value is not None:
                print(f"Target fidelity: {target_fidelity:.4f}")
                print(f"Ideal value: {ideal_value:.6f}")
            print(f"Convergence threshold: {convergence_threshold}")
            print(f"{'='*70}\n")
        
        # Get unmitigated baseline
        if self.verbose:
            print("Getting unmitigated baseline...")
        
        # We need to manually transpile and get the unmitigated value
        from qiskit.transpiler import generate_preset_pass_manager
        
        if hasattr(self.base_runner, 'fake_backend'):
            backend = self.base_runner.fake_backend
        else:
            backend = self.base_runner.backend
        
        pm = generate_preset_pass_manager(
            backend=backend,
            optimization_level=self.base_runner.optimization_level,
        )
        transpiled_circuit = pm.run(circuit)
        transpiled_observable = observable.apply_layout(transpiled_circuit.layout)
        
        # Build representations
        representations = self.base_runner.build_representations(transpiled_circuit)
        
        # Create executor
        if hasattr(self.base_runner, 'service'):
            # Real QPU with session
            from qiskit_ibm_runtime import Session, EstimatorV2 as Estimator
            
            session = Session(service=self.base_runner.service, backend=self.base_runner.backend)
            estimator = Estimator(mode=session)
            estimator.options.default_shots = shots
            
            def executor(qc: QuantumCircuit) -> float:
                job = estimator.run([(qc, transpiled_observable)])
                result = job.result()[0]
                return float(result.data.evs)
        else:
            # Simulator
            from qiskit_ibm_runtime import EstimatorV2 as Estimator
            
            estimator = Estimator(mode=self.base_runner.backend)
            estimator.options.default_shots = shots
            
            def executor(qc: QuantumCircuit) -> float:
                job = estimator.run([(qc, transpiled_observable)])
                result = job.result()[0]
                return float(result.data.evs)
        
        # Get unmitigated value
        unmitigated_value = executor(transpiled_circuit)
        
        if self.verbose:
            print(f"Unmitigated value: {unmitigated_value:.6f}\n")
        
        # Adaptive PEC execution
        history = []
        total_samples = 0
        converged = False
        convergence_iteration = None
        
        # Import PEC sampling function
        from mitiq.pec import execute_with_pec
        
        if random_state is not None:
            np.random.seed(random_state)
        
        previous_estimate = None
        
        for iteration in range(0, max_samples, batch_size):
            current_batch_size = min(batch_size, max_samples - total_samples)
            total_samples += current_batch_size
            
            if self.verbose:
                print(f"Iteration {iteration // batch_size + 1}: "
                      f"Running {current_batch_size} samples "
                      f"(total: {total_samples}/{max_samples})...")
            
            # Run PEC for this batch
            mitigated_value = execute_with_pec(
                circuit=transpiled_circuit,
                executor=executor,
                representations=representations,
                num_samples=total_samples,  # Cumulative samples
                random_state=random_state,
            )
            
            # Calculate metrics
            improvement = abs(mitigated_value - unmitigated_value)
            
            fidelity = None
            if ideal_value is not None:
                error = abs(mitigated_value - ideal_value)
                relative_error = error / abs(ideal_value) if ideal_value != 0 else error
                fidelity = 1.0 - relative_error
            
            # Check convergence
            change = None
            if previous_estimate is not None:
                change = abs(mitigated_value - previous_estimate)
            
            # Record history
            history.append({
                'iteration': iteration // batch_size + 1,
                'samples': total_samples,
                'mitigated_value': mitigated_value,
                'improvement': improvement,
                'fidelity': fidelity,
                'change': change,
            })
            
            if self.verbose:
                print(f"  Mitigated value: {mitigated_value:.6f}")
                print(f"  Improvement: {improvement:.6f}")
                if fidelity is not None:
                    print(f"  Fidelity: {fidelity:.4f}")
                if change is not None:
                    print(f"  Change from previous: {change:.6f}")
            
            # Check early stopping conditions
            if total_samples >= min_samples:
                # Check fidelity threshold
                if target_fidelity is not None and ideal_value is not None and fidelity is not None:
                    if fidelity >= target_fidelity:
                        converged = True
                        convergence_iteration = iteration // batch_size + 1
                        if self.verbose:
                            print(f"\n✓ Target fidelity {target_fidelity:.4f} achieved!")
                            print(f"  Stopping early at {total_samples} samples")
                        break
                
                # Check convergence
                if change is not None and change < convergence_threshold:
                    converged = True
                    convergence_iteration = iteration // batch_size + 1
                    if self.verbose:
                        print(f"\n✓ Converged (change < {convergence_threshold})")
                        print(f"  Stopping early at {total_samples} samples")
                    break
            
            previous_estimate = mitigated_value
            
            if self.verbose:
                print()
        
        # Close session if using real QPU
        if hasattr(self.base_runner, 'service'):
            session.close()
        
        if self.verbose:
            print(f"{'='*70}")
            print("ADAPTIVE PEC COMPLETE")
            print(f"{'='*70}")
            print(f"Samples used: {total_samples}/{max_samples}")
            print(f"Converged: {converged}")
            if converged:
                print(f"Convergence iteration: {convergence_iteration}")
            print(f"Final mitigated value: {mitigated_value:.6f}")
            print(f"Unmitigated value: {unmitigated_value:.6f}")
            if fidelity is not None:
                print(f"Final fidelity: {fidelity:.4f}")
            savings = (max_samples - total_samples) / max_samples * 100
            print(f"Samples saved: {max_samples - total_samples} ({savings:.1f}%)")
            print(f"{'='*70}\n")
        
        return AdaptivePECResult(
            mitigated_value=mitigated_value,
            unmitigated_value=unmitigated_value,
            samples_used=total_samples,
            max_samples=max_samples,
            converged=converged,
            convergence_iteration=convergence_iteration,
            target_threshold=target_fidelity,
            ideal_value=ideal_value,
            history=history,
            metadata={
                'backend': self.base_runner.backend_name,
                'batch_size': batch_size,
                'min_samples': min_samples,
                'convergence_threshold': convergence_threshold,
            }
        )


# Example usage
if __name__ == "__main__":
    from qiskit.quantum_info import Pauli
    
    # Create a Bell state circuit
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    
    observable = SparsePauliOp([Pauli("ZZ")])
    ideal_value = 1.0  # Perfect Bell state
    
    # Use simulator for testing
    base_runner = SimulatorPECRunner(
        fake_backend_name="fake_kyoto",
        verbose=False,
    )
    
    # Wrap with adaptive runner
    adaptive_runner = AdaptivePECRunner(
        base_runner=base_runner,
        verbose=True,
    )
    
    # Run with adaptive PEC
    result = adaptive_runner.execute_with_adaptive_pec(
        circuit=circuit,
        observable=observable,
        shots=4096,
        max_samples=100,
        batch_size=10,
        target_fidelity=0.95,  # Stop when fidelity reaches 95%
        ideal_value=ideal_value,
        convergence_threshold=0.01,
        min_samples=20,
        random_state=42,
    )
    
    print(f"\nFinal Results:")
    print(f"  Mitigated: {result.mitigated_value:.6f}")
    print(f"  Unmitigated: {result.unmitigated_value:.6f}")
    print(f"  Samples used: {result.samples_used}/{result.max_samples}")
    print(f"  Converged: {result.converged}")

# Made with Bob
