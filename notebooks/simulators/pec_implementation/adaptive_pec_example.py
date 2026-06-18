"""
Example: Adaptive PEC with Early Stopping

This script demonstrates how to use adaptive PEC execution that can stop
early when a target fidelity threshold is reached, saving time and costs.
"""

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Pauli
import matplotlib.pyplot as plt

from pec_simulator_runner import SimulatorPECRunner
from pec_adaptive_runner import AdaptivePECRunner


def example_adaptive_pec_simulator():
    """Example of adaptive PEC with simulator."""
    
    print("\n" + "="*70)
    print("ADAPTIVE PEC EXAMPLE - Simulator Mode")
    print("="*70)
    
    # Create a Bell state circuit
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    
    observable = SparsePauliOp([Pauli("ZZ")])
    ideal_value = 1.0  # Known ideal value for Bell state
    
    # Initialize base runner (simulator)
    base_runner = SimulatorPECRunner(
        fake_backend_name="fake_kyoto",
        verbose=False,  # Set to False to reduce output
    )
    
    # Wrap with adaptive runner
    adaptive_runner = AdaptivePECRunner(
        base_runner=base_runner,
        verbose=True,
    )
    
    # Run adaptive PEC with early stopping
    result = adaptive_runner.execute_with_adaptive_pec(
        circuit=circuit,
        observable=observable,
        shots=4096,
        max_samples=100,  # Maximum samples if no early stopping
        batch_size=10,  # Check convergence every 10 samples
        target_fidelity=0.95,  # Stop when fidelity reaches 95%
        ideal_value=ideal_value,  # Known ideal value
        convergence_threshold=0.01,  # Or stop if change < 0.01
        min_samples=20,  # Minimum samples before allowing early stop
        random_state=42,
    )
    
    # Display results
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(f"Expected (ideal):     {ideal_value:.6f}")
    print(f"Unmitigated:          {result.unmitigated_value:.6f}")
    print(f"Mitigated (PEC):      {result.mitigated_value:.6f}")
    print(f"\nSamples used:         {result.samples_used}/{result.max_samples}")
    print(f"Converged:            {result.converged}")
    
    if result.converged:
        print(f"Convergence iteration: {result.convergence_iteration}")
        savings = (result.max_samples - result.samples_used) / result.max_samples * 100
        print(f"Samples saved:        {result.max_samples - result.samples_used} ({savings:.1f}%)")
        print(f"\n💰 Cost savings: {savings:.1f}% fewer circuit executions!")
    
    print("="*70)
    
    # Plot convergence
    plot_convergence(result)
    
    return result


def plot_convergence(result):
    """Plot convergence history."""
    history = result.history
    samples = [h['samples'] for h in history]
    mitigated_vals = [h['mitigated_value'] for h in history]
    fidelities = [h['fidelity'] for h in history if h['fidelity'] is not None]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Convergence of mitigated value
    ax1.plot(samples, mitigated_vals, 'b-o', label='Mitigated value', linewidth=2, markersize=6)
    if result.ideal_value is not None:
        ax1.axhline(y=result.ideal_value, color='g', linestyle='--', 
                   label='Ideal value', linewidth=2)
    ax1.axhline(y=result.unmitigated_value, color='r', linestyle='--', 
               label='Unmitigated', linewidth=2)
    
    if result.converged and result.convergence_iteration is not None:
        conv_sample = samples[result.convergence_iteration - 1]
        ax1.axvline(x=conv_sample, color='orange', linestyle=':', 
                   label=f'Converged at {conv_sample} samples', linewidth=2)
    
    ax1.set_xlabel('Number of PEC Samples', fontsize=12)
    ax1.set_ylabel('Expectation Value', fontsize=12)
    ax1.set_title('PEC Convergence', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Fidelity over samples
    if fidelities:
        ax2.plot(samples[:len(fidelities)], fidelities, 'g-o', linewidth=2, markersize=6)
        if result.target_threshold:
            ax2.axhline(y=result.target_threshold, color='r', linestyle='--', 
                       label=f'Target: {result.target_threshold:.2f}', linewidth=2)
        if result.converged and result.convergence_iteration is not None:
            conv_sample = samples[result.convergence_iteration - 1]
            ax2.axvline(x=conv_sample, color='orange', linestyle=':', 
                       label='Converged', linewidth=2)
        ax2.set_xlabel('Number of PEC Samples', fontsize=12)
        ax2.set_ylabel('Fidelity', fontsize=12)
        ax2.set_title('Fidelity vs Samples', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.savefig('adaptive_pec_convergence.png', dpi=150, bbox_inches='tight')
    print("\n📊 Convergence plot saved as 'adaptive_pec_convergence.png'")
    plt.show()
    
    # Print convergence table
    print("\n" + "="*70)
    print("CONVERGENCE HISTORY")
    print("="*70)
    print(f"{'Iter':<6} {'Samples':<8} {'Mitigated':<12} {'Fidelity':<10} {'Change':<10}")
    print("-" * 70)
    for h in history:
        fid_str = f"{h['fidelity']:.4f}" if h['fidelity'] is not None else "N/A"
        change_str = f"{h['change']:.6f}" if h['change'] is not None else "N/A"
        print(f"{h['iteration']:<6} {h['samples']:<8} {h['mitigated_value']:<12.6f} "
              f"{fid_str:<10} {change_str:<10}")
    print("="*70)


def example_comparison():
    """Compare standard PEC vs adaptive PEC."""
    
    print("\n" + "="*70)
    print("COMPARISON: Standard PEC vs Adaptive PEC")
    print("="*70)
    
    # Create circuit
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    
    observable = SparsePauliOp([Pauli("ZZZ")])
    ideal_value = 1.0
    
    # Base runner
    base_runner = SimulatorPECRunner(
        fake_backend_name="fake_kyoto",
        verbose=False,
    )
    
    # Standard PEC (runs all samples)
    print("\n1. Standard PEC (runs all 100 samples)...")
    standard_mitigated, standard_unmitigated, standard_metadata = base_runner.execute_with_pec(
        circuit=circuit,
        observable=observable,
        shots=4096,
        num_samples=100,
        random_state=42,
    )
    
    # Adaptive PEC (may stop early)
    print("\n2. Adaptive PEC (stops early if converged)...")
    adaptive_runner = AdaptivePECRunner(base_runner=base_runner, verbose=True)
    adaptive_result = adaptive_runner.execute_with_adaptive_pec(
        circuit=circuit,
        observable=observable,
        shots=4096,
        max_samples=100,
        batch_size=10,
        target_fidelity=0.95,
        ideal_value=ideal_value,
        convergence_threshold=0.01,
        min_samples=20,
        random_state=42,
    )
    
    # Compare results
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    print(f"{'Method':<20} {'Samples':<10} {'Mitigated':<12} {'Error':<10}")
    print("-" * 70)
    
    standard_error = abs(ideal_value - standard_mitigated)
    adaptive_error = abs(ideal_value - adaptive_result.mitigated_value)
    
    print(f"{'Standard PEC':<20} {100:<10} {standard_mitigated:<12.6f} {standard_error:<10.6f}")
    print(f"{'Adaptive PEC':<20} {adaptive_result.samples_used:<10} "
          f"{adaptive_result.mitigated_value:<12.6f} {adaptive_error:<10.6f}")
    
    savings = (100 - adaptive_result.samples_used) / 100 * 100
    print(f"\n💰 Adaptive PEC saved {100 - adaptive_result.samples_used} samples ({savings:.1f}%)")
    print(f"📊 Error difference: {abs(standard_error - adaptive_error):.6f}")
    print("="*70)


if __name__ == "__main__":
    # Run adaptive PEC example
    result = example_adaptive_pec_simulator()
    
    # Run comparison
    print("\n\n")
    example_comparison()
    
    print("\n" + "="*70)
    print("KEY BENEFITS OF ADAPTIVE PEC:")
    print("="*70)
    print("✓ Stops early when target fidelity is reached")
    print("✓ Saves time and computational resources")
    print("✓ Reduces costs on real QPUs")
    print("✓ Provides convergence monitoring")
    print("✓ Same or better accuracy with fewer samples")
    print("="*70)

# Made with Bob
