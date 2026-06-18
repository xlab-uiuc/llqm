"""
Quick Start Guide for PEC on Real IBM QPUs

This is a minimal example to get you started quickly with PEC mitigation.
"""

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Pauli
from pec_real_ibm_qpu import IBMPECRunner


def quick_start_example():
    """
    Minimal example: Run PEC on a Bell state circuit.
    
    This demonstrates the simplest possible usage of the PEC implementation.
    """
    
    # Step 1: Create your quantum circuit
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    
    # Step 2: Define what you want to measure (observable)
    # For Bell state, we measure ZZ which should be +1
    observable = SparsePauliOp([Pauli("ZZ")])
    
    # Step 3: Initialize the PEC runner with your IBM backend
    runner = IBMPECRunner(
        backend_name="ibm_kyoto",  # Change to your available backend
        token=None,  # Uses saved IBM credentials, or pass your token here
        verbose=True,
    )
    
    # Step 4: Run PEC mitigation
    mitigated, unmitigated, metadata = runner.execute_with_pec(
        circuit=circuit,
        observable=observable,
        shots=4096,
        max_overhead=50,
    )
    
    # Step 5: View results
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Expected (ideal):  1.0000")
    print(f"Unmitigated:       {unmitigated:.6f}")
    print(f"Mitigated (PEC):   {mitigated:.6f}")
    print(f"{'='*60}")
    print(f"\nError without PEC: {abs(1.0 - unmitigated):.6f}")
    print(f"Error with PEC:    {abs(1.0 - mitigated):.6f}")
    print(f"Improvement:       {(abs(1.0 - unmitigated) - abs(1.0 - mitigated)):.6f}")
    
    return mitigated, unmitigated, metadata


if __name__ == "__main__":
    print("\n" + "="*60)
    print("PEC QUICK START - Bell State Example")
    print("="*60)
    
    try:
        quick_start_example()
    except Exception as e:
        print(f"\nError: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure you have IBM Quantum credentials configured")
        print("2. Check that the backend name is correct and available")
        print("3. Ensure you have the required packages installed:")
        print("   - qiskit")
        print("   - qiskit-ibm-runtime")
        print("   - mitiq")

# Made with Bob
