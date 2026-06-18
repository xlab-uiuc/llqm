"""
Example: Running PEC on Arbitrary Qiskit Circuits with Real IBM QPUs

This script demonstrates how to use the IBMPECRunner class to run
Probabilistic Error Cancellation on any arbitrary Qiskit circuit
with real IBM quantum hardware.
"""

import os
from pathlib import Path
import json
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Pauli

# Import the PEC runner
import sys
sys.path.append(str(Path(__file__).parent))
from pec_real_ibm_qpu import IBMPECRunner


def load_api_key():
    """Load IBM API key from apikey.json file."""
    cwd = Path.cwd()
    apikey_path = cwd.parent.parent / "apikey.json"
    
    if apikey_path.exists():
        with open(apikey_path, "r") as f:
            data = json.load(f)
        return data.get("apikey")
    
    # Fallback to environment variable
    return os.environ.get("IBM_APIKEY")


def example_1_bell_state():
    """Example 1: Simple Bell state circuit."""
    print("\n" + "="*70)
    print("EXAMPLE 1: Bell State Circuit")
    print("="*70)
    
    # Create Bell state circuit
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    
    # Observable: ZZ (should be +1 for perfect Bell state)
    observable = SparsePauliOp([Pauli("ZZ")])
    
    # Load API key
    token = load_api_key()
    
    # Initialize PEC runner
    runner = IBMPECRunner(
        backend_name="ibm_kyoto",  # Change to your available backend
        token=token,
        optimization_level=1,
        verbose=True,
    )
    
    # Run PEC
    mitigated, unmitigated, metadata = runner.execute_with_pec(
        circuit=circuit,
        observable=observable,
        shots=4096,
        max_overhead=50,
        random_state=42,
    )
    
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    print(f"Expected value:  1.0000")
    print(f"Unmitigated:     {unmitigated:.6f}")
    print(f"Mitigated (PEC): {mitigated:.6f}")
    print(f"Error reduction: {abs(1.0 - unmitigated) - abs(1.0 - mitigated):.6f}")
    print(f"{'='*70}\n")
    
    return metadata


def example_2_ghz_state():
    """Example 2: 3-qubit GHZ state."""
    print("\n" + "="*70)
    print("EXAMPLE 2: 3-Qubit GHZ State")
    print("="*70)
    
    # Create GHZ state
    n = 3
    circuit = QuantumCircuit(n)
    circuit.h(0)
    for i in range(n - 1):
        circuit.cx(i, i + 1)
    
    # Observable: ZZZ (should be +1 for perfect GHZ state)
    observable = SparsePauliOp([Pauli("Z" * n)])
    
    # Load API key
    token = load_api_key()
    
    # Initialize PEC runner
    runner = IBMPECRunner(
        backend_name="ibm_kyoto",
        token=token,
        optimization_level=1,
        verbose=True,
    )
    
    # Run PEC
    mitigated, unmitigated, metadata = runner.execute_with_pec(
        circuit=circuit,
        observable=observable,
        shots=4096,
        max_overhead=30,
        random_state=42,
    )
    
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    print(f"Expected value:  1.0000")
    print(f"Unmitigated:     {unmitigated:.6f}")
    print(f"Mitigated (PEC): {mitigated:.6f}")
    print(f"Error reduction: {abs(1.0 - unmitigated) - abs(1.0 - mitigated):.6f}")
    print(f"{'='*70}\n")
    
    return metadata


def example_3_custom_circuit():
    """Example 3: Custom arbitrary circuit."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Custom Arbitrary Circuit")
    print("="*70)
    
    # Create a custom circuit with various gates
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.rx(0.5, 1)
    circuit.ry(0.3, 2)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.rz(0.7, 0)
    circuit.h(2)
    
    # Observable: measure average Z on all qubits
    id_pauli = Pauli("I" * 3)
    observable = SparsePauliOp([id_pauli.dot(Pauli("Z"), [i]) for i in range(3)]) / 3
    
    # Load API key
    token = load_api_key()
    
    # Initialize PEC runner
    runner = IBMPECRunner(
        backend_name="ibm_kyoto",
        token=token,
        optimization_level=1,
        verbose=True,
    )
    
    # Run PEC
    mitigated, unmitigated, metadata = runner.execute_with_pec(
        circuit=circuit,
        observable=observable,
        shots=4096,
        max_overhead=40,
        random_state=42,
    )
    
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    print(f"Unmitigated:     {unmitigated:.6f}")
    print(f"Mitigated (PEC): {mitigated:.6f}")
    print(f"Improvement:     {abs(mitigated - unmitigated):.6f}")
    print(f"{'='*70}\n")
    
    return metadata


def example_4_from_qasm():
    """Example 4: Load circuit from QASM file."""
    print("\n" + "="*70)
    print("EXAMPLE 4: Circuit from QASM File")
    print("="*70)
    
    # Load a QASM file (example from the repo)
    qasm_path = Path(__file__).parent.parent.parent / "qem_profiler" / "test" / "vqe_n4.qasm"
    
    if not qasm_path.exists():
        print(f"QASM file not found at {qasm_path}")
        print("Skipping this example.")
        return None
    
    # Load circuit from QASM
    circuit = QuantumCircuit.from_qasm_file(str(qasm_path))
    
    # Create an observable (measure all Z)
    n = circuit.num_qubits
    observable = SparsePauliOp([Pauli("Z" * n)])
    
    # Load API key
    token = load_api_key()
    
    # Initialize PEC runner
    runner = IBMPECRunner(
        backend_name="ibm_kyoto",
        token=token,
        optimization_level=1,
        verbose=True,
    )
    
    # Run PEC
    mitigated, unmitigated, metadata = runner.execute_with_pec(
        circuit=circuit,
        observable=observable,
        shots=4096,
        max_overhead=30,
        random_state=42,
    )
    
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    print(f"Unmitigated:     {unmitigated:.6f}")
    print(f"Mitigated (PEC): {mitigated:.6f}")
    print(f"Improvement:     {abs(mitigated - unmitigated):.6f}")
    print(f"{'='*70}\n")
    
    return metadata


def run_arbitrary_circuit(circuit: QuantumCircuit, observable: SparsePauliOp, 
                         backend_name: str = "ibm_kyoto", shots: int = 4096,
                         max_overhead: int = 50):
    """
    Generic function to run PEC on any arbitrary circuit.
    
    Args:
        circuit: The quantum circuit to execute
        observable: The observable to measure (SparsePauliOp)
        backend_name: Name of the IBM backend to use
        shots: Number of shots per circuit execution
        max_overhead: Maximum PEC sampling overhead
        
    Returns:
        Tuple of (mitigated_value, unmitigated_value, metadata)
    """
    # Load API key
    token = load_api_key()
    
    # Initialize PEC runner
    runner = IBMPECRunner(
        backend_name=backend_name,
        token=token,
        optimization_level=1,
        verbose=True,
    )
    
    # Run PEC
    return runner.execute_with_pec(
        circuit=circuit,
        observable=observable,
        shots=shots,
        max_overhead=max_overhead,
        random_state=42,
    )


if __name__ == "__main__":
    # Run examples
    print("\n" + "="*70)
    print("PEC MITIGATION EXAMPLES FOR ARBITRARY CIRCUITS")
    print("="*70)
    
    # Example 1: Bell state
    try:
        example_1_bell_state()
    except Exception as e:
        print(f"Example 1 failed: {e}")
    
    # Example 2: GHZ state
    try:
        example_2_ghz_state()
    except Exception as e:
        print(f"Example 2 failed: {e}")
    
    # Example 3: Custom circuit
    try:
        example_3_custom_circuit()
    except Exception as e:
        print(f"Example 3 failed: {e}")
    
    # Example 4: From QASM
    try:
        example_4_from_qasm()
    except Exception as e:
        print(f"Example 4 failed: {e}")
    
    print("\n" + "="*70)
    print("ALL EXAMPLES COMPLETED")
    print("="*70)

# Made with Bob
