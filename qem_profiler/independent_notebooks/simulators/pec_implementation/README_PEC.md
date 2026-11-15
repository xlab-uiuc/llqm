# PEC Mitigation for Real IBM QPUs using Mitiq

This directory contains a complete implementation of Probabilistic Error Cancellation (PEC) for running on real IBM quantum hardware using Mitiq's open-source library.

## Problem Statement

When running quantum circuits on real IBM QPUs, we face the challenge that IBM's noise model is closed-source and not directly accessible. This makes it difficult to apply error mitigation techniques like PEC that typically require knowledge of the noise model.

## Solution Approach

Our implementation solves this by:

1. **Using IBM's Calibration Data**: We extract gate error rates from `backend.properties()` which provides calibrated error rates for each gate on each qubit pair.

2. **Approximating Noise as Depolarizing Channels**: We approximate the complex noise (which includes depolarizing, thermal relaxation, and readout errors) as local depolarizing channels with error rates matching the calibration data.

3. **Building Quasi-Probability Representations**: Using Mitiq's analytical methods, we construct quasi-probability representations for each gate in the transpiled circuit.

4. **Executing PEC on Real Hardware**: We use Mitiq's `execute_with_pec` function to sample from these representations and execute on real IBM QPUs.

## Files

### `pec_real_ibm_qpu.py`
Main implementation file containing the `IBMPECRunner` class.

**Key Features:**
- Automatic extraction of gate errors from IBM calibration data
- Transpilation to backend's native gate set
- Building PEC representations for all gates in the circuit
- Execution on real IBM QPUs with proper session management
- Comparison of mitigated vs unmitigated results

**Usage:**
```python
from pec_real_ibm_qpu import IBMPECRunner
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Pauli

# Create your circuit
circuit = QuantumCircuit(2)
circuit.h(0)
circuit.cx(0, 1)

# Define observable
observable = SparsePauliOp([Pauli("ZZ")])

# Initialize PEC runner
runner = IBMPECRunner(
    backend_name="ibm_kyoto",  # or any available backend
    token="your_ibm_token",    # or None to use saved credentials
    optimization_level=1,
    verbose=True,
)

# Run PEC mitigation
mitigated, unmitigated, metadata = runner.execute_with_pec(
    circuit=circuit,
    observable=observable,
    shots=4096,
    max_overhead=50,
    random_state=42,
)

print(f"Unmitigated: {unmitigated:.6f}")
print(f"Mitigated:   {mitigated:.6f}")
```

### `pec_example_arbitrary_circuit.py`
Example script demonstrating how to use PEC with various types of circuits.

**Examples Included:**
1. **Bell State**: Simple 2-qubit entangled state
2. **GHZ State**: 3-qubit maximally entangled state
3. **Custom Circuit**: Arbitrary circuit with various gates
4. **From QASM**: Loading and running circuits from QASM files

**Running Examples:**
```bash
python pec_example_arbitrary_circuit.py
```

Or run individual examples:
```python
from pec_example_arbitrary_circuit import run_arbitrary_circuit
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Pauli

# Your custom circuit
circuit = QuantumCircuit(3)
circuit.h(0)
circuit.cx(0, 1)
circuit.cx(1, 2)

observable = SparsePauliOp([Pauli("ZZZ")])

mitigated, unmitigated, metadata = run_arbitrary_circuit(
    circuit=circuit,
    observable=observable,
    backend_name="ibm_kyoto",
    shots=4096,
    max_overhead=50,
)
```

## How It Works

### 1. Representation Learning from Calibration Data

The key insight is that while we don't have IBM's full noise model, we can access calibration data:

```python
# Get backend properties
properties = backend.properties()

# Extract gate error for specific gate and qubits
error_rate = properties.gate_error('cx', [0, 1])
```

We then approximate this as a local depolarizing channel:

```python
from mitiq.pec.representations.depolarizing import (
    represent_operation_with_local_depolarizing_noise,
)

representation = represent_operation_with_local_depolarizing_noise(
    ideal_operation=gate_circuit,
    noise_level=error_rate,
)
```

### 2. Transpilation Strategy

We transpile the circuit **once** to the backend's native gate set, then build representations for the transpiled gates:

```python
# Transpile to native gates
pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
transpiled_circuit = pm.run(circuit)

# Build representations for transpiled gates
representations = build_representations(transpiled_circuit)
```

This ensures that:
- We only build representations for gates that will actually execute
- The qubit indices match the physical layout
- We use the correct error rates for the chosen physical qubits

### 3. PEC Execution

Mitiq's PEC samples from the quasi-probability representations:

```python
mitigated_value = pec.execute_with_pec(
    circuit=transpiled_circuit,
    executor=executor_function,
    representations=representations,
    num_samples=num_samples,
)
```

The executor function handles the actual hardware execution:

```python
def executor(qc: QuantumCircuit) -> float:
    with Session(service=service, backend=backend) as session:
        estimator = Estimator(mode=session)
        estimator.options.default_shots = shots
        job = estimator.run([(qc, observable)])
        return float(job.result()[0].data.evs)
```

## Key Considerations

### 1. Sampling Overhead

PEC requires multiple circuit executions (samples). The overhead depends on:
- Circuit depth
- Gate error rates
- Number of 2-qubit gates

**Rule of thumb**: Start with `max_overhead=50` for small circuits, reduce for larger circuits.

### 2. Error Rate Approximation

We approximate complex noise as depolarizing channels. This is a standard approach but has limitations:
- Doesn't capture coherent errors
- Doesn't model T1/T2 relaxation exactly
- Doesn't include readout errors

Despite these limitations, this approach is widely used and effective in practice.

### 3. Fallback Error Rates

For gates without calibration data, we use fallback values:
- 1-qubit gates: `1e-4` (0.01%)
- 2-qubit gates: `1e-2` (1%)

Adjust these based on your backend's typical performance.

### 4. Session Management and Cost Optimization

**IMPORTANT**: We use a **single** IBM Runtime Session for all PEC samples to minimize costs:

```python
# Open ONE session for all PEC executions
with Session(service=service, backend=backend) as session:
    estimator = Estimator(mode=session)
    
    def executor(qc):
        # All PEC samples reuse the same session
        job = estimator.run([(qc, observable)])
        return float(job.result()[0].data.evs)
    
    # Unmitigated baseline
    unmitigated = executor(circuit)
    
    # All PEC samples (could be 50-100+ executions)
    mitigated = pec.execute_with_pec(circuit, executor, ...)
    
# Session closes here automatically
```

**Cost Impact**:
- ✅ **Single Session**: All PEC samples (e.g., 50 circuits) run in one session → billed as one continuous usage period
- ❌ **Multiple Sessions**: Creating a new session per sample → 50 separate sessions → much higher cost due to session overhead

**Session Billing**: IBM charges based on:
1. **Session time**: Duration the session is open
2. **Execution time**: Actual QPU usage within the session

By using one session for all PEC samples, you:
- Eliminate repeated session initialization overhead
- Reduce queue wait times (stay in the same queue position)
- Minimize total billable time

**Session Closure**: The session automatically closes when exiting the `with` block (line after `pec.execute_with_pec()`). This is Python's context manager pattern - no manual cleanup needed.

## Related Resources

- **Mitiq PEC Documentation**: https://mitiq.readthedocs.io/en/stable/guide/pec.html
- **GitHub Issue #2740**: https://github.com/unitaryfund/mitiq/issues/2740
- **IBM Quantum Documentation**: https://docs.quantum.ibm.com/

## Limitations and Future Work

### Current Limitations:
1. Approximates all noise as depolarizing (doesn't capture full noise model)
2. Doesn't include readout error mitigation (can be combined with REM)
3. High sampling overhead for deep circuits
4. Requires sufficient calibration data from backend

### Potential Improvements:
1. **Clifford Data Regression (CDR)**: Learn representations empirically rather than analytically
2. **Hybrid Approach**: Combine with ZNE or readout mitigation
3. **Adaptive Sampling**: Reduce overhead by importance sampling
4. **Gate Set Optimization**: Choose transpilation strategy to minimize PEC overhead

## Citation

If you use this implementation in your research, please cite:

```bibtex
@software{mitiq,
  title = {Mitiq: A Python toolkit for implementing error mitigation on quantum computers},
  author = {{Unitary Fund}},
  year = {2020},
  url = {https://github.com/unitaryfund/mitiq}
}
```

## License

This implementation follows the same license as the parent repository.

## Support

For issues or questions:
1. Check the Mitiq documentation
2. Review the GitHub issue #2740
3. Open an issue in this repository