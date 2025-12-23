# Qiskit Backend Plugin

TODO: This readme is AI generated :(, needs proofreading, refinement, and maybe a rewrite!

This plugin provides integration with IBM Qiskit and IBM Quantum Runtime, allowing quantfx circuits to be executed on IBM quantum hardware and cloud simulators.

## Features

- **Circuit Conversion**: Automatically converts quantfx IR circuits to Qiskit circuits
- **IBM Runtime Integration**: Submits jobs to IBM Quantum via the IBM Runtime service
- **Automatic Backend Selection**: Selects the least busy available backend
- **Result Processing**: Converts Qiskit measurement results back to quantfx format

## Supported Gates

The following gates are currently supported for conversion:
- `H` (Hadamard)
- `X` (Pauli-X / NOT)
- `RX` (Rotation around X-axis)
- `RZ` (Rotation around Z-axis)
- `CX` (CNOT / Controlled-X)
- `MEASURE`
- `BARRIER`

## Prerequisites

1. **IBM Quantum Account**: You need an IBM Quantum account with API credentials
2. **Environment Setup**: Configure your IBM Quantum credentials (typically via environment variables or config file as per qiskit-ibm-runtime requirements)

## Building

The plugin is built as part of the main quantfx build process:

```bash
cd build
cmake ..
make qfx_backend_qiskit
```

This will produce `libqfx_backend_qiskit.so` in the `build/plugins/qiskit/` directory.

## Usage

### Using the CLI

Load the plugin and specify the qiskit backend:

```bash
./qfx-cli --plugin build/plugins/qiskit/libqfx_backend_qiskit.so \
          --backend qiskit \
          --in examples/ghz_3.qasm \
          --shots 1024
```

### Listing Available Backends

To see all available backends (including the qiskit backend once loaded):

```bash
./qfx-cli --plugin build/plugins/qiskit/libqfx_backend_qiskit.so \
          --list-backends
```

### Example Output

```
Backend: qiskit
Shots: 1024
Counts:
  000 : 512
  111 : 512
```

## How It Works

1. **Circuit Conversion**: The quantfx circuit is converted to a QkCircuit using the Qiskit C API
2. **Service Initialization**: Creates an IBM Runtime service instance
3. **Backend Selection**: Searches available backends and selects the least busy one
4. **Job Submission**: Submits the circuit as a sampler job to IBM Runtime
5. **Status Polling**: Polls the job status every 2 seconds until completion
6. **Result Retrieval**: Fetches the measurement results and converts them to quantfx format

## Implementation Details

### Circuit Conversion

The `convert_to_qiskit_circuit()` function maps each quantfx instruction to the corresponding Qiskit gate:

- Single-qubit gates (H, X, RX, RZ) are added with appropriate parameters
- Two-qubit gates (CX) specify control and target qubits
- Measurements map quantfx qubit/classical bit pairs to Qiskit measurements
- Barriers are applied to all qubits in the circuit

### Error Handling

The plugin includes comprehensive error handling:
- Circuit conversion failures
- Service initialization errors
- Backend availability checks
- Job submission and status errors
- Result retrieval failures

All resources are properly cleaned up even in error cases.

### Memory Management

The plugin carefully manages memory for:
- QkCircuit instances
- IBM Runtime service handles
- Backend search results
- Job handles
- Sample data
- C strings returned from the runtime API

## Limitations

- Currently selects the least busy backend automatically (no manual backend selection)
- Only sampler jobs are supported (no estimator jobs yet)
- Gate set is limited to the gates listed above
- Requires IBM Quantum credentials to be configured externally

## Future Enhancements

Potential improvements:
- Add support for more gate types (Y, Z, S, T, etc.)
- Allow manual backend selection via runtime options
- Support for estimator jobs
- Circuit optimization passes specific to IBM hardware
- Better error messages with job failure details
- Support for custom runtime programs
