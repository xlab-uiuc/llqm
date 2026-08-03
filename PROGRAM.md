# Inputs and Constraints

- Program Sizes:
  1. Qubit Count
  2. Gate Count
  3. Depth of the circuit
- Shot count: Number of runs for the circuit (default - 10,000)
- Fidelity Requirements:
  - Minimum threshold required (if not achievable then increase compute or lower threshold)
- Quantum Executor: Real Hardware vs Simulator
  1. Real Hardware => Kingston, Fez, and Marrakesh
  2. Qiskit Aer Simulator => Error rates based on Kingston, Fez and Marrakesh
- QEM Techniques to use
  1. Just REM (isolated case)
  2. ZNE + REM (with PEA later if needed)
  3. PEC + REM (with shaded lightcones later if needed)
  4. PNA + REM (storing the noise model in the IBM cloud and reusing for single set of runs)

### Programs List:

Programs picked in two categories from [QASMbench](https://github.com/pnnl/QASMBench), based on the [Quantum Error Mitigation Paper by Google](https://journals.aps.org/rmp/abstract/10.1103/RevModPhys.95.045005):

- Variational Eigensolver
- Real-Time Dynamic Simulation

Please refer to the following table for currently decided programs:

|    Program    | Description                                                      | Algorithm          | Qubits          | Gates                | CNOT              | Reference                                                  |
| :-----------: | ---------------------------------------------------------------- | ------------------ | --------------- | -------------------- | ----------------- | ---------------------------------------------------------- |
|      vqe      | Variational quantum eigensolver                                  | Linear Equation    | 4               | 89                   | 9                 | [Scaffold](https://github.com/epiqc/ScaffCC)                  |
|   vqe_uccsd   | Variational quantum eigensolver with UCCSD                       | Linear Equation    | 4               | 220                  | 88                | [Scaffold](https://github.com/epiqc/ScaffCC)                  |
|   vqe_uccsd   | Variational quantum eigensolver with UCCSD                       | Linear Equation    | 6               | 2282                 | 1052              | [Scaffold](https://github.com/epiqc/ScaffCC)                  |
|   vqe_uccsd   | Variational quantum eigensolver with UCCSD                       | Linear Equation    | 8               | 10808                | 5488              | [Scaffold](https://github.com/epiqc/ScaffCC)                  |
|      vqe      | Variational quantum eigensolver                                  | Quantum Simulation | 24              | 2306072              | 1538240           | QASMBench                                                  |
|   vqe_uccsd   | Variational quantum eigensolver with UCCSD                       | Linear Equation    | 28              | 399482               | 296648            | QASMBench                                                  |
|     ising     | Ising model simulation via QC                                    | Quantum Simulation | 10              | 480                  | 90                | [Scaffold](https://github.com/epiqc/ScaffCC)                  |
|     ising     | Ising model simulation via QC                                    | Quantum Simulation | 26              | 280                  | 50                | QASMBench                                                  |
|     ising     | Ising model simulation via QC                                    | Quantum Simulation | 34, 66, 98, 420 | 368, 720, 1072, 4614 | 66, 130, 194, 838 | QASMBench                                                  |
| basis_trotter | Implement Trotter steps for molecule LiH at equilibrium geometry | Quantum Simulation | 4               | 1626                 | 582               | [OpenFermion](https://github.com/quantumlib/OpenFermion-Cirq) |

---

# Measurement Metrics

- Execution Time:
  1. Classical post-processing compute time (only QEM part)
  2. Quantum compute time (as reported by the IBM api)
- Fidelity of the result:
  1. Use mirror circuit
  2. Compare with exact known results where applicable
- Classical Resources
  1. DRAM usage (peak)
  2. Memory bandwidth (peak)
  3. Cache utilization
  4. Detailed classical resource consumption profile

---

# Experiments Breakdown: Two sets

### Real Hardware (Kingston, Fez, Marrakesh)

- For each QPU:
  1. Unmitigated runs => no classical parts important here
  2. Adding Readout Error Mitigation => measure everything
     - Using [Cuda-Q offering](https://nvidia.github.io/cuda-quantum/latest/applications/python/readout_error_mitigation.html) for the same (or IBM one if closed source is okay).
  3. Adding ZNE with REM => measure everything
     - Using [Mitiq ZNE](https://mitiq.readthedocs.io/en/latest/guide/zne.html) for figuring out the circuits to run and collect results.
  4. Adding PEC with REM => measure everything
     * Using [Mitiq PEC](https://mitiq.readthedocs.io/en/latest/guide/pec.html) for figuring out the circuit noise.
  5. Adding PNA with REM => measure everything
     * Using [IBM's open source PNA](https://github.com/qiskit/qiskit-addon-pna) along with closed source Noise model.
- Pick the default qubits provided by the IBM library
- Total Runs => $3\times5$ => $15$ for each input program.
- Points to note:
  - Ideally the size of the circuits should be limited by the scale of QEM within fidelity threshold.
  - In future, we can try different qubit mapping algorithms.

### Simulator Experiments (same QPUs):

- Construct different types of noise models based on the chosen IBM QPUs:
  - Depolarizing + dampening noise.
  - Later can extend to more markovian and non-markovian noise.
- Run all the real hardware runs on the simulator as well.
- Total Runs => $3\times5$ => $15$ for each input program.
- Points to note:
  - The size of the circuits should be simulation by the simulation when scaling number of qubits.
  - The size of the circuits should be limited by QEM when scaling by depth or gate count.

---
