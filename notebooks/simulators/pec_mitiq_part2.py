from qiskit import QuantumCircuit, transpile, QuantumRegister, ClassicalRegister
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
from mitiq import pec
from mitiq.pec.representations import represent_operation_with_global_depolarizing_noise

# Initialize backend, simulator, and parameters
fake_backend = FakeSherbrooke()
simulator = AerSimulator()
shots = 1024
noise_model = NoiseModel.from_backend(fake_backend)

# Build Bell circuit WITHOUT measurements for PEC
bell_circuit_pec = QuantumCircuit(2)
bell_circuit_pec.h(0)
bell_circuit_pec.cx(0, 1)

# Build Bell circuit WITH measurements for noisy baseline
bell_circuit = QuantumCircuit(2, 2)
bell_circuit.h(0)
bell_circuit.cx(0, 1)
bell_circuit.measure([0, 1], [0, 1])

# Retrieve error rates
props = fake_backend.properties()
h_error = props.gate_error('sx', [0])
try:
    cx_error = props.gate_error('cx', [0, 1])
except Exception:
    try:
        cx_error = props.gate_error('cnot', [0, 1])
    except Exception:
        cx_error = 0.03

# Create representations
ideal_h = QuantumCircuit(1); ideal_h.h(0)
ideal_cx = QuantumCircuit(2); ideal_cx.cx(0, 1)
rep_H = represent_operation_with_global_depolarizing_noise(ideal_h, h_error)
rep_CX = represent_operation_with_global_depolarizing_noise(ideal_cx, cx_error)
reps = [rep_H, rep_CX]

# Define executor that adds measurements and returns expectation <Z0⊗Z1>
def executor(circuit):
    # Add measurements to the circuit
    circuit_with_meas = circuit.copy()
    circuit_with_meas.add_register(ClassicalRegister(2, 'meas'))
    circuit_with_meas.measure(0, 0)  # Measure qubit 0 to classical bit 0
    circuit_with_meas.measure(1, 1)  # Measure qubit 1 to classical bit 1
    
    counts = simulator.run(
        transpile(circuit_with_meas, simulator, basis_gates=noise_model.basis_gates),
        noise_model=noise_model, shots=shots
    ).result().get_counts()
    return (counts.get('00', 0) + counts.get('11', 0)
            - counts.get('01', 0) - counts.get('10', 0)) / shots
    
# Compute noisy baseline
tc = transpile(bell_circuit, simulator, basis_gates=noise_model.basis_gates)
res_noisy = simulator.run(tc, noise_model=noise_model, shots=shots).result().get_counts()
noisy_ZZ = (res_noisy.get('00', 0) + res_noisy.get('11', 0)
            - res_noisy.get('01', 0) - res_noisy.get('10', 0)) / shots
print("Noisy <Z0Z1>:", noisy_ZZ)

# Execute PEC for mitigated expectation using circuit WITHOUT measurements
mitigated_ZZ = pec.execute_with_pec(bell_circuit_pec, executor, representations=reps)
print("Mitigated <Z0Z1>:", mitigated_ZZ)

imp = (mitigated_ZZ - noisy_ZZ) / noisy_ZZ * 100
print(f"Improvement from PEC: {imp:.2f}%")