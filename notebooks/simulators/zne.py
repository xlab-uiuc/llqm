from pathlib import Path
import json

from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, SparsePauliOp
import numpy as np

from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_aer.noise import NoiseModel
from qiskit_aer import AerSimulator

from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorV2 as Estimator

# --- 1. Problem Configuration & Circuit Generation ---
num_trotter_steps = 10
n = 30
rx_angle = np.pi / 2
shots = 4096

qc = QuantumCircuit(n, name=f"trotter_n{n}_d{num_trotter_steps}")
# Implement Trotterized kicked-Ising model
for _step in range(num_trotter_steps):
    qc.rx(rx_angle, range(n))
    for first_qubit in (1, 2):
        for idx in range(first_qubit, n, 2):
            # equivalent to Rzz(-pi/2):
            qc.sdg([idx - 1, idx])
            qc.cz(idx - 1, idx)

id_pauli = Pauli("I" * n)
observable = SparsePauliOp([id_pauli.dot(Pauli("Z"), [i]) for i in range(n)]) / n

circuit = QuantumCircuit(n, name=f"mirror_{qc.name}")
circuit.compose(qc, inplace=True)
circuit.barrier()
circuit.compose(qc.inverse(), inplace=True)
circuit.measure_active()

# Note: In a standard Python script, this will not display unless 
# you use plt.show() or save it to a file.
circuit.draw("mpl", fold=-1)

# --- 2. Load API Key ---
cwd = Path.cwd()
with open(cwd.parent.parent._str + '/apikey.json', 'r') as f:
    data = json.load(f)

token = data['apikey']
print("API Key:", token)

# --- 3. Backend Configuration ---
service = QiskitRuntimeService(
    token=token,
)
source_backend = service.backend("ibm_kingston", use_fractional_gates=True)

noise_model = NoiseModel.from_backend(source_backend)
backend = AerSimulator(noise_model=noise_model)

# --- 4. Transpilation ---
layout = list(range(n))  # Assuming a trivial layout for simplicity
pm = generate_preset_pass_manager(
    backend=backend, 
    optimization_level=0, 
    initial_layout=layout
)

isa_circuit = pm.run(circuit)
isa_observable = observable.apply_layout(isa_circuit.layout)

# Note: Same display behavior applies here as above.
isa_circuit.draw("mpl", fold=-1)

# --- 5. Runtime Execution with ZNE ---
estimator = Estimator(mode=backend)

# For ZNE
estimator.options.resilience.zne_mitigation = True
estimator.options.resilience.zne.noise_factors = [1, 3, 5]
estimator.options.resilience.zne.extrapolator = ("exponential", "linear")
estimator.options.default_shots = shots

job = estimator.run([(isa_circuit, isa_observable)])

# --- 6. Results ---
print("Job ID:", job.job_id())