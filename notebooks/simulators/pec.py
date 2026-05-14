from pathlib import Path
import json

from qem_profiler.src.workloads.generators.trotter import TrotterGenerator
from qem_profiler.src.utils.config import ProblemConfig, BackendConfig, BackendType, WorkloadType
from qem_profiler.src.backends.ibm import IBMBackendProvider

from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorV2 as Estimator

# --- 1. Problem Configuration & Circuit Generation ---
config = ProblemConfig(problem_type=WorkloadType.Application.TROTTER, num_qubits=30, depth=10, generate_mirror=True)
quantum_prog = TrotterGenerator(config).generate()
circuit = quantum_prog.circuit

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
backend_config = BackendConfig(
    backend_name="ibm_kingston",
    apikey=token,
    backend_type=BackendType.IBM.REAL_IBM,
)

backend_info = IBMBackendProvider(backend_config).get_backend()
print(f"Backend Name: {backend_info.name}")

# --- 4. Transpilation ---
layout = list(range(config.num_qubits))  # Assuming a trivial layout for simplicity
pm = generate_preset_pass_manager(
    backend=backend_info.backend, 
    optimization_level=backend_config.optimization_level, 
    initial_layout=layout
)

isa_circuit = pm.run(circuit)
isa_observable = quantum_prog.observable.apply_layout(isa_circuit.layout)

# Note: Same display behavior applies here as above.
isa_circuit.draw("mpl", fold=-1)

# --- 5. Runtime Execution with PEC ---
estimator = Estimator(mode=backend_info.backend)
# estimator.options.simulator.coupling_map = backend_info.coupling_map

# For PEC
estimator.options.resilience.pec_mitigation = True
estimator.options.resilience.pec.max_overhead = 100

estimator.options.default_shots = backend_config.shots

# job_pec = estimator.run([(isa_circuit, isa_observable)])

# # --- 6. Results ---
# print("Job ID:", job_pec.job_id())

# # Wait until we get the job results

# results = job_pec.result()[0]

# if not results.success:
#     raise Exception("QEM failed to evaluate!")

# # Print the results

# print(results.data.evs)

# Results should be close to zero

# -- 7. Run with non-QEM

estimator_non = Estimator(mode=backend_info.backend)
estimator_non.options.resilience_level = 0

estimator_non.options.default_shots = backend_config.shots

job_non = estimator_non.run([isa_circuit, isa_observable])

print("Job ID:", job_non.job_id())

# Wait until we get the job results

results_non = job_non.result()[0]

if not results_non.success:
    raise Exception("QEM failed to evaluate!")

# Print the results

print(results_non.data.evs)
