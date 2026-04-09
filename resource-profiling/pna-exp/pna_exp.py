"""
A demo program that preform PNA methods for analysis 
"""

from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager, PassManager
from qiskit_ibm_runtime import QiskitRuntimeService, QuantumProgram, Executor
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
from qiskit_ibm_runtime.noise_learner_v3.noise_learner_v3 import NoiseLearnerV3
from qiskit_ibm_runtime.options import NoiseLearnerV3Options
from qiskit_addon_utils.exp_vals.measurement_bases import get_measurement_bases
from qiskit_addon_utils.exp_vals.expectation_values import executor_expectation_values
from qiskit_addon_utils.noise_management import trex_factors
from qiskit_addon_utils.noise_management.post_selection import PostSelector
from qiskit_addon_utils.noise_management.post_selection.transpiler.passes import (
    AddPostSelectionMeasures,
    AddSpectatorMeasures,
)
from qiskit_addon_pna import generate_noise_mitigating_observable
import samplomatic
from samplomatic.transpiler import generate_boxing_pass_manager
from samplomatic.annotations import InjectNoise
from samplomatic.utils import get_annotation, find_unique_box_instructions
import time
import numpy as np
import matplotlib.pyplot as plt
import pprint

###
# Circuit Generation Parameters
###

# Number of QBITs to use in the circuit
num_qubits = 30

# ???
num_trotter_steps = 10
rx_angle = np.pi / 8

###
# PNA Parameters
###

# PNA parameters
num_processes = 8
max_err_terms = 10_000
max_obs_terms = 10_000
num_to_measure = num_qubits

###
# Execution Parameters
###

shots_per_randomization_exec = 64
num_randomizations_exec = 6144

###
# Noise learning parameters
###

num_randomizations_nl = 64
shots_per_randomization_nl = 128
strategy = "edge"
enable_postsel = True
x_pulse_type = "rx"
# ID of a cached noise learner run to pull from.
# This will save time and will not require interaction with a physical QPU.
# If 'None' then we will preform noise learning on the real configured backend
noise_job_id = "d76m57k6ji0c738bsa7g"

###
# Backend Configuration
###

# Name of the backend to execute on
backend_name = "ibm_kingston"

# Token required for interacting with backend
token = "TOKEN"

# TODO: This section needs a big change

service = QiskitRuntimeService(token=token)

backend = service.backend(backend_name, use_fractional_gates=True)


def box_circuit(circuit):

    # Box up circuit with Twirl and InjectNoise annotations
    pm = generate_boxing_pass_manager(
        enable_gates=True,
        enable_measures=True,
        measure_annotations="all",
        twirling_strategy="active",
        inject_noise_targets="gates",
        inject_noise_strategy="uniform_modification",
    )
    return pm.run(circuit)


def learn_noise(circuit, job_id=None):
    """
    Learns the noise from the given circuit

    Noise learning is a critical step for PNA operations,
    because TODO: explain.
    We also consider the currently selected backend,
    which must be a real QPU.
    Alternatively, one can provide a job ID where
    the results of a previous noise learning operation can be pulled from.

    Args:
        circuit (_type_): Circuit to learn the noise for
        job_id (_type_, optional): Job ID to pull previous results from. Defaults to None.

    Returns:
        _type_: _description_
    """

    # Find the unique instructions (layers) from boxed-up circuit
    unique_2q_layers_and_meas = find_unique_box_instructions(
        circuit, normalize_annotations=None, undress_boxes=True
    )

    # Check to see if there is a cached job we can pull from

    if job_id:

        print(f"Pulling pre-computed noise model w/ ID [{job_id}]...")

        noise_learner_job = service.job(job_id)
        noise_learner_result = noise_learner_job.result()

    else:

        noise_learner_params = {
            "num_randomizations": num_randomizations_nl,
            "shots_per_randomization": shots_per_randomization_nl,
            "layer_pair_depths": [1, 2, 4, 8, 12, 16, 24, 32, 40, 48],
            "post_selection": {
                "enable": enable_postsel,
                "strategy": strategy,
                "x_pulse_type": x_pulse_type,
            },
            "experimental": {},
        }



        # set the options
        noise_learner_options = NoiseLearnerV3Options(**noise_learner_params)

        # run the noise learner job
        noise_learner = NoiseLearnerV3(backend, noise_learner_options)
        noise_learner_job = noise_learner.run(unique_2q_layers_and_meas)
        noise_learner_result = noise_learner_job.result()

        print(f"Noise Learner JobID: {noise_learner_job.job_id}")

    # map inject noise refs to pauli lindblad maps
    refs_to_noise_models = {}
    for instruction, result in zip(unique_2q_layers_and_meas, noise_learner_result, strict=False):
        if inject_noise_annot := get_annotation(instruction.operation, InjectNoise):
            refs_to_noise_models[inject_noise_annot.ref] = result.to_pauli_lindblad_map()

    return noise_learner_result, refs_to_noise_models


def plot_noise(noise_learner_result):

    hw_rates_1q = []
    hw_rates_2q = []
    for nlr in noise_learner_result[:2]:
        plm_list = nlr.to_pauli_lindblad_map().to_sparse_list()
        hw_rates_1q += [rate for (pstr, qubits, rate) in plm_list if len(pstr) == 1]
        hw_rates_2q += [rate for (pstr, qubits, rate) in plm_list if len(pstr) == 2]
    hw_rates_1q = sorted(hw_rates_1q)
    hw_rates_2q = sorted(hw_rates_2q)
    median_1q = hw_rates_1q[len(hw_rates_1q) // 2]
    median_2q = hw_rates_2q[len(hw_rates_2q) // 2]
    fig, ax = plt.subplots(1, 1, figsize=(14, 5))
    ax.scatter(
        (hw_rates_1q),
        [(i) / (len(hw_rates_1q) - 1) for i in range(len(hw_rates_1q))],
        color="red",
        label="1q rates",
    )
    ax.set_xscale("log")
    ax.set_ylim(0, 1.1)
    ax.vlines(median_1q, 0, 1, color="red")
    ax.text(median_1q * 1.1, 0.1, f"{median_1q:.2e}")
    ax.scatter(
        (hw_rates_2q),
        [(i) / (len(hw_rates_2q) - 1) for i in range(len(hw_rates_2q))],
        color="blue",
        label="2q rates",
    )
    ax.set_xscale("log")
    ax.set_ylim(0, 1.1)
    ax.vlines(median_2q, 0, 1, color="blue")
    ax.text(median_2q * 1.1, 0.2, f"{median_2q:.2e}")
    ax.set_title("Learned noise rates")
    ax.set_xlabel("Noise rate")
    ax.set_yticks([])
    plt.legend()


###
# Circuit Generation
###

# Avg single-site magnetization
id_pauli = Pauli("I" * num_qubits)
observable = SparsePauliOp([id_pauli.dot(Pauli("Z"), [i]) for i in range(num_qubits)]) / num_qubits

# Implement Trotterized kicked-Ising model
circuit = QuantumCircuit(num_qubits)
for _step in range(num_trotter_steps):
    circuit.rx(rx_angle, range(num_qubits))
    for first_qubit in (1, 2):
        for idx in range(first_qubit, num_qubits, 2):
            # equivalent to Rzz(-pi/2):
            circuit.sdg([idx - 1, idx])
            circuit.cz(idx - 1, idx)
# Append the inverse circuit to complete the mirroring
circuit.compose(circuit.inverse(), inplace=True)
circuit.measure_active()
circuit.draw("mpl", fold=-1)

# Transpile the circuit for the target backend
pm = generate_preset_pass_manager(backend=backend, optimization_level=0)
isa_circuit = pm.run(circuit)
isa_observable = observable.apply_layout(isa_circuit.layout)
isa_circuit.draw("mpl", fold=-1)
layout = isa_circuit.layout

###
# Circuit Boxing
###

boxed_circuit = box_circuit(isa_circuit)

# Display the results of the boxed circuit

draw_circ = QuantumCircuit(boxed_circuit.num_qubits)
draw_circ.append(boxed_circuit.data[0], qargs=boxed_circuit.data[0].qubits)
draw_circ.append(boxed_circuit.data[1], qargs=boxed_circuit.data[1].qubits)
draw_circ.draw("mpl", fold=-1, scale=0.3, idle_wires=False)

# TODO: This next section uses samplomatic for circuit randomization...
# Maybe we don't want this?

# Build template circuit and samplex for later use with the "Executor"
template_circuit, samplex = samplomatic.build(boxed_circuit)

# Add post-selection instructions to the template circuit
post_selection_pm = PassManager(
    [
        AddSpectatorMeasures(backend.coupling_map),
        AddPostSelectionMeasures(x_pulse_type="rx"),
    ]
)
template_circuit = post_selection_pm.run(template_circuit)

draw_circ = template_circuit.copy_empty_like()
draw_circ.data = template_circuit.data[:324]
draw_circ.draw("mpl", fold=-1, scale=0.3, idle_wires=False)

###
# Noise Learning
###

noise_learner_result, refs_to_noise_models = learn_noise(boxed_circuit, noise_job_id)

plot_noise(noise_learner_result)

# Apply the PNA operation

obs_tilde_isa = generate_noise_mitigating_observable(
    boxed_circuit,
    isa_observable,
    refs_to_noise_models,
    max_err_terms=max_err_terms,
    max_obs_terms=max_obs_terms,
    num_processes=num_processes,
    print_progress=True,
    search_step=8,
)
p_2_v = {p: v for v, p in enumerate(isa_circuit.layout)}
obs_tilde_virtual = SparsePauliOp.from_sparse_list(
    [
        (pstr, [p_2_v[p] for p in p_qubits], coeff)
        for (pstr, p_qubits, coeff) in obs_tilde_isa.to_sparse_list()
    ],
    num_qubits=num_qubits,
)
obs_tilde_virtual = obs_tilde_virtual[np.argsort(np.abs(obs_tilde_virtual.coeffs))[::-1]][
    :num_to_measure
]

# Visualize PNA results

obs_tilde_isa = obs_tilde_isa[np.argsort(np.abs(obs_tilde_isa.coeffs))][::-1]
plt.xscale("log")
plt.yscale("log")
plt.title(r"$\tilde{O}$ coeff magnitudes")
plt.ylabel("Magnitude")
plt.xlabel("Pauli term index")
plt.plot(np.abs(obs_tilde_isa.coeffs), ".")

meas_box = boxed_circuit.data[-1]
canonical_qubits = [
    idx for idx, qubit in enumerate(boxed_circuit.qubits) if qubit in meas_box.qubits
]
c_2_p = {c: p for c, p in enumerate(canonical_qubits)}  # canonical -> physical
p_2_v = {p: v for v, p in enumerate(layout)}  # physical -> virtual
c_2_v = {c: p_2_v[p] for c, p in c_2_p.items()}  # canonical -> virtual
meas_bases, bases_reverser = get_measurement_bases(obs_tilde_virtual)
meas_bases_canonical = [
    np.array([base[c_2_v[c]] for c in range(num_qubits)], dtype=np.uint8) for base in meas_bases
]

###
# Execution
###

# Zero out the noise to prevent noise from being injected during execution.
# We only added InjectNoise annotations so PNA could associate the noise
# to layers in the circuit
samplex_inputs = {f"noise_scales.{ref}": 0.0 for ref in refs_to_noise_models}
samplex_inputs |= {"pauli_lindblad_maps": refs_to_noise_models}

# Specify the bases to measure
bases_broadcastable = np.expand_dims(np.array(meas_bases_canonical), axis=1)
samplex_inputs |= {"basis_changes": {"basis2": bases_broadcastable}}

# Convert samplex_inputs into a dict to pass to QuantumProgram
samplex_arguments = samplex.inputs().make_broadcastable().bind(**samplex_inputs)

# Instantiate the QuantumProgram with the specified parameters
program = QuantumProgram(shots=shots_per_randomization_exec)
program.append_samplex_item(
    circuit=template_circuit,
    samplex=samplex,
    samplex_arguments=samplex_arguments,
    shape=(num_randomizations_exec),
)

# Execute (sample) the circuit
executor = Executor(backend)
job_exec = executor.run(program)
exec_results = job_exec.result()
time_saved = time.gmtime()
exec_results_metadata = {
    "job_id": job_exec.job_id(),
    "layout": layout,
    "gmtime_saved": time_saved,
}

###
# Preform PNA on results
###

# Computing the TREX factors
measurement_noise_map = noise_learner_result[2].to_pauli_lindblad_map()
trex_rescale_factors = trex_factors(measurement_noise_map, bases_reverser)

# Post-select the results
post_selector = PostSelector.from_circuit(
    circuit=template_circuit, coupling_map=backend.coupling_map
)

# Compute the ps mask for filtering results
mask = post_selector.compute_mask(exec_results[0], strategy="edge")

# Compute expvals using post selected results
results = executor_expectation_values(
    exec_results[0]["meas"],
    bases_reverser,
    meas_basis_axis=0,
    avg_axis=1,
    measurement_flips=exec_results[0]["measurement_flips.meas"],
    pauli_signs=exec_results[0].get("pauli_signs", None),
    postselect_mask=mask,
    rescale_factors=trex_rescale_factors,
)

bases_reverser_unmit = {Pauli("Z" * num_qubits): [observable]}
args = [
    (bases_reverser_unmit, None, None),
    (bases_reverser, None, None),
    (bases_reverser, None, trex_rescale_factors),
    (bases_reverser, mask, None),
    (bases_reverser, mask, trex_rescale_factors),
]

evs = []
for reverser, postsel_mask, factors in args:
    # Compute expvals using post selected results
    res_ps = executor_expectation_values(
        exec_results[0]["meas"],
        reverser,
        meas_basis_axis=0,
        avg_axis=1,
        measurement_flips=exec_results[0]["measurement_flips.meas"],
        pauli_signs=exec_results[0].get("pauli_signs", None),
        postselect_mask=postsel_mask,
        rescale_factors=factors,
    )
    res_ps = np.array(res_ps)
    evs.append(res_ps[:, 0][0])

experiments = ["PNA", "PNA+TREX", "PNA+PS", "PNA+PS+TREX"]
colors = ["#d9d9d9", "#b0b0b0", "#7f7f7f", "#4c4c4c"]
plt.bar(experiments, evs[1:], color=colors)
plt.axhline(y=1, color="green", linestyle="--", linewidth=2, label="Ideal")
plt.axhline(y=evs[0], color="red", linestyle="--", linewidth=2, label="Unmitigated")
plt.ylabel("Expectation value", fontsize=14)

plt.title(r"30q Mirrored Ising, 10 Trotter steps, $\theta_{rx}=\frac{\pi}{8}$", fontsize=14)
plt.legend(loc="upper left", bbox_to_anchor=(1.05, 1), borderaxespad=0.0)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
