"""
Probabilistic Error Cancellation (PEC) on a noisy IBM Aer simulator using Mitiq.

Strategy for building OperationRepresentations
----------------------------------------------
Aer's NoiseModel.from_backend(...) installs three kinds of noise on the simulator:
    1. depolarizing error per gate
    2. thermal relaxation (T1/T2) per gate
    3. readout error per measurement

Mitiq's analytical PEC representations only handle simple noise models
(local/global depolarizing, amplitude damping). The standard practical workaround
-- used in IBM/Mitiq's own benchmarks -- is to *approximate* the full backend
noise as a local depolarizing channel whose strength is matched to the backend's
reported `gate_error` for each (gate, qubits) tuple. This won't perfectly cancel
the T1/T2 or readout components, but it is the right first thing to try and is
what the literature does for case 1 ("simple analytical noise model") in the
Mitiq PEC user guide.

Pipeline:
    ideal_circuit
       -> transpile to backend's native gate set + physical qubits
       -> for each (gate, qubits) pair: read gate_error from backend.properties()
       -> build a list of OperationRepresentation objects (one per unique op)
       -> hand the *transpiled* circuit + reps to mitiq.pec.execute_with_pec
"""

from pathlib import Path
import json
import functools

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager

from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime import EstimatorV2 as Estimator
from qiskit_aer.noise import NoiseModel
from qiskit_aer import AerSimulator

from mitiq import pec
from mitiq.pec.representations.depolarizing import (
    represent_operation_with_local_depolarizing_noise,
)


# ---------------------------------------------------------------------------
# 1. Circuit + observable definitions (unchanged from the original script)
# ---------------------------------------------------------------------------
def trotter_circuit():
    num_trotter_steps = 10
    n = 10
    rx_angle = np.pi / 2

    qc = QuantumCircuit(n, name=f"trotter_n{n}_d{num_trotter_steps}")
    for _step in range(num_trotter_steps):
        qc.rx(rx_angle, range(n))
        for first_qubit in (1, 2):
            for idx in range(first_qubit, n, 2):
                # equivalent to Rzz(-pi/2)
                qc.sdg([idx - 1, idx])
                qc.cz(idx - 1, idx)

    id_pauli = Pauli("I" * n)
    observable = SparsePauliOp([id_pauli.dot(Pauli("Z"), [i]) for i in range(n)]) / n

    circuit = QuantumCircuit(n, name=f"mirror_{qc.name}")
    circuit.compose(qc, inplace=True)
    circuit.barrier()
    circuit.compose(qc.inverse(), inplace=True)
    # NOTE: do NOT measure_active() here -- mitiq+Estimator handles measurement.
    # measure_active() left in would force us into a Sampler workflow and
    # complicate the executor signature for PEC.
    return circuit, observable


def basic_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    observable = SparsePauliOp([Pauli("ZZ")])
    return qc, observable


# ---------------------------------------------------------------------------
# 2. Load API key + spin up backends
# ---------------------------------------------------------------------------
cwd = Path.cwd()
with open(str(cwd.parent.parent) + "/apikey.json", "r") as f:
    data = json.load(f)
token = data["apikey"]

service = QiskitRuntimeService(token=token)
source_backend = service.backend("ibm_kingston", use_fractional_gates=True)

noise_model = NoiseModel.from_backend(source_backend, readout_error=False)
noisy_backend = AerSimulator(noise_model=noise_model)
ideal_backend = AerSimulator()


# ---------------------------------------------------------------------------
# 3. Executor (Mitiq-compatible)
# ---------------------------------------------------------------------------
# Mitiq's PEC calls executor(circuit) -> float. We therefore make the observable
# a bound argument via functools.partial below. The executor takes an *already
# transpiled* circuit so PEC is applied at the level of the physical gates whose
# error rates we know.

def execute(
    circuit: QuantumCircuit,
    observable: SparsePauliOp,
    shots: int = 4096,
    noisy: bool = True,
    pre_transpiled: bool = False,
) -> float:
    """Run `circuit` on the noisy or ideal Aer backend and return <observable>.

    Args:
        circuit: a QuantumCircuit. If ``pre_transpiled`` is False, it is
            transpiled with optimization_level=0 against the chosen backend
            (so the gate set matches what we built representations for).
            If True, it is assumed to already match the backend's ISA -- this
            is the path Mitiq's PEC uses, since we transpile *once* up front
            and PEC samples variants of that transpiled circuit.
        observable: SparsePauliOp. If ``pre_transpiled`` is True, ``observable``
            must already have been laid out with ``apply_layout(...)``.
        shots: shots per circuit execution.
        noisy: which Aer backend to use.
    """
    backend = noisy_backend if noisy else ideal_backend

    if pre_transpiled:
        exec_circuit = circuit
        exec_observable = observable
    else:
        pm = generate_preset_pass_manager(backend=backend, optimization_level=0)
        exec_circuit = pm.run(circuit)
        exec_observable = observable.apply_layout(exec_circuit.layout)

    estimator = Estimator(mode=backend)
    estimator.options.default_shots = shots

    job = estimator.run([(exec_circuit, exec_observable)])
    return float(job.result()[0].data.evs)


# ---------------------------------------------------------------------------
# 4. Build PEC representations from backend.properties()
# ---------------------------------------------------------------------------
# For each (gate_name, physical_qubits) tuple that appears in the transpiled
# circuit, we build a one-instruction QuantumCircuit on those same physical
# qubits and ask Mitiq to represent it under local-depolarizing noise whose
# strength is read from backend.properties().gate_error(...).

# Ops that are not unitary / shouldn't be mitigated:
_SKIP_OPS = {"barrier", "measure", "reset", "delay", "snapshot"}


def build_pec_representations(
    transpiled_circuit: QuantumCircuit,
    backend_properties,
    fallback_1q_error: float = 1e-4,
    fallback_2q_error: float = 1e-2,
    verbose: bool = True,
):
    """Generate a list[OperationRepresentation] -- one per unique (op, qubits)
    pair in the transpiled circuit -- using the backend's reported gate errors
    as local depolarizing noise levels.

    Notes:
        * `backend.properties().gate_error(name, qubits)` returns the average
          gate infidelity reported by IBM's calibration data. We feed this
          directly as `noise_level` to mitiq.
        * Ops with no calibration entry fall back to ``fallback_*_error``.
        * Cache key is (gate_name, tuple(physical_qubit_indices)).
    """
    cache = {}
    representations = []

    # Need a stable mapping from circuit qubit objects to integer indices
    qubit_to_index = {q: i for i, q in enumerate(transpiled_circuit.qubits)}
    num_qubits = transpiled_circuit.num_qubits

    for instr in transpiled_circuit.data:
        op = instr.operation
        name = op.name

        if name in _SKIP_OPS:
            continue

        phys_qubits = tuple(qubit_to_index[q] for q in instr.qubits)
        key = (name, phys_qubits, tuple(np.round(op.params, 10)) if op.params else ())

        if key in cache:
            continue

        # Look up the calibrated gate error for this (gate, qubits) tuple.
        try:
            err = backend_properties.gate_error(name, list(phys_qubits))
        except Exception:
            err = None

        if err is None or not (0.0 <= err < 1.0):
            err = fallback_2q_error if len(phys_qubits) >= 2 else fallback_1q_error
            if verbose:
                print(f"  [warn] no calibration for {name} on {phys_qubits}, "
                      f"using fallback eps={err}")

        # Build a one-instruction circuit on the FULL register so that the
        # qubit indices match the transpiled circuit's layout. Mitiq's
        # represent_operation_with_local_depolarizing_noise treats the
        # circuit's qubits as the operation's support.
        single_op_circ = QuantumCircuit(num_qubits)
        single_op_circ.append(op, instr.qubits)

        rep = represent_operation_with_local_depolarizing_noise(
            ideal_operation=single_op_circ,
            noise_level=err,
        )
        cache[key] = rep
        representations.append(rep)

        if verbose:
            print(f"  rep built: {name}{phys_qubits}  eps={err:.5g}")

    if verbose:
        print(f"Total unique representations: {len(representations)}")
    return representations


# ---------------------------------------------------------------------------
# 5. Putting it together: ideal value, noisy value, PEC value
# ---------------------------------------------------------------------------
def run_pec_demo(circuit_factory=trotter_circuit, max_overhead: int = 50,
                 shots_per_circuit: int = 4096):
    num_samples = max_overhead * shots_per_circuit
    circuit, observable = circuit_factory()

    # --- 5a. Reference values (unmitigated) ---
    ideal_value = execute(circuit, observable, noisy=False)
    noisy_value = execute(circuit, observable, noisy=True)
    print(f"Ideal value: {ideal_value:.5f}")
    print(f"Noisy value: {noisy_value:.5f}")
    print(f"Error without mitigation: {abs(ideal_value - noisy_value):.5f}")

    # --- 5b. Transpile ONCE so PEC samples variants of that fixed circuit ---
    pm = generate_preset_pass_manager(backend=noisy_backend, optimization_level=0)
    transpiled = pm.run(circuit)
    transpiled_obs = observable.apply_layout(transpiled.layout)

    print("\nBuilding PEC representations from backend properties...")
    properties = source_backend.properties()
    reps = build_pec_representations(transpiled, properties, verbose=False)
    print(f"Built {len(reps)} representations.")

    # --- 5c. Wire up a Mitiq-compatible executor ---
    pec_executor = functools.partial(
        execute,
        observable=transpiled_obs,
        shots=shots_per_circuit,
        noisy=True,
        pre_transpiled=True,
    )

    # --- 5d. Run PEC ---
    print(f"\nRunning execute_with_pec with num_samples={num_samples}...")
    pec_value = pec.execute_with_pec(
        circuit=transpiled,
        executor=pec_executor,
        representations=reps,
        num_samples=num_samples,
        random_state=0,
    )
    print(f"\nPEC value:   {pec_value:.5f}")
    print(f"Error without PEC: {abs(ideal_value - noisy_value):.5f}")
    print(f"Error with    PEC: {abs(ideal_value - pec_value):.5f}")
    return ideal_value, noisy_value, pec_value


if __name__ == "__main__":
    # Start with the small circuit -- PEC overhead on the 10-qubit Trotter
    # mirror circuit is large, so debug with basic_circuit() first.
    #run_pec_demo(circuit_factory=basic_circuit, max_overhead=50)
    run_pec_demo(circuit_factory=trotter_circuit, max_overhead=10)
