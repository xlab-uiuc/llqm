"""
Validate the shared Pauli-Lindblad noise model against both of its consumers.

Four checks, all offline against a fake backend:

  1. With uniform rates the model *is* a depolarizing channel, so its
     quasi-probabilities must equal Mitiq's closed-form depolarizing
     coefficients to machine precision.
  2. Every operation of a transpiled circuit gets a representation, and the
     sampling overhead Mitiq measures matches the model's gamma.
  3. PNA: the model defines the simulated noise (injected as Aer
     PauliLindbladError instructions) and mitigates it, so the mitigated
     expectation value must return to the noiseless one.
  4. PEC: same idea through the sampling path, which also checks that the
     sampled Paulis are placed correctly relative to each gate.

Run with ``python -m qem_profiler.scripts.experiments.validate_pauli_lindblad``.
The multiprocessing guard matters: qiskit-addon-pna spawns workers.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer.primitives import EstimatorV2
from qiskit_ibm_runtime.fake_provider import FakeFez

from qem_profiler.src.backends.base import BackendInfo
from qem_profiler.src.techniques.noise import (
    build_pauli_lindblad_model,
    depolarizing_generator_rate,
    local_quasi_probabilities,
)
from qem_profiler.src.utils.config import BackendConfig, BackendType

logger = logging.getLogger(__name__)


def fake_backend_info(backend) -> BackendInfo:
    return BackendInfo(
        backend=backend,
        source_backend=backend,
        service=None,
        kind=BackendType.IBM.FAKE_IBM,
        config=BackendConfig(backend_type=BackendType.IBM.FAKE_IBM),
        name=backend.name,
        num_qubits=backend.num_qubits,
        is_noisy=True,
    )


def trotter_circuit(num_qubits: int, steps: int) -> QuantumCircuit:
    """Kicked-Ising style circuit in the FakeFez basis (rz / sx / cz)."""
    circuit = QuantumCircuit(num_qubits)
    for _ in range(steps):
        for qubit in range(num_qubits):
            circuit.rz(np.pi / 8, qubit)
            circuit.sx(qubit)
        for start in (0, 1):
            for i in range(start, num_qubits - 1, 2):
                circuit.cz(i, i + 1)
    return circuit


def check_depolarizing_limit() -> None:
    """Uniform rates must reproduce Mitiq's depolarizing coefficients exactly."""
    print("[1] uniform rates == depolarizing")
    for epsilon in (1e-4, 1e-2, 5e-2):
        # 1 qubit: average gate error r = eps/2 for a depolarizing parameter eps.
        rate = depolarizing_generator_rate(epsilon / 2, 1)
        labels, etas = local_quasi_probabilities({(p, (0,)): rate for p in "XYZ"}, (0,))
        expected = {"I": 1 + 0.75 * epsilon / (1 - epsilon)}
        expected.update({p: -0.25 * epsilon / (1 - epsilon) for p in "XYZ"})
        got = {"".join(label): eta for label, eta in zip(labels, etas)}
        error_1q = max(abs(got[k] - v) for k, v in expected.items())

        # 2 qubits: r = 3 eps / 4.
        rate = depolarizing_generator_rate(3 * epsilon / 4, 2)
        rates = {(p, (q,)): rate for p in "XYZ" for q in (0, 1)}
        rates.update({(a + b, (0, 1)): rate for a in "XYZ" for b in "XYZ"})
        labels, etas = local_quasi_probabilities(rates, (0, 1))
        positive = 1 + (15 / 16) * epsilon / (1 - epsilon)
        negative = -(1 / 16) * epsilon / (1 - epsilon)
        got = {"".join(label): eta for label, eta in zip(labels, etas)}
        error_2q = max(
            abs(got["II"] - positive),
            max(abs(v - negative) for k, v in got.items() if k != "II"),
        )

        print(f"    eps={epsilon:<6g} 1q err={error_1q:.2e}  2q err={error_2q:.2e}")
        assert error_1q < 1e-12 and error_2q < 1e-12


def check_representation_coverage(backend) -> None:
    """Every op of a transpiled circuit must have a representation."""
    print("\n[2] representation coverage on a transpiled circuit")
    num_qubits = 5
    pass_manager = generate_preset_pass_manager(
        backend=backend, optimization_level=0, initial_layout=list(range(num_qubits))
    )
    isa = pass_manager.run(trotter_circuit(num_qubits, 2))
    model = build_pauli_lindblad_model(
        fake_backend_info(backend), isa, source="calibration"
    )
    summary = model.summary()
    print(f"    layers={summary['num_layers']} generators={summary['num_generators']} "
          f"gamma={summary['gamma']:.5f} dropped={summary['dropped_rate']:.2e}")

    from mitiq.pec import sample_circuit

    representations = model.to_mitiq_representations()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, _, norm = sample_circuit(isa, representations, random_state=0, num_samples=1)
    missing = [w for w in caught if "No representation" in str(w.message)]
    print(f"    {len(representations)} representations, sampling norm {norm:.5f}, "
          f"{len(missing)} unrepresented ops")
    assert not missing
    # The exact 1-norm is slightly below the exp(2 sum lambda) bound.
    assert norm <= model.gate_local_gamma * (1 + 1e-9)


def check_pna(backend) -> None:
    """PNA must cancel the model it was handed."""
    print("\n[3] PNA against its own model")
    num_qubits = 5
    model = build_pauli_lindblad_model(
        fake_backend_info(backend), trotter_circuit(num_qubits, 3), source="calibration"
    )
    noisy = model.to_noisy_circuit()
    ideal = model.to_noisy_circuit(insert_errors=False)
    observable = SparsePauliOp.from_sparse_list(
        [("ZZZ", [1, 2, 3], 1.0)], num_qubits=num_qubits
    )

    from qiskit_addon_pna import generate_noise_mitigating_observable

    mitigating = generate_noise_mitigating_observable(
        noisy, observable, max_err_terms=200_000, max_obs_terms=200_000,
        atol=1e-6, num_processes=1,
    )

    estimator = EstimatorV2(options={
        "backend_options": {"method": "density_matrix"}, "default_precision": 0.0,
    })
    values = estimator.run([
        (ideal, observable), (noisy, observable), (noisy, mitigating),
    ]).result()
    exact, raw, mitigated = (float(v.data.evs) for v in values)

    print(f"    observable {len(observable)} terms -> {len(mitigating)} terms")
    print(f"    ideal={exact:+.6f}  noisy={raw:+.6f} ({abs(raw - exact):.2e})  "
          f"PNA={mitigated:+.6f} ({abs(mitigated - exact):.2e})")
    assert abs(mitigated - exact) < abs(raw - exact) / 5


def check_pec(backend, num_samples: int = 4000, scale: float = 20.0) -> None:
    """PEC must cancel the model it was built from.

    The rates are scaled up so the bias is well clear of the Monte-Carlo error.
    """
    print("\n[4] PEC against its own model")
    num_qubits = 3
    circuit = trotter_circuit(num_qubits, 2)
    model = build_pauli_lindblad_model(
        fake_backend_info(backend), circuit, source="calibration"
    ).scaled(scale)
    noise_model = model.to_aer_noise_model()
    observable = SparsePauliOp.from_sparse_list(
        [("ZZ", [0, 2], 1.0)], num_qubits=num_qubits
    )

    def expectation(circ: QuantumCircuit, noisy: bool) -> float:
        options = {"method": "density_matrix"}
        if noisy:
            options["noise_model"] = noise_model
        estimator = EstimatorV2(
            options={"backend_options": options, "default_precision": 0.0}
        )
        return float(estimator.run([(circ, observable)]).result()[0].data.evs)

    from mitiq import pec

    exact = expectation(circuit, False)
    raw = expectation(circuit, True)
    mitigated = pec.execute_with_pec(
        circuit=circuit,
        executor=lambda circ: expectation(circ, True),
        representations=model.to_mitiq_representations(),
        num_samples=num_samples,
        random_state=7,
    )

    print(f"    gamma={model.gamma:.4f} over {num_samples} samples")
    print(f"    ideal={exact:+.6f}  noisy={raw:+.6f} ({abs(raw - exact):.2e})  "
          f"PEC={mitigated:+.6f} ({abs(mitigated - exact):.2e})")
    assert abs(mitigated - exact) < abs(raw - exact) / 5


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    backend = FakeFez()
    check_depolarizing_limit()
    check_representation_coverage(backend)
    check_pna(backend)
    check_pec(backend)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
