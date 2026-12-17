"""Pauli-Lindblad and depolarizing noise models: deterministic checks."""

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit

from llqm.backends.ibm.aer import fake_device
from llqm.techniques.noise import (
    build_pauli_lindblad_model,
    depolarizing_generator_rate,
    generator_rate_to_gate_error,
    local_depolarizing_representations,
    local_quasi_probabilities,
    pauli_fidelities,
    pna_log_scale_factor,
)


def test_depolarizing_rate_round_trip_and_fidelities():
    for error, n in ((1e-3, 1), (2e-2, 2)):
        rate = depolarizing_generator_rate(error, n)
        assert generator_rate_to_gate_error(rate, n) == pytest.approx(error)
    # Equal rates on all 15 two-qubit generators give a depolarizing channel: every
    # non-identity Pauli fidelity is the same.
    rate = depolarizing_generator_rate(0.02, 2)
    rates = {}
    for a in "IXYZ":
        for b in "IXYZ":
            if a + b != "II":
                key = (a + b).replace("I", "")
                qubits = tuple(q for q, c in zip((0, 1), a + b, strict=False) if c != "I")
                rates[(key, qubits)] = rate
    labels, fidelities = pauli_fidelities(rates, (0, 1))
    assert fidelities[0] == 1 and np.allclose(fidelities[1:], fidelities[1])
    assert fidelities[1] == pytest.approx(1 - 0.02 * 4 / 3)
    _, etas = local_quasi_probabilities(rates, (0, 1))
    assert etas.sum() == pytest.approx(1.0) and etas[0] > 1


def test_calibration_model_records_fallbacks_and_overheads():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    model = build_pauli_lindblad_model(None, qc, fallback_1q_error=1e-3, fallback_2q_error=1e-2)
    summary = model.summary()
    assert summary["fallback_gate_errors"] == 3 and summary["num_layers"] == 2
    assert model.rate_mass == pytest.approx(15 * depolarizing_generator_rate(1e-2, 2) * 2
                                            + 3 * depolarizing_generator_rate(1e-3, 1))
    assert summary["log10_gamma"] == pytest.approx(2 * model.rate_mass / math.log(10))
    # The addon's factor is about e^{sum lambda}, half the PEC exponent.
    assert pna_log_scale_factor(model) == pytest.approx(model.rate_mass, rel=0.05)
    representations = model.to_mitiq_representations()
    assert all(abs(sum(rep.coeffs) - 1) < 1e-9 for rep in representations)
    with pytest.raises(ValueError, match="unknown rate source"):
        build_pauli_lindblad_model(None, qc, source="guess")


def test_device_calibration_is_used_when_available():
    from qiskit import transpile

    device = fake_device("fake_manila")
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    compiled = transpile(qc, backend=device, optimization_level=0, initial_layout=[0, 1])
    model = build_pauli_lindblad_model(device.target, compiled)
    assert model.metadata["fallback_gate_errors"] == 0 and model.rate_mass > 0
    representations, summary = local_depolarizing_representations(device.target, compiled)
    assert summary["fallback_gate_errors"] == 0 and len(representations) == summary["num_representations"]
