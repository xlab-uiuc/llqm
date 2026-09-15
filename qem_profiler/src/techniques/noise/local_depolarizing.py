"""
Mitiq's local depolarizing noise model, written in Pauli-Lindblad form.

Mitiq's ``represent_operation_with_local_depolarizing_noise`` assumes every
gate :math:`\\mathcal{U}` on :math:`k` qubits is followed by a tensor product of
single-qubit depolarizing channels,

.. math::

    \\mathcal{D}(\\rho) = (1 - p)\\,\\rho + \\tfrac{p}{3}\\,(X\\rho X + Y\\rho Y + Z\\rho Z),

with ``p`` the ``noise_level``. Every non-identity Pauli fidelity of
:math:`\\mathcal{D}` is :math:`1 - 4p/3`. A Pauli-Lindblad channel with the
weight-1 generators X, Y, Z at a common rate :math:`\\lambda` has fidelity
:math:`e^{-4\\lambda}`, so the two channels are *exactly* equal for

.. math:: \\lambda = -\\ln(1 - 4p/3) / 4 .

qiskit-addon-pna only reads ``PauliLindbladError`` instructions, so this is the
form it needs. The model is returned as a :class:`PauliLindbladNoiseModel`
with one layer per gate, matching Mitiq's per-gate noise placement, so every
consumer of that class (``to_noisy_circuit`` for PNA, ``to_mitiq_representations``
for PEC, ``to_aer_noise_model`` for simulation) works unchanged. Note that the
model's ``num_layers`` therefore counts gates.
"""

from __future__ import annotations

import logging
import math

from qiskit.circuit import QuantumCircuit

from qem_profiler.src.backends.base import BackendInfo
from qem_profiler.src.techniques.noise.pauli_lindblad import (
    PAULIS,
    SKIP_OPS,
    LayerNoiseModel,
    PauliLindbladNoiseModel,
    _attribute_to_gates,
    _lookup_gate_error,
    _RawLayer,
)

logger = logging.getLogger(__name__)


def local_depolarizing_generator_rate(noise_level: float) -> float:
    """Per-qubit X/Y/Z rate of the PL channel equal to Mitiq's local depolarizing channel.

    Args:
        noise_level: Mitiq's ``noise_level`` ``p``, the total Pauli error
            probability of each single-qubit depolarizing channel.

    Returns:
        The rate to assign to each of X, Y and Z on every qubit of the gate.
    """
    # Guard against calibration junk (negative, NaN, or p >= 3/4, the fully depolarizing limit).
    if not math.isfinite(noise_level) or noise_level <= 0.0:
        return 0.0
    fidelity = max(1.0 - 4.0 * noise_level / 3.0, 1e-12)
    return -math.log(fidelity) / 4.0


def build_local_depolarizing_model(
    backend_info: BackendInfo,
    circuit: QuantumCircuit,
    *,
    noise_level: float | None = None,
    fallback_1q_error: float = 1e-4,
    fallback_2q_error: float = 1e-2,
) -> PauliLindbladNoiseModel:
    """Build Mitiq's local depolarizing model for a transpiled circuit.

    As in ``PEC_Mitiq``, a gate's reported average gate error is used directly
    as Mitiq's ``noise_level``, so PNA and PEC runs see the same model.

    Args:
        backend_info: Backend the circuit was transpiled for.
        circuit: An ISA circuit; qubit indices are taken as physical indices.
        noise_level: Noise level applied to every gate. ``None`` takes each
            gate's reported gate error instead.
        fallback_1q_error: Noise level for 1q gates without calibration.
        fallback_2q_error: Noise level for 2q gates without calibration.

    Returns:
        A :class:`PauliLindbladNoiseModel` with one layer per gate.
    """
    backend = backend_info.source_backend or backend_info.backend
    layers: list[LayerNoiseModel] = []

    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name in SKIP_OPS:
            continue
        qubits = tuple(circuit.find_bit(q).index for q in instruction.qubits)
        if len(qubits) > 2:
            logger.warning(
                "Skipping %d-qubit operation %s: the model is defined on 1q and "
                "2q gates only.", len(qubits), operation.name,
            )
            continue

        raw = _RawLayer(index=len(layers))
        (raw.two_qubit if len(qubits) == 2 else raw.one_qubit).append((operation, qubits))

        level = noise_level
        if level is None:
            level = _lookup_gate_error(backend, operation.name, qubits)
            if level is None:
                level = fallback_2q_error if len(qubits) == 2 else fallback_1q_error
                log = logger.warning if len(qubits) == 2 else logger.debug
                log("No calibration for %s%s, using fallback error=%g",
                    operation.name, qubits, level)

        layer = LayerNoiseModel(
            index=raw.index,
            num_qubits=circuit.num_qubits,
            qubits=raw.qubits,
            edges=raw.edges,
            operations=[(operation, qubits)],
            metadata={"noise_level": level},
        )
        rate = local_depolarizing_generator_rate(level)
        for qubit in qubits:
            for pauli in PAULIS:
                layer.add_rate(pauli, (qubit,), rate)

        _attribute_to_gates(layer, raw)
        layers.append(layer)

    model = PauliLindbladNoiseModel(
        num_qubits=circuit.num_qubits,
        layers=layers,
        source="local_depolarizing",
        metadata={"backend": backend_info.name, "noise_level": noise_level},
    )

    logger.info(
        "Built local depolarizing model on %d qubits: %d gates, %d generators, gamma=%.4g",
        circuit.num_qubits, len(layers),
        sum(layer.num_generators for layer in layers), model.gamma,
    )
    return model
