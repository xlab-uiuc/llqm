"""Noise models shared by PEC and PNA: sparse Pauli-Lindblad and local depolarizing.

A sparse Pauli-Lindblad (PL) model (van den Berg et al., arXiv:2201.09866)
assigns each circuit layer the channel
``prod_k (w_k rho + (1 - w_k) P_k rho P_k)`` with ``w_k = (1 + e^{-2 lambda_k}) / 2``,
whose generators are the weight-1 Paulis on the layer's qubits and the
weight-2 Paulis on its two-qubit gate edges. PNA consumes one PL channel per
layer (``to_noisy_circuit``); PEC (Mitiq) consumes exact quasi-probability
representations per gate (``to_mitiq_representations``), obtained by a
Walsh-Hadamard transform of the inverse Pauli fidelities.

Rates come from one of two sources:

- ``calibration``: synthesized from the calibrated gate errors of a
  backend target. Each gate's rate is the PL equivalent of a depolarizing
  channel of its reported error, so this source carries no correlated-noise
  information. Gates without a calibrated error use explicit fallback
  errors, and how many did is recorded in the model's metadata.
- ``learned``: rates measured by a provider noise learner on the circuit's
  layers (``apply_learned_rates``), available only on IBM hardware.

Models built here take a compilation target and a compiled circuit; they do
not hold live backend handles.
"""

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

__all__ = [
    "PauliLindbladNoiseModel", "LayerNoiseModel", "GateNoise", "GateKey", "build_pauli_lindblad_model",
    "depolarizing_generator_rate", "generator_rate_to_gate_error", "pauli_fidelities",
    "local_quasi_probabilities", "local_depolarizing_representations", "pna_log_scale_factor",
    "MAX_LOG_FLOAT",
]

PAULIS = ("X", "Y", "Z")
SKIP_OPS = frozenset({"barrier", "measure", "reset", "delay", "snapshot", "initialize", "id"})
# Natural log of the largest float64; a factor beyond exp(MAX_LOG_FLOAT) overflows.
MAX_LOG_FLOAT = math.log(np.finfo(float).max)

type GeneratorKey = tuple[str, tuple[int, ...]]


def depolarizing_generator_rate(avg_gate_error: float, num_qubits: int) -> float:
    """Return the per-generator rate whose PL channel equals a depolarizing channel.

    Equal rates on all ``4^k - 1`` generators give Pauli fidelity
    ``exp(-4^k lambda)``; matching ``1 - p`` with ``p = r d / (d - 1)``
    gives ``lambda = -ln(1 - r d / (d - 1)) / 4^k``.
    """
    dim = 2 ** num_qubits
    p = avg_gate_error * dim / (dim - 1)
    if not math.isfinite(p) or p <= 0.0:
        return 0.0
    p = min(p, 1.0 - 1e-12)
    return -math.log1p(-p) / (4 ** num_qubits)


def generator_rate_to_gate_error(rate: float, num_qubits: int) -> float:
    """Invert ``depolarizing_generator_rate``."""
    dim = 2 ** num_qubits
    return (1.0 - math.exp(-rate * 4 ** num_qubits)) * (dim - 1) / dim


def canonical_generator(label: str, qubits: Sequence[int]) -> GeneratorKey | None:
    """Return a generator in ascending qubit order without identity factors, or None."""
    pairs = sorted((int(q), c) for c, q in zip(label, qubits, strict=False) if c != "I")
    if not pairs:
        return None
    return "".join(c for _, c in pairs), tuple(q for q, _ in pairs)


@dataclass(frozen=True)
class GateKey:
    """Identity of a gate instance: name, physical qubits, rounded parameters."""

    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...]


def _gate_key(operation: Any, qubits: tuple[int, ...]) -> GateKey:
    params = tuple(float(np.round(float(p), 10)) for p in operation.params) if operation.params else ()
    return GateKey(operation.name, qubits, params)


@dataclass
class GateNoise:
    """The part of a layer's model attributed to one gate (never double counted)."""

    key: GateKey
    operation: Any
    qubits: tuple[int, ...]
    rates: dict[GeneratorKey, float] = field(default_factory=dict)

    @property
    def gamma(self) -> float:
        """PEC overhead of inverting this gate's sub-model, ``exp(2 sum |lambda|)``."""
        return math.exp(2.0 * sum(abs(r) for r in self.rates.values()))


@dataclass
class LayerNoiseModel:
    """The PL channel of one layer of a compiled circuit."""

    index: int
    num_qubits: int
    qubits: tuple[int, ...]
    edges: tuple[tuple[int, ...], ...]
    rates: dict[GeneratorKey, float] = field(default_factory=dict)
    gates: list[GateNoise] = field(default_factory=list)
    operations: list[tuple[Any, tuple[int, ...]]] = field(default_factory=list)
    dropped_rate: float = 0.0

    def add_rate(self, label: str, qubits: Sequence[int], rate: float) -> None:
        """Add a generator rate; PL channels compose by adding rates."""
        key = canonical_generator(label, qubits)
        if key is not None and rate:
            self.rates[key] = self.rates.get(key, 0.0) + rate

    def sorted_rates(self) -> list[tuple[GeneratorKey, float]]:
        return sorted(self.rates.items(), key=lambda kv: (kv[0][1], kv[0][0]))

    def to_aer_error(self) -> tuple[Any, tuple[int, ...]]:
        """Return ``(PauliLindbladError, qubits)`` for this layer."""
        return _to_aer_error(self.rates, self.qubits), self.qubits


@dataclass
class PauliLindbladNoiseModel:
    """A sparse PL model of a compiled circuit: one channel per layer."""

    num_qubits: int
    layers: list[LayerNoiseModel]
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def rate_mass(self) -> float:
        """Return ``sum |lambda|`` over every generator."""
        return float(sum(abs(r) for layer in self.layers for r in layer.rates.values()))

    @property
    def log_gamma(self) -> float:
        """Return ``ln gamma = 2 sum |lambda|`` (PEC sampling overhead), finite even when gamma overflows."""
        return 2.0 * self.rate_mass

    @property
    def gate_local_log_gamma(self) -> float:
        """Return ``ln`` of the overhead of the gate-attributed (Mitiq-representable) part."""
        return 2.0 * sum(abs(r) for layer in self.layers for g in layer.gates for r in g.rates.values())

    def summary(self) -> dict[str, Any]:
        """Return a JSON description for provenance."""
        rates = [r for layer in self.layers for r in layer.rates.values()]
        return {"source": self.source, "num_qubits": self.num_qubits, "num_layers": len(self.layers),
                "num_generators": len(rates), "rate_mass": self.rate_mass,
                "log10_gamma": self.log_gamma / math.log(10),
                "gate_local_log10_gamma": self.gate_local_log_gamma / math.log(10),
                "pna_log_scale_factor": pna_log_scale_factor(self),
                "median_rate": float(np.median(rates)) if rates else 0.0,
                "dropped_rate": float(sum(layer.dropped_rate for layer in self.layers)), **self.metadata}

    def to_noisy_circuit(self) -> Any:
        """Rebuild the circuit with each layer's PL error after its gates (what PNA reads)."""
        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(self.num_qubits)
        for layer in self.layers:
            for operation, qubits in layer.operations:
                circuit.append(operation, list(qubits))
            if layer.rates:
                error, qubits = layer.to_aer_error()
                circuit.append(error, list(qubits))
        return circuit

    def to_aer_noise_model(self) -> Any:
        """Return an Aer NoiseModel attaching each gate's sub-model to that gate.

        It covers the gate-local part of the model, which is exactly what
        PEC inverts, so it serves as a known ground truth for PEC tests.
        """
        from qiskit_aer.noise import NoiseModel

        model, seen = NoiseModel(), set()
        for layer in self.layers:
            for gate in layer.gates:
                if gate.rates and gate.key not in seen:
                    seen.add(gate.key)
                    model.add_quantum_error(_to_aer_error(gate.rates, gate.qubits), gate.key.name, list(gate.qubits))
        return model

    def scaled(self, factor: float) -> "PauliLindbladNoiseModel":
        """Return a copy with every rate multiplied by ``factor``."""
        layers = [LayerNoiseModel(layer.index, layer.num_qubits, layer.qubits, layer.edges,
                                  {k: r * factor for k, r in layer.rates.items()},
                                  [GateNoise(g.key, g.operation, g.qubits, {k: r * factor for k, r in g.rates.items()})
                                   for g in layer.gates], list(layer.operations), layer.dropped_rate * factor)
                  for layer in self.layers]
        return PauliLindbladNoiseModel(self.num_qubits, layers, self.source, {**self.metadata, "rate_scale": factor})

    def to_mitiq_representations(self, *, include_idle_identity: bool = True) -> list[Any]:
        """Return exact Mitiq quasi-probability representations, one per gate instance.

        A gate occurring in several layers with different rates gets their
        mean, because Mitiq holds one representation per gate and qubits.
        """
        from mitiq.pec.types.types import NoisyOperation, OperationRepresentation
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import IGate, XGate, YGate, ZGate

        paulis = {"X": XGate(), "Y": YGate(), "Z": ZGate()}
        merged: dict[GateKey, list[GateNoise]] = defaultdict(list)
        for layer in self.layers:
            for gate in layer.gates:
                merged[gate.key].append(gate)
        representations = []
        for key, occurrences in merged.items():
            rates: dict[GeneratorKey, float] = defaultdict(float)
            for gate in occurrences:
                for generator, rate in gate.rates.items():
                    rates[generator] += rate / len(occurrences)
            base = QuantumCircuit(self.num_qubits)
            base.append(occurrences[0].operation, list(key.qubits))
            if not rates:
                representations.append(OperationRepresentation(base, [NoisyOperation(base)], [1.0]))
                continue
            labels, etas = local_quasi_probabilities(dict(rates), key.qubits)
            noisy, coeffs = [], []
            for label, eta in zip(labels, etas, strict=False):
                circuit = base.copy()
                for char, qubit in zip(label, key.qubits, strict=False):
                    if char != "I":
                        circuit.append(paulis[char], [qubit])
                noisy.append(NoisyOperation(circuit))
                coeffs.append(float(eta))
            representations.append(OperationRepresentation(base, noisy, coeffs))
        if include_idle_identity:
            active = {q for key in merged for q in key.qubits}
            for qubit in range(self.num_qubits):
                if qubit not in active:
                    idle = QuantumCircuit(self.num_qubits)
                    idle.append(IGate(), [qubit])
                    representations.append(OperationRepresentation(idle, [NoisyOperation(idle)], [1.0]))
        return representations


def pna_log_scale_factor(model: PauliLindbladNoiseModel) -> float:
    """Return ``ln`` of the factor qiskit-addon-pna multiplies the observable by.

    The addon accumulates ``prod_k (1 + e^{2 lambda_k}) / 2`` (about
    ``e^{sum lambda}`` for small rates), which overflows float64 once this
    exceeds ``MAX_LOG_FLOAT`` (about 709.8).
    """
    return float(sum(math.log((1 + math.exp(2 * r)) / 2) for layer in model.layers for r in layer.rates.values()))


def _to_aer_error(rates: Mapping[GeneratorKey, float], qubits: Sequence[int]) -> Any:
    from qiskit.quantum_info import PauliList
    from qiskit_aer.noise import PauliLindbladError

    position = {q: i for i, q in enumerate(qubits)}
    labels, values = [], []
    for (label, gen_qubits), rate in sorted(rates.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        dense = ["I"] * len(qubits)
        for char, qubit in zip(label, gen_qubits, strict=False):
            dense[position[qubit]] = char
        labels.append("".join(reversed(dense)))
        values.append(rate)
    return PauliLindbladError(PauliList(labels), values)


def _symplectic(labels: Sequence[Sequence[str]]) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[c in "XY" for c in label] for label in labels], dtype=np.int8)
    z = np.array([[c in "ZY" for c in label] for label in labels], dtype=np.int8)
    return x, z


def pauli_fidelities(rates: Mapping[GeneratorKey, float],
                     qubits: Sequence[int]) -> tuple[list[tuple[str, ...]], np.ndarray]:
    """Return every Pauli Q on ``qubits`` and ``f_Q = exp(-2 sum_k lambda_k <P_k, Q>)``."""
    position = {q: i for i, q in enumerate(qubits)}
    labels = list(product("IXYZ", repeat=len(qubits)))
    obs_x, obs_z = _symplectic(labels)
    generators, values = [], []
    for (label, gen_qubits), rate in rates.items():
        dense = ["I"] * len(qubits)
        for char, qubit in zip(label, gen_qubits, strict=False):
            dense[position[qubit]] = char
        generators.append(dense)
        values.append(rate)
    if not generators:
        return labels, np.ones(len(labels))
    gen_x, gen_z = _symplectic(generators)
    anticommutes = (gen_x @ obs_z.T + gen_z @ obs_x.T) % 2
    return labels, np.exp(-2.0 * (np.asarray(values) @ anticommutes))


def local_quasi_probabilities(rates: Mapping[GeneratorKey, float],
                              qubits: Sequence[int]) -> tuple[list[tuple[str, ...]], np.ndarray]:
    """Return the quasi-probabilities ``eta_P`` of the inverse PL channel on ``qubits``.

    ``eta_P = 4^-k sum_Q (-1)^<P,Q> / f_Q``; they sum to 1.
    """
    labels, fidelities = pauli_fidelities(rates, qubits)
    x, z = _symplectic(labels)
    signs = 1 - 2 * ((x @ z.T + z @ x.T) % 2)
    return labels, signs @ (1.0 / fidelities) / (4 ** len(qubits))


@dataclass
class _RawLayer:
    index: int
    two_qubit: list = field(default_factory=list)
    one_qubit: list = field(default_factory=list)

    @property
    def edges(self) -> tuple[tuple[int, ...], ...]:
        return tuple(qubits for _, qubits in self.two_qubit)

    @property
    def qubits(self) -> tuple[int, ...]:
        return tuple(sorted({q for _, qs in self.two_qubit + self.one_qubit for q in qs}))


def extract_layers(circuit: Any) -> list[_RawLayer]:
    """Split a compiled circuit into hard cycles: each DAG layer with two-qubit gates closes one.

    Single-qubit gates join the cycle they run alongside or ahead of, the
    layering convention of the noise learner.
    """
    from qiskit.converters import circuit_to_dag

    dag = circuit_to_dag(circuit)
    index = {bit: i for i, bit in enumerate(circuit.qubits)}
    layers, current = [], _RawLayer(0)
    for dag_layer in dag.layers():
        for node in dag_layer["graph"].op_nodes():
            if node.op.name in SKIP_OPS:
                continue
            qubits = tuple(index[q] for q in node.qargs)
            if len(qubits) == 1:
                current.one_qubit.append((node.op, qubits))
            elif len(qubits) == 2:
                current.two_qubit.append((node.op, qubits))
            else:
                raise ValueError(f"the sparse PL model covers 1q and 2q gates; found {len(qubits)}-qubit {node.op.name}")
        if current.two_qubit:
            layers.append(current)
            current = _RawLayer(len(layers))
    if current.one_qubit:
        layers.append(current)
    return layers


def _gate_error(target: Any, name: str, qubits: Sequence[int]) -> float | None:
    """Return the calibrated error of ``name`` on ``qubits`` (either order), or None."""
    if target is None or name not in getattr(target, "operation_names", ()):
        return None
    properties = target[name]
    for key in (tuple(qubits), tuple(reversed(qubits))):
        entry = properties.get(key) if properties is not None else None
        if entry is not None and entry.error is not None:
            return float(entry.error)
    return None


def _calibration_rates(layer: LayerNoiseModel, raw: _RawLayer, target: Any, fallback_1q: float,
                       fallback_2q: float, missing: list[str]) -> None:
    for operation, qubits in raw.two_qubit:
        error = _gate_error(target, operation.name, qubits)
        if error is None:
            error = fallback_2q
            missing.append(f"{operation.name}{list(qubits)}")
        rate = depolarizing_generator_rate(error, 2)
        a, b = qubits
        for pauli in PAULIS:
            layer.add_rate(pauli, (a,), rate)
            layer.add_rate(pauli, (b,), rate)
        for first in PAULIS:
            for second in PAULIS:
                layer.add_rate(first + second, (a, b), rate)
    for operation, qubits in raw.one_qubit:
        error = _gate_error(target, operation.name, qubits)
        if error is None:
            error = fallback_1q
            missing.append(f"{operation.name}{list(qubits)}")
        rate = depolarizing_generator_rate(error, 1)
        for pauli in PAULIS:
            layer.add_rate(pauli, qubits, rate)


def _attribute_to_gates(layer: LayerNoiseModel, raw: _RawLayer) -> None:
    """Attribute each generator to one gate; non-gate-local generators are dropped and counted.

    Generators on a two-qubit gate's edge (or either of its qubits) belong
    to that gate; other weight-1 generators to the last one-qubit gate on
    their qubit.
    """
    gates, owner, edge_owner = [], {}, {}
    for operation, qubits in raw.two_qubit:
        gate = GateNoise(_gate_key(operation, qubits), operation, qubits)
        gates.append(gate)
        edge_owner[tuple(sorted(qubits))] = gate
        for qubit in qubits:
            owner[qubit] = gate
    for operation, qubits in raw.one_qubit:
        gate = GateNoise(_gate_key(operation, qubits), operation, qubits)
        gates.append(gate)
        if qubits[0] not in owner or owner[qubits[0]].qubits == qubits:
            owner[qubits[0]] = gate
    for key, rate in layer.rates.items():
        _, qubits = key
        gate = owner.get(qubits[0]) if len(qubits) == 1 else edge_owner.get(tuple(sorted(qubits)))
        if gate is None or not set(qubits) <= set(gate.qubits):
            layer.dropped_rate += abs(rate)
            continue
        gate.rates[key] = gate.rates.get(key, 0.0) + rate
    layer.gates = gates


def build_pauli_lindblad_model(target: Any, circuit: Any, *, source: str = "calibration",
                               learned: Sequence[Any] | None = None, fallback_1q_error: float = 1e-4,
                               fallback_2q_error: float = 1e-2) -> PauliLindbladNoiseModel:
    """Build a sparse PL model for a compiled ``circuit``.

    ``source="calibration"`` synthesizes rates from ``target``'s errors.
    ``source="learned"`` uses ``learned``: layer errors returned by a
    provider noise learner (objects with ``circuit``, ``qubits``, and
    ``error.generators``/``error.rates``), matched to layers by their edges.
    Fallback gate errors and unmatched layers are recorded in metadata.
    """
    raw_layers = extract_layers(circuit)
    layers = [LayerNoiseModel(raw.index, circuit.num_qubits, raw.qubits, raw.edges,
                              operations=list(raw.one_qubit) + list(raw.two_qubit)) for raw in raw_layers]
    metadata: dict[str, Any] = {}
    if source == "calibration":
        missing: list[str] = []
        for layer, raw in zip(layers, raw_layers, strict=False):
            _calibration_rates(layer, raw, target, fallback_1q_error, fallback_2q_error, missing)
        metadata.update(fallback_gate_errors=len(missing), fallback_examples=missing[:10],
                        fallback_1q_error=fallback_1q_error, fallback_2q_error=fallback_2q_error)
    elif source == "learned":
        if not learned:
            raise ValueError("a learned model needs noise learner results")
        metadata["unmatched_layers"] = apply_learned_rates(layers, raw_layers, learned)
    else:
        raise ValueError(f"unknown rate source {source!r}; expected 'calibration' or 'learned'")
    for layer, raw in zip(layers, raw_layers, strict=False):
        _attribute_to_gates(layer, raw)
    return PauliLindbladNoiseModel(circuit.num_qubits, layers, source, metadata)


def apply_learned_rates(layers: Sequence[LayerNoiseModel], raw_layers: Sequence[_RawLayer],
                        learned: Sequence[Any]) -> list[int]:
    """Fill layer rates from noise-learner layer errors; return indices of unmatched entangling layers."""
    by_edges = {}
    for layer_error in learned:
        qubits = list(layer_error.qubits)
        edges = set()
        for inst in layer_error.circuit.data:
            if len(inst.qubits) == 2:
                local = [layer_error.circuit.find_bit(q).index for q in inst.qubits]
                reduced = layer_error.circuit.num_qubits == len(qubits)
                edges.add(tuple(sorted(qubits[i] for i in local) if reduced else sorted(local)))
        by_edges[frozenset(edges)] = layer_error
    unmatched = []
    for layer, raw in zip(layers, raw_layers, strict=False):
        if not raw.two_qubit:
            continue
        layer_error = by_edges.get(frozenset(tuple(sorted(e)) for e in raw.edges))
        if layer_error is None:
            unmatched.append(layer.index)
            continue
        physical = list(layer_error.qubits)
        for generator, rate in zip(layer_error.error.generators, layer_error.error.rates, strict=False):
            label = (generator.to_label() if hasattr(generator, "to_label") else str(generator)).lstrip("+-i")[::-1]
            layer.add_rate(label, physical[:len(label)], float(rate))
    return unmatched


def local_depolarizing_representations(target: Any, circuit: Any, *, fallback_1q_error: float = 1e-4,
                                       fallback_2q_error: float = 1e-2) -> tuple[list[Any], dict[str, Any]]:
    """Return Mitiq local-depolarizing representations for each gate of a compiled circuit.

    The noise level of each gate is its calibrated error in ``target``
    (fallback errors are recorded). Returns ``(representations, summary)``.
    """
    from mitiq.pec.representations.depolarizing import represent_operation_with_local_depolarizing_noise
    from qiskit import QuantumCircuit

    seen, representations, missing = set(), [], []
    index = {q: i for i, q in enumerate(circuit.qubits)}
    for inst in circuit.data:
        if inst.operation.name in SKIP_OPS:
            continue
        qubits = tuple(index[q] for q in inst.qubits)
        key = _gate_key(inst.operation, qubits)
        if key in seen:
            continue
        seen.add(key)
        error = _gate_error(target, inst.operation.name, qubits)
        if error is None or not 0.0 <= error < 1.0:
            error = fallback_2q_error if len(qubits) >= 2 else fallback_1q_error
            missing.append(f"{inst.operation.name}{list(qubits)}")
        single = QuantumCircuit(circuit.num_qubits)
        single.append(inst.operation, list(qubits))
        representations.append(represent_operation_with_local_depolarizing_noise(single, error))
    return representations, {"source": "local_depolarizing", "num_representations": len(representations),
                             "fallback_gate_errors": len(missing), "fallback_examples": missing[:10]}
