"""
Sparse Pauli-Lindblad noise models, shared by PEC and PNA.

Both techniques consume the *same* object: a per-layer sparse Pauli-Lindblad
(PL) channel

.. math::

    \\Lambda(\\rho) = \\prod_{k \\in K}\\big(w_k\\,\\rho + (1 - w_k)\\,P_k \\rho P_k\\big),
    \\qquad w_k = \\tfrac{1}{2}\\left(1 + e^{-2\\lambda_k}\\right)

with a *sparse* generator set :math:`K` matching the device topology
(van den Berg, Minev, Kandala, Temme, arXiv:2201.09866):

  * ``K1`` = {X_i, Y_i, Z_i} for every qubit ``i`` in the layer support
  * ``K2`` = {P (x) Q : P, Q in {X, Y, Z}} for every 2q gate edge in the layer

They differ only in how the model is spent:

  * PNA  (:mod:`qiskit_addon_pna`) wants one :class:`~qiskit.quantum_info.PauliLindbladMap`
    per layer, indexed in outer-circuit physical qubit order, and propagates the
    inverted generators into the observable.
  * PEC  (Mitiq) wants a list of :class:`~mitiq.pec.types.OperationRepresentation`,
    i.e. an explicit quasi-probability decomposition per *gate*, and samples from it.

``LayerNoiseModel.to_pauli_lindblad_map`` serves the first, and
``PauliLindbladNoiseModel.to_mitiq_representations`` serves the second by
Walsh-Hadamard transforming the layer's Pauli fidelities into exact
quasi-probabilities (see :func:`local_quasi_probabilities`).

Two sources of rates are supported:

  ``"calibration"``
      Synthesize :math:`\\lambda_k` from the backend's reported gate errors.
      Cheap, works offline against fake/Aer backends, and is exactly equivalent
      to a per-gate depolarizing channel (see :func:`depolarizing_generator_rate`),
      so it carries *no* correlated-noise information: it only puts the
      depolarizing assumption into PL form.

  ``"learned"``
      Run :class:`~qiskit_ibm_runtime.NoiseLearner` on the extracted layers.
      This is the real protocol from the paper (twirled layer repetition +
      fidelity-decay fit) and is the only source that resolves the weight-2
      rates independently. Requires a real IBM backend / session.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Sequence

import numpy as np

from qiskit.circuit import Instruction, QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import PauliLindbladMap, QubitSparsePauliList

from qem_profiler.src.backends.base import BackendInfo

logger = logging.getLogger(__name__)

PAULIS = ("X", "Y", "Z")

#: Instructions that carry no coherent action and get no representation.
SKIP_OPS = frozenset(
    {"barrier", "measure", "reset", "delay", "snapshot", "initialize", "id"}
)

#: A generator of the PL model: a Pauli label plus the physical qubits it acts
#: on, ``label[i]`` applying to ``qubits[i]`` with ``qubits`` strictly ascending.
#: This is exactly the format taken by ``PauliLindbladMap.from_sparse_list``.
GeneratorKey = tuple[str, tuple[int, ...]]


# ----------------------------------------------------------------------------
# Rate conversions
# ----------------------------------------------------------------------------

def depolarizing_generator_rate(avg_gate_error: float, num_qubits: int) -> float:
    """Per-generator rate of the PL model that *exactly* equals a depolarizing channel.

    On ``k`` qubits, assigning the same rate :math:`\\lambda` to every one of the
    :math:`4^k - 1` non-identity generators makes every non-identity Pauli
    fidelity equal, because each non-identity Pauli anticommutes with exactly
    :math:`4^k / 2` of them.  The resulting channel is therefore depolarizing
    with :math:`f = e^{-4^k \\lambda}`.

    Inverting that against a reported average gate error ``r``:
    a depolarizing channel :math:`(1-p)\\rho + p I/d` has :math:`r = p (d-1)/d`
    and :math:`f = 1 - p`, hence

    .. math:: \\lambda = -\\ln\\!\\big(1 - r\\,d/(d-1)\\big) \\big/ 4^k .

    Args:
        avg_gate_error: Average gate error (``Target`` / ``BackendProperties``
            report this, it is the RB EPG).
        num_qubits: Number of qubits the gate acts on.

    Returns:
        The rate to assign to every generator supported on those qubits.
    """
    dim = 2 ** num_qubits
    p = avg_gate_error * dim / (dim - 1)
    # Guard against calibration junk (negative, NaN, or error >= depolarizing limit).
    if not math.isfinite(p) or p <= 0.0:
        return 0.0
    p = min(p, 1.0 - 1e-12)
    return -math.log1p(-p) / (4 ** num_qubits)


def generator_rate_to_gate_error(rate: float, num_qubits: int) -> float:
    """Inverse of :func:`depolarizing_generator_rate` (for reporting / round trips)."""
    dim = 2 ** num_qubits
    p = 1.0 - math.exp(-rate * 4 ** num_qubits)
    return p * (dim - 1) / dim


# ----------------------------------------------------------------------------
# Model containers
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class GateKey:
    """Identity of a gate *instance* for caching / Mitiq representation lookup."""
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...]


@dataclass
class GateNoise:
    """The slice of a layer's PL model attributed to one gate.

    PEC needs noise attached to gates (Mitiq matches representations against
    individual circuit operations), while the PL model is defined per layer.
    Every layer generator is attributed to at most one gate, so the per-gate
    sub-models never double count. Generators that straddle two gates of the
    same layer cannot be expressed gate-locally and are dropped, which is
    tracked in :attr:`LayerNoiseModel.dropped_rate`.
    """
    key: GateKey
    operation: Instruction
    qubits: tuple[int, ...]
    rates: dict[GeneratorKey, float] = field(default_factory=dict)

    @property
    def gamma(self) -> float:
        """Sampling overhead of inverting this gate's sub-model, ``exp(2 sum |lambda|)``."""
        return math.exp(2.0 * sum(abs(r) for r in self.rates.values()))

    def to_aer_error(self) -> Any:
        """``qiskit_aer.noise.PauliLindbladError`` for this gate's sub-model."""
        return _to_aer_error(self.rates, self.qubits)


@dataclass
class LayerNoiseModel:
    """The sparse PL channel of a single circuit layer (one hard cycle)."""
    index: int
    num_qubits: int                                     # width of the outer circuit
    qubits: tuple[int, ...]                             # physical support of the layer
    edges: tuple[tuple[int, int], ...]                  # 2q gate edges in this layer
    rates: dict[GeneratorKey, float] = field(default_factory=dict)
    gates: list[GateNoise] = field(default_factory=list)
    operations: list[tuple[Instruction, tuple[int, ...]]] = field(default_factory=list)
    ref: str | None = None                              # samplomatic InjectNoise ref
    box_qubits: tuple[int, ...] | None = None           # full qubit list of the box
    dropped_rate: float = 0.0                           # rate mass not attributable to a gate
    metadata: dict[str, Any] = field(default_factory=dict)

    # -- consumers --

    def to_pauli_lindblad_map(self) -> PauliLindbladMap:
        """PL map over the *full* register, in physical qubit order (what PNA wants)."""
        if not self.rates:
            return PauliLindbladMap.identity(self.num_qubits)
        return PauliLindbladMap.from_sparse_list(
            [(label, list(qubits), rate) for (label, qubits), rate in self.sorted_rates()],
            num_qubits=self.num_qubits,
        )

    def to_noise_learner_result(self) -> Any:
        """Package as a ``NoiseLearnerV3Result``, the object PNA's pipeline consumes."""
        from qiskit_ibm_runtime.noise_learner_v3.noise_learner_v3_result import (
            NoiseLearnerV3Result,
        )

        generators, rates = [], []
        for (label, qubits), rate in self.sorted_rates():
            generators.append(
                QubitSparsePauliList.from_sparse_list(
                    [(label, tuple(qubits))], num_qubits=self.num_qubits
                )
            )
            rates.append(rate)
        return NoiseLearnerV3Result.from_generators(
            generators=generators,
            rates=rates,
            metadata={"qubits": list(self.qubits), **self.metadata},
        )

    def to_aer_error(self) -> tuple[Any, tuple[int, ...]]:
        """``(qiskit_aer.noise.PauliLindbladError, qubits)`` for this layer.

        Lets a simulator be seeded with exactly this model, which is how PEC and
        PNA get compared against a known ground truth: the same object that
        mitigates the circuit also defines the noise being simulated.
        """
        return _to_aer_error(dict(self.rates), self.qubits), self.qubits

    # -- helpers --

    def sorted_rates(self) -> list[tuple[GeneratorKey, float]]:
        """Generators in a stable order (by qubits, then label)."""
        return sorted(self.rates.items(), key=lambda kv: (kv[0][1], kv[0][0]))

    def add_rate(self, label: str, qubits: Sequence[int], rate: float) -> None:
        """Accumulate a generator rate. PL channels compose by *adding* rates."""
        key = canonical_generator(label, qubits)
        if key is not None and rate:
            self.rates[key] = self.rates.get(key, 0.0) + rate

    @property
    def gamma(self) -> float:
        """Sampling overhead of inverting this layer, ``exp(2 sum |lambda|)``."""
        return math.exp(2.0 * sum(abs(r) for r in self.rates.values()))

    @property
    def num_generators(self) -> int:
        return len(self.rates)


@dataclass
class PauliLindbladNoiseModel:
    """A sparse Pauli-Lindblad model for a whole circuit: one channel per layer."""
    num_qubits: int
    layers: list[LayerNoiseModel]
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    # -- PNA consumers --

    def to_pauli_lindblad_maps(self) -> list[PauliLindbladMap]:
        return [layer.to_pauli_lindblad_map() for layer in self.layers]

    def to_noise_learner_result(self) -> Any:
        """``NoiseLearnerV3Results`` mirroring what a real learner job would return.

        Noiseless layers (a measurement box, say) are omitted, since a result
        with no generators cannot be constructed. Match results to layers by ref
        rather than by position, or use :meth:`refs_to_noise_models`.
        """
        from qiskit_ibm_runtime.noise_learner_v3.noise_learner_v3_result import (
            NoiseLearnerV3Results,
        )

        return NoiseLearnerV3Results(
            data=[
                layer.to_noise_learner_result()
                for layer in self.layers
                if layer.rates
            ],
            metadata={"source": self.source, **self.metadata},
        )

    def refs_to_noise_models(self) -> dict[str, PauliLindbladMap]:
        """``{InjectNoise ref: PauliLindbladMap}``, the third argument of
        :func:`qiskit_addon_pna.generate_noise_mitigating_observable`.

        Each map is restricted to the qubits of its box, which is the width PNA
        expects when it turns the map into a ``PauliLindbladError`` instruction.
        Only available for a model built with
        :func:`build_pauli_lindblad_model_from_boxed`, since the refs come from
        the boxed circuit's annotations.
        """
        # Boxes without an InjectNoise annotation (the measurement box, say)
        # carry no noise to inject and are simply absent from the mapping.
        missing = [
            layer.index for layer in self.layers if layer.ref is None and layer.rates
        ]
        if missing:
            raise ValueError(
                f"Layers {missing} carry noise but have no InjectNoise ref. Build "
                "the model with build_pauli_lindblad_model_from_boxed(...) on a "
                "circuit boxed with inject_noise_targets set."
            )
        # PNA appends the layer's error on the box's own qubits, so each map is
        # narrowed to that box: index i of the map is the i-th smallest physical
        # qubit of the box.  For a box spanning the whole register this is a
        # no-op.
        refs = {}
        for layer in self.layers:
            if layer.ref is None:
                continue
            pauli_map = layer.to_pauli_lindblad_map()
            if layer.box_qubits is not None:
                pauli_map = pauli_map.keep_qubits(list(layer.box_qubits))
            refs[layer.ref] = pauli_map
        return refs

    # -- PEC consumer --

    def to_mitiq_representations(
        self, atol: float = 0.0, include_idle_identity: bool = True
    ) -> list[Any]:
        """Exact quasi-probability representations, one per unique gate instance.

        Each gate's sub-model is a Pauli channel on its own qubits, so its
        inverse is obtained exactly by transforming Pauli fidelities:

        .. math::
            \\eta_P = \\frac{1}{4^k}\\sum_Q (-1)^{\\langle P, Q\\rangle_{sp}} f_Q^{-1},
            \\qquad f_Q = e^{-2\\sum_k \\lambda_k \\langle P_k, Q\\rangle_{sp}}

        which reduces exactly to Mitiq's closed-form depolarizing coefficients
        when all rates are equal.

        A gate that appears in several layers with different rates gets the mean
        of its rates, because Mitiq keys representations by the ideal operation
        and cannot hold two representations for the same gate on the same qubits.

        Args:
            atol: Drop basis elements with ``|eta| <= atol`` (0 keeps all
                :math:`4^k` terms). Dropping terms biases the estimator, so
                leave at 0 unless the basis size is a real problem.
            include_idle_identity: Also emit a trivial representation for every
                idle qubit of the register. Mitiq's Qiskit conversion stamps an
                ``id`` on each idle qubit, and without a representation for it
                every sampled circuit raises a "no representation found"
                warning per idle qubit.

        Returns:
            A list of ``mitiq.pec.types.OperationRepresentation``.
        """
        from mitiq.pec.types import NoisyOperation, OperationRepresentation
        from qiskit.circuit.library import IGate, XGate, YGate, ZGate

        pauli_gates = {"X": XGate(), "Y": YGate(), "Z": ZGate()}

        # Merge per-gate sub-models across layers.
        merged: dict[GateKey, list[GateNoise]] = defaultdict(list)
        for layer in self.layers:
            for gate in layer.gates:
                merged[gate.key].append(gate)

        representations = []
        for key, occurrences in merged.items():
            rates: dict[GeneratorKey, float] = defaultdict(float)
            for gate in occurrences:
                for gen, rate in gate.rates.items():
                    rates[gen] += rate / len(occurrences)
            if len(occurrences) > 1 and len({
                tuple(sorted(g.rates.items())) for g in occurrences
            }) > 1:
                logger.debug(
                    "Gate %s%s appears in %d layers with different rates; "
                    "Mitiq holds one representation per gate, so the rates were averaged.",
                    key.name, key.qubits, len(occurrences),
                )

            operation = occurrences[0].operation
            qubits = occurrences[0].qubits

            # Single-op circuit on the full register: Mitiq matches representations
            # against circuit operations with qubit equality, so the physical
            # indices have to line up with the transpiled circuit.
            base = QuantumCircuit(self.num_qubits)
            base.append(operation, list(qubits))

            if not rates:
                # No noise attributed to this gate: the ideal op represents itself.
                representations.append(
                    OperationRepresentation(base, [NoisyOperation(base)], [1.0])
                )
                continue

            labels, etas = local_quasi_probabilities(dict(rates), qubits)

            noisy_operations, coeffs = [], []
            for label, eta in zip(labels, etas):
                if atol and abs(eta) <= atol:
                    continue
                circuit = base.copy()
                for char, qubit in zip(label, qubits):
                    if char != "I":
                        circuit.append(pauli_gates[char], [qubit])
                noisy_operations.append(NoisyOperation(circuit))
                coeffs.append(float(eta))

            representations.append(
                OperationRepresentation(base, noisy_operations, coeffs)
            )

        if include_idle_identity:
            active = {q for key in merged for q in key.qubits}
            for qubit in range(self.num_qubits):
                if qubit in active:
                    continue
                idle = QuantumCircuit(self.num_qubits)
                idle.append(IGate(), [qubit])
                representations.append(
                    OperationRepresentation(idle, [NoisyOperation(idle)], [1.0])
                )

        return representations

    def to_noisy_circuit(self, insert_errors: bool = True) -> QuantumCircuit:
        """Rebuild the circuit with this model's noise inserted after each layer.

        The result is what PNA calls an "unboxed" circuit: gates interleaved with
        ``qiskit_aer`` ``PauliLindbladError`` instructions, which both
        :func:`qiskit_addon_pna.generate_noise_mitigating_observable` and the Aer
        simulator read directly.

        The rebuilt circuit contains only the gates that entered the model:
        barriers, measurements and resets are dropped, and gates inside a layer
        may be reordered (they act on disjoint qubits, so the unitary is
        unchanged).
        """
        circuit = QuantumCircuit(self.num_qubits)
        for layer in self.layers:
            for operation, qubits in layer.operations:
                circuit.append(operation, list(qubits))
            if insert_errors and layer.rates:
                error, qubits = layer.to_aer_error()
                circuit.append(error, list(qubits))
        return circuit

    def to_aer_noise_model(self) -> Any:
        """An Aer ``NoiseModel`` attaching each gate's sub-model to that gate.

        Unlike :meth:`to_noisy_circuit` this follows the *gates*, so it also
        applies to the Pauli-inserted circuits PEC samples. It is therefore the
        simulator setup that lets PEC be tested against a known ground truth,
        and it only covers the gate-local part of the model (see
        :attr:`LayerNoiseModel.dropped_rate`).
        """
        from qiskit_aer.noise import NoiseModel

        noise_model = NoiseModel()
        seen: set[GateKey] = set()
        for layer in self.layers:
            for gate in layer.gates:
                if not gate.rates or gate.key in seen:
                    continue
                seen.add(gate.key)
                noise_model.add_quantum_error(
                    gate.to_aer_error(), gate.key.name, list(gate.qubits)
                )
        return noise_model

    def scaled(self, factor: float) -> PauliLindbladNoiseModel:
        """A copy with every rate multiplied by ``factor`` (noise gain studies)."""
        layers = []
        for layer in self.layers:
            scaled_layer = LayerNoiseModel(
                index=layer.index,
                num_qubits=layer.num_qubits,
                qubits=layer.qubits,
                edges=layer.edges,
                rates={key: rate * factor for key, rate in layer.rates.items()},
                gates=[
                    GateNoise(
                        key=gate.key,
                        operation=gate.operation,
                        qubits=gate.qubits,
                        rates={key: rate * factor for key, rate in gate.rates.items()},
                    )
                    for gate in layer.gates
                ],
                operations=list(layer.operations),
                ref=layer.ref,
                dropped_rate=layer.dropped_rate * factor,
                metadata=dict(layer.metadata),
            )
            layers.append(scaled_layer)
        return PauliLindbladNoiseModel(
            num_qubits=self.num_qubits,
            layers=layers,
            source=self.source,
            metadata={**self.metadata, "rate_scale": factor},
        )

    # -- reporting --

    @property
    def gamma(self) -> float:
        """Total PEC sampling overhead of the model, ``prod_layers exp(2 sum |lambda|)``."""
        return math.prod(layer.gamma for layer in self.layers)

    @property
    def gate_local_gamma(self) -> float:
        """Overhead of the gate-attributed (Mitiq-representable) part of the model."""
        return math.prod(
            gate.gamma for layer in self.layers for gate in layer.gates
        )

    def summary(self) -> dict[str, Any]:
        """Compact description, suitable for dropping into result metadata."""
        rates = [r for layer in self.layers for r in layer.rates.values()]
        weight_two = [
            r for layer in self.layers
            for (label, _), r in layer.rates.items() if len(label) == 2
        ]
        return {
            "source": self.source,
            "num_qubits": self.num_qubits,
            "num_layers": len(self.layers),
            "num_generators": sum(layer.num_generators for layer in self.layers),
            "num_weight_two_generators": len(weight_two),
            "total_rate": float(sum(rates)),
            "median_rate": float(np.median(rates)) if rates else 0.0,
            "gamma": self.gamma,
            "gate_local_gamma": self.gate_local_gamma,
            "dropped_rate": float(sum(layer.dropped_rate for layer in self.layers)),
            **self.metadata,
        }


# ----------------------------------------------------------------------------
# Simulation helpers
# ----------------------------------------------------------------------------

def _to_aer_error(rates: dict[GeneratorKey, float], qubits: Sequence[int]) -> Any:
    """``qiskit_aer.noise.PauliLindbladError`` for a sub-model over ``qubits``."""
    from qiskit.quantum_info import PauliList
    from qiskit_aer.noise import PauliLindbladError

    position = {q: i for i, q in enumerate(qubits)}
    labels, values = [], []
    for (label, gen_qubits), rate in sorted(rates.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        dense = ["I"] * len(qubits)
        for char, qubit in zip(label, gen_qubits):
            dense[position[qubit]] = char
        labels.append("".join(reversed(dense)))  # PauliList labels are little-endian
        values.append(rate)
    return PauliLindbladError(PauliList(labels), values)


# ----------------------------------------------------------------------------
# Pauli algebra
# ----------------------------------------------------------------------------

def canonical_generator(label: str, qubits: Sequence[int]) -> GeneratorKey | None:
    """Normalize a generator to ascending qubit order, dropping identity factors.

    Returns ``None`` if the Pauli is proportional to the identity (the
    corresponding Lindblad generator is the zero map).
    """
    pairs = sorted(
        (int(q), char) for char, q in zip(label, qubits) if char != "I"
    )
    if not pairs:
        return None
    return "".join(char for _, char in pairs), tuple(q for q, _ in pairs)


def _symplectic_arrays(labels: Sequence[Sequence[str]]) -> tuple[np.ndarray, np.ndarray]:
    """``(x, z)`` bit matrices for a list of Pauli labels, one row per label."""
    x = np.array([[c in "XY" for c in label] for label in labels], dtype=np.int8)
    z = np.array([[c in "ZY" for c in label] for label in labels], dtype=np.int8)
    return x, z


def pauli_fidelities(
    rates: dict[GeneratorKey, float], qubits: Sequence[int]
) -> tuple[list[tuple[str, ...]], np.ndarray]:
    """Pauli fidelities of a PL channel restricted to ``qubits``.

    ``f_Q = exp(-2 sum_k lambda_k <P_k, Q>_sp)`` for every Pauli ``Q`` on those
    qubits, enumerated as tuples of characters aligned with ``qubits``.
    """
    num = len(qubits)
    position = {q: i for i, q in enumerate(qubits)}

    labels = list(product("IXYZ", repeat=num))
    obs_x, obs_z = _symplectic_arrays(labels)

    gen_labels = []
    gen_rates = []
    for (label, gen_qubits), rate in rates.items():
        dense = ["I"] * num
        for char, qubit in zip(label, gen_qubits):
            dense[position[qubit]] = char
        gen_labels.append(dense)
        gen_rates.append(rate)

    if not gen_labels:
        return labels, np.ones(len(labels))

    gen_x, gen_z = _symplectic_arrays(gen_labels)
    # <P_k, Q>_sp for every (generator, observable Pauli) pair.
    anticommutes = (gen_x @ obs_z.T + gen_z @ obs_x.T) % 2
    return labels, np.exp(-2.0 * (np.asarray(gen_rates) @ anticommutes))


def local_quasi_probabilities(
    rates: dict[GeneratorKey, float], qubits: Sequence[int]
) -> tuple[list[tuple[str, ...]], np.ndarray]:
    """Quasi-probabilities of the *inverse* PL channel on ``qubits``.

    The inverse of a Pauli channel is the quasi-Pauli channel whose Pauli
    fidelities are ``1 / f_Q``; the quasi-probabilities follow from the
    Walsh-Hadamard transform

    .. math:: \\eta_P = 4^{-k} \\sum_Q (-1)^{\\langle P, Q \\rangle_{sp}} f_Q^{-1}

    which sums to 1 by construction (only ``Q = I`` survives the inner sum).

    Returns:
        ``(labels, etas)`` where ``labels[i][j]`` is the Pauli applied to
        ``qubits[j]`` for basis element ``i``.
    """
    labels, fidelities = pauli_fidelities(rates, qubits)
    x, z = _symplectic_arrays(labels)
    signs = 1 - 2 * ((x @ z.T + z @ x.T) % 2)
    etas = signs @ (1.0 / fidelities) / (4 ** len(qubits))
    return labels, etas


# ----------------------------------------------------------------------------
# Layer extraction
# ----------------------------------------------------------------------------

@dataclass
class _RawLayer:
    """A hard cycle of the circuit before any noise is attached."""
    index: int
    two_qubit: list[tuple[Instruction, tuple[int, ...]]] = field(default_factory=list)
    one_qubit: list[tuple[Instruction, tuple[int, ...]]] = field(default_factory=list)
    ref: str | None = None
    box_qubits: tuple[int, ...] | None = None

    @property
    def edges(self) -> tuple[tuple[int, int], ...]:
        return tuple(qubits for _, qubits in self.two_qubit)  # type: ignore[misc]

    @property
    def qubits(self) -> tuple[int, ...]:
        support: set[int] = set()
        for _, qubits in self.two_qubit + self.one_qubit:
            support.update(qubits)
        return tuple(sorted(support))


def extract_layers(circuit: QuantumCircuit) -> list[_RawLayer]:
    """Split a circuit into hard cycles, the unit a PL model is defined on.

    Uses the DAG's ASAP layers: 2q gates inside one DAG layer are disjoint by
    construction, so each DAG layer containing 2q gates closes a cycle.  1q
    gates accumulate into the cycle they run alongside or ahead of, which is the
    layering convention the noise learner uses (the entangling layer plus the
    single-qubit gates dressed onto it).
    """
    dag = circuit_to_dag(circuit)
    index_of = {bit: i for i, bit in enumerate(circuit.qubits)}

    layers: list[_RawLayer] = []
    current = _RawLayer(index=0)

    for dag_layer in dag.layers():
        for node in dag_layer["graph"].op_nodes():
            if node.op.name in SKIP_OPS:
                continue
            qubits = tuple(index_of[q] for q in node.qargs)
            if len(qubits) == 1:
                current.one_qubit.append((node.op, qubits))
            elif len(qubits) == 2:
                current.two_qubit.append((node.op, qubits))
            else:
                logger.warning(
                    "Skipping %d-qubit operation %s: the sparse PL model is "
                    "defined on 1q and 2q gates only.", len(qubits), node.op.name,
                )
        if current.two_qubit:
            layers.append(current)
            current = _RawLayer(index=len(layers))

    if current.one_qubit:
        layers.append(current)

    return layers


def _box_body(operation: Any) -> QuantumCircuit | None:
    """The ``QuantumCircuit`` body of a ``BoxOp``."""
    if getattr(operation, "blocks", None):
        return operation.blocks[0]
    for param in getattr(operation, "params", []):
        if hasattr(param, "data"):
            return param
    return None


def extract_layers_from_boxed(boxed_circuit: QuantumCircuit) -> list[_RawLayer]:
    """One layer per unique boxed instruction, carrying its ``InjectNoise`` ref.

    This is the layering PNA actually uses: ``samplomatic`` has already decided
    what a layer is and stamped each box with a ref, so the noise model must be
    keyed by those refs rather than by a layering of our own.
    """
    from samplomatic.annotations import InjectNoise
    from samplomatic.utils import find_unique_box_instructions, get_annotation

    index_of = {bit: i for i, bit in enumerate(boxed_circuit.qubits)}
    instructions = find_unique_box_instructions(
        boxed_circuit, normalize_annotations=None, undress_boxes=True
    )

    layers: list[_RawLayer] = []
    for instruction in instructions:
        physical = [index_of[q] for q in instruction.qubits]
        body = _box_body(instruction.operation)
        annotation = get_annotation(instruction.operation, InjectNoise)

        layer = _RawLayer(
            index=len(layers),
            ref=annotation.ref if annotation is not None else None,
            box_qubits=tuple(sorted(physical)),
        )
        if body is not None:
            inner_index = {bit: i for i, bit in enumerate(body.qubits)}
            for inner in body.data:
                if inner.operation.name in SKIP_OPS:
                    continue
                qubits = tuple(physical[inner_index[q]] for q in inner.qubits)
                if len(qubits) == 1:
                    layer.one_qubit.append((inner.operation, qubits))
                elif len(qubits) == 2:
                    layer.two_qubit.append((inner.operation, qubits))
        layers.append(layer)

    return layers


# ----------------------------------------------------------------------------
# Rate sources
# ----------------------------------------------------------------------------

def _lookup_gate_error(backend: Any, name: str, qubits: Sequence[int]) -> float | None:
    """Average gate error from ``backend.target``, falling back to ``properties()``."""
    target = getattr(backend, "target", None)
    if target is not None and name in getattr(target, "operation_names", ()):
        properties = target[name]
        for key in (tuple(qubits), tuple(reversed(qubits))):
            entry = properties.get(key)
            if entry is not None and entry.error is not None:
                return float(entry.error)

    properties = None
    if hasattr(backend, "properties"):
        try:
            properties = backend.properties()
        except Exception:  # pragma: no cover - provider dependent
            properties = None
    if properties is not None:
        for order in (list(qubits), list(reversed(qubits))):
            try:
                error = properties.gate_error(name, order)
            except Exception:
                continue
            if error is not None and 0.0 <= error < 1.0:
                return float(error)
    return None


def _calibration_rates(
    layer: LayerNoiseModel,
    raw: _RawLayer,
    backend: Any,
    fallback_1q_error: float,
    fallback_2q_error: float,
    idle_qubit_rate: float | None,
) -> None:
    """Fill ``layer.rates`` from the backend's reported gate errors.

    Every gate contributes the uniform PL model equivalent to a depolarizing
    channel of its reported error: 15 generators for a 2q gate (K1 on both
    qubits plus the 9 weight-2 generators on the edge), 3 for a 1q gate.  Rates
    from different gates on the same generator add, which is how PL channels
    compose.
    """
    for operation, qubits in raw.two_qubit:
        error = _lookup_gate_error(backend, operation.name, qubits)
        if error is None:
            error = fallback_2q_error
            logger.warning(
                "No calibration for %s%s, using fallback error=%g",
                operation.name, qubits, error,
            )
        rate = depolarizing_generator_rate(error, 2)
        a, b = qubits
        for pauli in PAULIS:
            layer.add_rate(pauli, (a,), rate)
            layer.add_rate(pauli, (b,), rate)
        for first in PAULIS:
            for second in PAULIS:
                layer.add_rate(first + second, (a, b), rate)

    for operation, qubits in raw.one_qubit:
        error = _lookup_gate_error(backend, operation.name, qubits)
        if error is None:
            error = fallback_1q_error
            logger.debug(
                "No calibration for %s%s, using fallback error=%g",
                operation.name, qubits, error,
            )
        rate = depolarizing_generator_rate(error, 1)
        for pauli in PAULIS:
            layer.add_rate(pauli, qubits, rate)

    if idle_qubit_rate:
        active = {q for _, qubits in raw.two_qubit + raw.one_qubit for q in qubits}
        for qubit in layer.qubits:
            if qubit not in active:
                for pauli in PAULIS:
                    layer.add_rate(pauli, (qubit,), idle_qubit_rate)


def _layer_error_edges(layer_error: Any) -> frozenset[tuple[int, ...]]:
    """Physical 2q edges touched by a ``LayerError``'s circuit."""
    circuit = layer_error.circuit
    qubits = list(layer_error.qubits)
    reduced = circuit.num_qubits == len(qubits)

    edges = set()
    for instruction in circuit.data:
        if len(instruction.qubits) != 2:
            continue
        local = [circuit.find_bit(q).index for q in instruction.qubits]
        # The learner may return the layer either reduced to its own qubits or
        # at full circuit width; only the former needs remapping.
        physical = [qubits[i] for i in local] if reduced else local
        edges.add(tuple(sorted(physical)))
    return frozenset(edges)


def _pauli_label(pauli: Any) -> str:
    """Little-endian Pauli label with any phase prefix stripped."""
    label = pauli.to_label() if hasattr(pauli, "to_label") else str(pauli)
    return label.lstrip("+-i")


def _learned_rates(
    layers: list[LayerNoiseModel],
    raw_layers: list[_RawLayer],
    backend_info: BackendInfo,
    learner_options: dict[str, Any] | None,
) -> None:
    """Fill rates by running the IBM noise learner on the extracted layers.

    This is the protocol of arXiv:2201.09866: each layer is twirled, repeated to
    increasing depth, and its Pauli fidelity decays are fit to the sparse model.
    Requires a real backend or session; local and fake backends are rejected by
    the runtime primitive.
    """
    from qiskit_ibm_runtime import NoiseLearner, NoiseLearnerOptions

    entangling_layers = []
    for raw in raw_layers:
        if not raw.two_qubit:
            continue
        circuit = QuantumCircuit(backend_info.num_qubits)
        for operation, qubits in raw.two_qubit:
            circuit.append(operation, list(qubits))
        entangling_layers.append(circuit)

    if not entangling_layers:
        logger.warning("Circuit has no entangling layers; nothing to learn.")
        return

    options = NoiseLearnerOptions(**(learner_options or {}))
    learner = NoiseLearner(mode=backend_info.backend, options=options)
    job = learner.run(entangling_layers)
    result = job.result()

    # The learner returns one result per *unique* layer, in its own order, so
    # match results back to layers by the set of edges they act on.
    by_edges = {_layer_error_edges(layer_error): layer_error for layer_error in result}

    for layer, raw in zip(layers, raw_layers):
        edges = frozenset(tuple(sorted(edge)) for edge in raw.edges)
        layer_error = by_edges.get(edges)
        if layer_error is None:
            logger.warning(
                "Noise learner returned no result for layer %d on edges %s; "
                "that layer is left noiseless.", layer.index, sorted(edges),
            )
            continue

        physical = list(layer_error.qubits)
        for generator, rate in zip(layer_error.error.generators, layer_error.error.rates):
            label = _pauli_label(generator)[::-1]  # PauliList labels are little-endian
            layer.add_rate(label, physical[: len(label)], float(rate))
        layer.metadata["learner_qubits"] = physical


# ----------------------------------------------------------------------------
# Gate attribution
# ----------------------------------------------------------------------------

def _attribute_to_gates(layer: LayerNoiseModel, raw: _RawLayer) -> None:
    """Split a layer's generators across its gates, without double counting.

    Every gate *occurrence* in the layer gets a :class:`GateNoise` entry, so
    that PEC has a representation for each operation it will meet in the
    circuit, but each generator is attributed to exactly one of them:

      * A generator supported on a 2q gate's edge (weight 2, or weight 1 on
        either of its qubits) belongs to that gate.  Noise is placed *after* the
        entangling layer, matching the PL/PEA convention.
      * A weight-1 generator on a qubit with no 2q gate in the layer belongs to
        the last 1q gate on that qubit in the layer.
      * Anything else (a generator straddling two gates, or sitting on an idle
        qubit) cannot be written as a gate-local channel and is dropped, its
        rate accumulated into ``layer.dropped_rate``.

    Gates left without generators keep an empty sub-model and turn into trivial
    (coefficient 1) representations.
    """
    gates: list[GateNoise] = []
    owner: dict[int, GateNoise] = {}
    edge_owner: dict[tuple[int, ...], GateNoise] = {}

    for operation, qubits in raw.two_qubit:
        gate = GateNoise(key=_gate_key(operation, qubits), operation=operation, qubits=qubits)
        gates.append(gate)
        edge_owner[tuple(sorted(qubits))] = gate
        for qubit in qubits:
            owner[qubit] = gate

    for operation, qubits in raw.one_qubit:
        gate = GateNoise(key=_gate_key(operation, qubits), operation=operation, qubits=qubits)
        gates.append(gate)
        # A 2q gate on this qubit already carries the qubit's noise this layer;
        # otherwise the last 1q gate on the qubit does.
        if qubits[0] not in owner or owner[qubits[0]].qubits == qubits:
            owner[qubits[0]] = gate

    for key, rate in layer.rates.items():
        label, qubits = key
        gate = (
            owner.get(qubits[0]) if len(qubits) == 1
            else edge_owner.get(tuple(sorted(qubits)))
        )
        if gate is None or not set(qubits) <= set(gate.qubits):
            layer.dropped_rate += abs(rate)
            logger.debug(
                "Layer %d: generator %s on %s is not gate-local, dropped from "
                "the PEC representations (rate=%g).", layer.index, label, qubits, rate,
            )
            continue
        gate.rates[key] = gate.rates.get(key, 0.0) + rate

    layer.gates = gates


def _gate_key(operation: Instruction, qubits: tuple[int, ...]) -> GateKey:
    params = tuple(float(np.round(p, 10)) for p in operation.params) if operation.params else ()
    return GateKey(name=operation.name, qubits=qubits, params=params)


# ----------------------------------------------------------------------------
# Builders
# ----------------------------------------------------------------------------

def _build(
    backend_info: BackendInfo,
    raw_layers: list[_RawLayer],
    num_qubits: int,
    source: str,
    fallback_1q_error: float,
    fallback_2q_error: float,
    idle_qubit_rate: float | None,
    learner_options: dict[str, Any] | None,
) -> PauliLindbladNoiseModel:
    if source == "auto":
        from qem_profiler.src.utils.config import BackendType
        source = (
            "learned"
            if backend_info.kind == BackendType.IBM.REAL_IBM
            else "calibration"
        )
    if source not in ("calibration", "learned"):
        raise ValueError(f"Unknown rate source {source!r}, expected 'calibration' or 'learned'.")

    layers = [
        LayerNoiseModel(
            index=raw.index,
            num_qubits=num_qubits,
            qubits=raw.qubits,
            edges=raw.edges,
            operations=list(raw.one_qubit) + list(raw.two_qubit),
            ref=raw.ref,
            box_qubits=raw.box_qubits,
        )
        for raw in raw_layers
    ]

    if source == "calibration":
        backend = backend_info.source_backend or backend_info.backend
        for layer, raw in zip(layers, raw_layers):
            _calibration_rates(
                layer, raw, backend,
                fallback_1q_error, fallback_2q_error, idle_qubit_rate,
            )
    else:
        _learned_rates(layers, raw_layers, backend_info, learner_options)

    for layer, raw in zip(layers, raw_layers):
        _attribute_to_gates(layer, raw)

    model = PauliLindbladNoiseModel(
        num_qubits=num_qubits,
        layers=layers,
        source=source,
        metadata={"backend": backend_info.name},
    )

    logger.info(
        "Built %s Pauli-Lindblad model on %d qubits: %d layers, %d generators, gamma=%.4g",
        source, num_qubits, len(layers),
        sum(layer.num_generators for layer in layers), model.gamma,
    )
    return model


def build_pauli_lindblad_model(
    backend_info: BackendInfo,
    circuit: QuantumCircuit,
    *,
    source: str = "auto",
    fallback_1q_error: float = 1e-4,
    fallback_2q_error: float = 1e-2,
    idle_qubit_rate: float | None = None,
    learner_options: dict[str, Any] | None = None,
) -> PauliLindbladNoiseModel:
    """Build a sparse Pauli-Lindblad model for a transpiled circuit.

    Args:
        backend_info: Backend the circuit was transpiled for.
        circuit: An ISA circuit; qubit indices are taken as physical indices.
        source: ``"calibration"`` (synthesize rates from reported gate errors),
            ``"learned"`` (run the IBM noise learner, real backends only), or
            ``"auto"`` (learn on real hardware, synthesize otherwise).
        fallback_1q_error: Gate error assumed for 1q gates without calibration.
        fallback_2q_error: Gate error assumed for 2q gates without calibration.
        idle_qubit_rate: If set, weight-1 rate added to qubits idle in a layer.
        learner_options: Passed to ``NoiseLearnerOptions`` when learning.

    Returns:
        A :class:`PauliLindbladNoiseModel` ready for PEC or PNA.
    """
    raw_layers = extract_layers(circuit)
    return _build(
        backend_info, raw_layers, circuit.num_qubits, source,
        fallback_1q_error, fallback_2q_error, idle_qubit_rate, learner_options,
    )


def build_pauli_lindblad_model_from_boxed(
    backend_info: BackendInfo,
    boxed_circuit: QuantumCircuit,
    *,
    source: str = "auto",
    fallback_1q_error: float = 1e-4,
    fallback_2q_error: float = 1e-2,
    idle_qubit_rate: float | None = None,
    learner_options: dict[str, Any] | None = None,
) -> PauliLindbladNoiseModel:
    """Same as :func:`build_pauli_lindblad_model`, but layers come from the boxed
    circuit's unique box instructions so that each layer keeps its ``InjectNoise``
    ref. Use this for PNA, whose API is keyed by those refs.
    """
    raw_layers = extract_layers_from_boxed(boxed_circuit)
    return _build(
        backend_info, raw_layers, boxed_circuit.num_qubits, source,
        fallback_1q_error, fallback_2q_error, idle_qubit_rate, learner_options,
    )
