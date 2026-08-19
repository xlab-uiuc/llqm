"""
Calibration-driven qubit selection.

Picks a *connected* patch of physical qubits from a device and scores it with
the device's own calibration data, so the same circuit can be run deliberately
on the best-calibrated qubits and on the worst-calibrated ones. That turns "is
our qubit mapping the reason so few SQD samples survive postselection?" into a
measurement rather than a theory: if survival barely moves between the two ends
of the device's error distribution, the mapping is not what is killing it.

The score is an expected-success-probability proxy for the *patch*, not for a
particular circuit: readout and single-qubit error on every chosen qubit, plus
the two-qubit error on a spanning tree of the patch (the cheapest set of
couplings that keeps it connected, which is the least entangling structure any
routing of a connected circuit can get away with). It is deliberately
circuit-independent -- the same patch is used for every instance of a given
width, so patches are comparable across problems.

Everything is read through the IBM QPU information API
(``backend.target[op][qargs].error``), the same source
:func:`qem_profiler.utils.helpers.compute_layout_error_metrics` uses to score a
layout after the fact.
"""

from __future__ import annotations

import heapq
import logging
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Instructions that say nothing about how noisy a qubit is.
_IGNORED_OPS = frozenset({"barrier", "delay", "reset", "id", "rz", "snapshot"})

# Clamp errors away from exactly 1.0 so log1p(-e) stays finite.
_MAX_ERROR = 1.0 - 1e-12


def _neg_log_success(error: float) -> float:
    """``-log(1 - error)``: additive cost whose sum exponentiates back to ESP."""
    return -math.log1p(-min(max(error, 0.0), _MAX_ERROR))


@dataclass
class DeviceErrors:
    """Per-qubit and per-coupling error rates read from a backend's target.

    Attributes:
        num_qubits: Width of the device.
        readout: Measurement error per physical qubit.
        single_qubit: Worst calibrated single-qubit gate error per physical
            qubit. The *worst* rather than the mean, because a mean over the
            target's 1q entries is diluted by virtual gates (``rz``) that carry
            no error at all and so would flatten the differences between qubits.
        two_qubit: Two-qubit gate error keyed by the sorted qubit pair. When a
            coupling supports several 2q gates the cheapest is kept.
        imputed_qubits: Qubits whose readout or 1q error was missing from the
            target and was filled with the device median. Present so a caller
            can tell a genuinely quiet qubit from an uncalibrated one.
        source: Name of the backend the data came from.
    """

    num_qubits: int
    readout: dict[int, float]
    single_qubit: dict[int, float]
    two_qubit: dict[tuple[int, int], float]
    imputed_qubits: tuple[int, ...] = ()
    source: str | None = None
    adjacency: dict[int, set[int]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        adjacency: dict[int, set[int]] = defaultdict(set)
        for a, b in self.two_qubit:
            adjacency[a].add(b)
            adjacency[b].add(a)
        self.adjacency = dict(adjacency)

    def edge_error(self, a: int, b: int) -> float | None:
        """Two-qubit error on the coupling ``(a, b)``, or None if not coupled."""
        return self.two_qubit.get((min(a, b), max(a, b)))

    def qubit_cost(self, qubit: int) -> float:
        """Readout + single-qubit contribution to the layout cost."""
        return (
            _neg_log_success(self.readout[qubit])
            + _neg_log_success(self.single_qubit[qubit])
        )

    def drop_couplings_above(self, max_error: float) -> "DeviceErrors":
        """Copy with the couplings worse than ``max_error`` removed.

        A device usually carries a handful of couplings whose calibrated 2q
        error is near 1.0 - not "bad qubits" but broken ones, which no mapper
        would ever choose. Left in, they dominate the *worst* patch and turn the
        comparison into "good qubits versus a dead gate". Dropping them keeps
        the worst arm to hardware a reasonable mapping could plausibly land on.
        """
        kept = {
            pair: error for pair, error in self.two_qubit.items()
            if error <= max_error
        }
        dropped = len(self.two_qubit) - len(kept)
        if dropped:
            logger.warning(
                "Excluded %d coupling(s) with 2q error above %.3g from qubit selection.",
                dropped, max_error,
            )
        return DeviceErrors(
            num_qubits=self.num_qubits,
            readout=dict(self.readout),
            single_qubit=dict(self.single_qubit),
            two_qubit=kept,
            imputed_qubits=self.imputed_qubits,
            source=self.source,
        )

    def edge_cost(self, a: int, b: int) -> float:
        """Two-qubit contribution to the layout cost for one coupling."""
        error = self.edge_error(a, b)
        if error is None:
            return math.inf
        return _neg_log_success(error)


def _resolve_target(backend_or_target: Any) -> Any:
    """Accept either a BackendV2 (with a ``.target``) or a Target directly."""
    target = getattr(backend_or_target, "target", None)
    return backend_or_target if target is None else target


def extract_device_errors(backend_or_target: Any) -> DeviceErrors:
    """Read readout, 1q and 2q error rates out of a backend's calibration data.

    Args:
        backend_or_target: A ``BackendV2`` (its ``.target`` is used) or a
            ``Target``. Note that an ``AerSimulator`` built from a noise model
            carries no calibration data of its own -- pass the *source* device
            the noise model was cloned from.

    Raises:
        ValueError: if the target holds no error rates at all, which means no
            informed qubit choice can be made on this backend.
    """
    target = _resolve_target(backend_or_target)

    readout: dict[int, float] = {}
    single_qubit: dict[int, float] = {}
    two_qubit: dict[tuple[int, int], float] = {}

    for name in getattr(target, "operation_names", []):
        if name in _IGNORED_OPS:
            continue
        try:
            props_by_qargs = target[name]
        except (KeyError, TypeError):
            continue
        if not hasattr(props_by_qargs, "items"):
            continue

        for qargs, props in props_by_qargs.items():
            if not qargs:
                continue
            error = getattr(props, "error", None)
            if error is None or not math.isfinite(float(error)):
                continue
            error = min(max(float(error), 0.0), _MAX_ERROR)

            if name == "measure" and len(qargs) == 1:
                readout[qargs[0]] = max(readout.get(qargs[0], 0.0), error)
            elif len(qargs) == 1:
                # Worst 1q gate on the qubit; see DeviceErrors.single_qubit.
                single_qubit[qargs[0]] = max(single_qubit.get(qargs[0], 0.0), error)
            elif len(qargs) == 2:
                key = (min(qargs), max(qargs))
                two_qubit[key] = min(two_qubit.get(key, math.inf), error)

    if not readout and not two_qubit:
        raise ValueError(
            f"No calibration errors found on {getattr(backend_or_target, 'name', backend_or_target)!r}; "
            "qubit selection needs a backend with a calibrated target."
        )

    num_qubits = int(getattr(target, "num_qubits", 0) or 0)
    if not num_qubits:
        num_qubits = 1 + max(
            [q for q in readout] + [q for q in single_qubit]
            + [q for pair in two_qubit for q in pair]
        )

    # Fill gaps with the device median rather than dropping the qubit: a qubit
    # missing one entry is usually still usable, and imputing keeps the patch
    # search from silently fragmenting the coupling graph. Which qubits were
    # patched is recorded so the caller can see it.
    imputed: set[int] = set()
    ro_median = statistics.median(readout.values()) if readout else 0.0
    sq_median = statistics.median(single_qubit.values()) if single_qubit else 0.0
    for qubit in range(num_qubits):
        if qubit not in readout:
            readout[qubit] = ro_median
            imputed.add(qubit)
        if qubit not in single_qubit:
            single_qubit[qubit] = sq_median
            imputed.add(qubit)

    if imputed:
        logger.info(
            "Imputed calibration data for %d qubit(s) with median device error.",
            len(imputed),
        )

    return DeviceErrors(
        num_qubits=num_qubits,
        readout=readout,
        single_qubit=single_qubit,
        two_qubit=two_qubit,
        imputed_qubits=tuple(sorted(imputed)),
        source=getattr(backend_or_target, "name", None),
    )


@dataclass
class QubitLayout:
    """A chosen patch of physical qubits and how error-prone it is.

    ``qubits`` is in circuit-qubit order: index *i* is the physical qubit that
    logical qubit *i* is pinned to, i.e. exactly the ``initial_layout`` a preset
    pass manager takes. The order walks the patch's spanning tree, so logical
    neighbours land on physical neighbours wherever the patch allows it and the
    router has less to undo.
    """

    strategy: str
    qubits: list[int]
    score: float
    expected_success_probability: float
    readout_errors: list[float]
    single_qubit_errors: list[float]
    two_qubit_errors: list[float]
    edges: list[tuple[int, int]]
    two_qubit_weight: float = 1.0
    imputed_qubits: tuple[int, ...] = ()

    @property
    def mean_readout_error(self) -> float:
        return statistics.fmean(self.readout_errors) if self.readout_errors else 0.0

    @property
    def max_readout_error(self) -> float:
        return max(self.readout_errors, default=0.0)

    @property
    def mean_single_qubit_error(self) -> float:
        return (
            statistics.fmean(self.single_qubit_errors)
            if self.single_qubit_errors else 0.0
        )

    @property
    def mean_two_qubit_error(self) -> float:
        return (
            statistics.fmean(self.two_qubit_errors)
            if self.two_qubit_errors else 0.0
        )

    @property
    def max_two_qubit_error(self) -> float:
        return max(self.two_qubit_errors, default=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "qubits": list(self.qubits),
            "score": self.score,
            "expected_success_probability": self.expected_success_probability,
            "mean_readout_error": self.mean_readout_error,
            "max_readout_error": self.max_readout_error,
            "mean_single_qubit_error": self.mean_single_qubit_error,
            "mean_two_qubit_error": self.mean_two_qubit_error,
            "max_two_qubit_error": self.max_two_qubit_error,
            "readout_errors": list(self.readout_errors),
            "single_qubit_errors": list(self.single_qubit_errors),
            "two_qubit_errors": list(self.two_qubit_errors),
            "spanning_edges": [list(e) for e in self.edges],
            "two_qubit_weight": self.two_qubit_weight,
            "imputed_qubits": list(self.imputed_qubits),
        }


def _spanning_tree(
    errors: DeviceErrors, qubits: Sequence[int]
) -> list[tuple[int, int]]:
    """Minimum spanning tree of the patch, weighted by two-qubit error.

    The cheapest way to keep the patch connected, and therefore a lower bound on
    what any routing of a connected circuit has to pay in two-qubit error.
    Returns fewer than ``len(qubits) - 1`` edges only if the patch is
    disconnected, which the search never produces but a caller-supplied patch
    can be.
    """
    remaining = set(qubits)
    if not remaining:
        return []

    start = next(iter(remaining))
    visited = {start}
    remaining.discard(start)
    heap: list[tuple[float, int, int]] = [
        (errors.edge_cost(start, n), start, n)
        for n in errors.adjacency.get(start, ()) if n in remaining
    ]
    heapq.heapify(heap)

    tree: list[tuple[int, int]] = []
    while heap and remaining:
        cost, a, b = heapq.heappop(heap)
        if b in visited or not math.isfinite(cost):
            continue
        visited.add(b)
        remaining.discard(b)
        tree.append((a, b))
        for n in errors.adjacency.get(b, ()):
            if n in remaining:
                heapq.heappush(heap, (errors.edge_cost(b, n), b, n))

    return tree


def _order_along_tree(
    errors: DeviceErrors, qubits: Sequence[int], tree: Sequence[tuple[int, int]]
) -> list[int]:
    """Depth-first walk of the spanning tree, starting from a leaf.

    Circuit qubits are handed to the layout in this order, so adjacent logical
    qubits sit on adjacent physical ones as far as the patch's shape allows.
    Starting from a leaf keeps the walk from beginning in the middle of a chain
    and splitting the circuit across two branches.
    """
    if not tree:
        return list(qubits)

    adjacency: dict[int, list[int]] = defaultdict(list)
    for a, b in tree:
        adjacency[a].append(b)
        adjacency[b].append(a)

    leaves = [q for q in qubits if len(adjacency[q]) <= 1]
    start = leaves[0] if leaves else qubits[0]

    order: list[int] = []
    stack = [start]
    seen = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        order.append(node)
        # Cheapest coupling explored first, so the walk follows the good edges.
        neighbours = sorted(
            (n for n in adjacency[node] if n not in seen),
            key=lambda n: errors.edge_cost(node, n),
            reverse=True,   # reversed: the stack pops the cheapest last-in
        )
        stack.extend(neighbours)

    # Any qubit the tree did not reach (disconnected patch) is appended as-is.
    order.extend(q for q in qubits if q not in seen)
    return order


def score_layout(
    errors: DeviceErrors,
    qubits: Sequence[int],
    strategy: str = "custom",
    two_qubit_weight: float = 1.0,
    reorder: bool = True,
) -> QubitLayout:
    """Score an arbitrary patch of physical qubits.

    The score is ``-log`` of an expected-success-probability proxy: readout and
    single-qubit error on every qubit in the patch, plus ``two_qubit_weight``
    times the two-qubit error on a spanning tree of it. Lower is better, and
    ``expected_success_probability`` is the same number as ``exp(-score)`` -
    one quantity in two readable forms, not two independent metrics.

    ``reorder`` walks the spanning tree to put logical neighbours on physical
    neighbours, which is what a patch being *proposed* as an initial layout
    wants. Pass False to score a patch that has already run: the qubit order is
    then a fact about the executed circuit and must be reported as it was.
    """
    qubits = list(qubits)
    tree = _spanning_tree(errors, qubits)

    readout_errors = [errors.readout[q] for q in qubits]
    single_qubit_errors = [errors.single_qubit[q] for q in qubits]
    two_qubit_errors = [
        e for e in (errors.edge_error(a, b) for a, b in tree) if e is not None
    ]

    score = sum(errors.qubit_cost(q) for q in qubits)
    score += two_qubit_weight * sum(_neg_log_success(e) for e in two_qubit_errors)

    ordered = _order_along_tree(errors, qubits, tree) if reorder else qubits

    return QubitLayout(
        strategy=strategy,
        qubits=ordered,
        score=score,
        expected_success_probability=math.exp(-score),
        readout_errors=readout_errors,
        single_qubit_errors=single_qubit_errors,
        two_qubit_errors=two_qubit_errors,
        edges=list(tree),
        two_qubit_weight=two_qubit_weight,
        imputed_qubits=tuple(
            q for q in qubits if q in set(errors.imputed_qubits)
        ),
    )


def _grow_patch(
    errors: DeviceErrors, seed: int, size: int, sign: float, two_qubit_weight: float
) -> list[int] | None:
    """Greedily grow a connected patch of ``size`` qubits from ``seed``.

    ``sign`` is +1 to prefer cheap additions (the best patch) and -1 to prefer
    expensive ones (the worst). Growth is restricted to neighbours of the
    current patch, so the result is connected by construction. Returns None if
    the seed's connected component is smaller than ``size``.
    """
    patch = {seed}
    while len(patch) < size:
        best_candidate = None
        best_cost = math.inf

        for member in patch:
            for neighbour in errors.adjacency.get(member, ()):
                if neighbour in patch:
                    continue
                # Cost of attaching this qubit: its own error plus the cheapest
                # coupling that ties it to what we already hold.
                attach = min(
                    errors.edge_cost(neighbour, m)
                    for m in patch if errors.edge_error(neighbour, m) is not None
                )
                cost = sign * (
                    errors.qubit_cost(neighbour) + two_qubit_weight * attach
                )
                if cost < best_cost:
                    best_cost = cost
                    best_candidate = neighbour

        if best_candidate is None:
            return None    # component exhausted before reaching `size`
        patch.add(best_candidate)

    return sorted(patch)


def select_qubits(
    errors: DeviceErrors,
    num_qubits: int,
    strategy: str = "best",
    two_qubit_weight: float = 1.0,
) -> QubitLayout:
    """Choose the best- or worst-calibrated connected patch of ``num_qubits``.

    Every qubit is used as a seed for a greedy connected growth (cheapest
    neighbour first for ``"best"``, most expensive for ``"worst"``), and each
    resulting patch is scored in full by :func:`score_layout`. Greedy growth
    alone is not a global optimum, but seeding from every qubit and rescoring
    the completed patches makes it a good deal stronger than a single pass, and
    the whole search is O(device size) evaluations -- milliseconds on a
    156-qubit device.

    Args:
        errors: Calibration data from :func:`extract_device_errors`.
        num_qubits: Width of the circuit to be laid out.
        strategy: ``"best"`` (lowest score) or ``"worst"`` (highest).
        two_qubit_weight: Weight on the spanning-tree two-qubit term relative
            to the per-qubit readout/1q terms.

    Raises:
        ValueError: on an unknown strategy, or if the device has no connected
            component wide enough for the circuit.
    """
    if strategy not in ("best", "worst"):
        raise ValueError(
            f"Unknown qubit selection strategy {strategy!r}; expected 'best' or 'worst'."
        )
    if num_qubits > errors.num_qubits:
        raise ValueError(
            f"Circuit needs {num_qubits} qubits but the device has {errors.num_qubits}."
        )

    sign = 1.0 if strategy == "best" else -1.0

    candidates: dict[frozenset[int], list[int]] = {}
    for seed in range(errors.num_qubits):
        patch = _grow_patch(errors, seed, num_qubits, sign, two_qubit_weight)
        if patch is not None:
            candidates.setdefault(frozenset(patch), patch)

    if not candidates:
        raise ValueError(
            f"No connected patch of {num_qubits} qubits exists on "
            f"{errors.source or 'this device'}."
        )

    scored = [
        score_layout(errors, patch, strategy=strategy,
                     two_qubit_weight=two_qubit_weight)
        for patch in candidates.values()
    ]
    chosen = min(scored, key=lambda layout: sign * layout.score)

    logger.info(
        "Selected %s %d-qubit patch on %s: qubits=%s, ESP=%.4g, "
        "mean readout=%.4g, mean 2q=%.4g (%d candidate patches)",
        strategy, num_qubits, errors.source or "device", chosen.qubits,
        chosen.expected_success_probability, chosen.mean_readout_error,
        chosen.mean_two_qubit_error, len(scored),
    )

    return chosen


def select_layouts(
    errors: DeviceErrors,
    num_qubits: int,
    strategies: Iterable[str],
    two_qubit_weight: float = 1.0,
) -> dict[str, QubitLayout | None]:
    """Run :func:`select_qubits` for several strategies at once.

    ``"default"`` maps to None, meaning "let the transpiler choose" -- the
    control arm of the experiment.
    """
    layouts: dict[str, QubitLayout | None] = {}
    for strategy in strategies:
        if strategy == "default":
            layouts[strategy] = None
        else:
            layouts[strategy] = select_qubits(
                errors, num_qubits, strategy=strategy,
                two_qubit_weight=two_qubit_weight,
            )
    return layouts
