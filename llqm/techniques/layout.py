"""Calibration-aware layout scoring and candidate generation.

Ported from the legacy ``compute_layout_error_metrics`` and
``scripts/qubit_selection.py``:

- ``layout_error_metrics`` scores a compiled circuit on a calibrated target:
  CWA, the mean calibrated error over its gate and measurement operations,
  and ESP, the product of their success probabilities (kept as a finite
  log). Operations without calibration are counted as skipped, not as
  error-free.
- ``device_errors`` extracts per-qubit readout and worst single-qubit gate
  errors and the best two-qubit error per coupling; missing qubit values are
  imputed with the device median and listed.
- ``candidate_patches`` grows connected qubit patches greedily from every
  seed qubit (``best`` attaches the cheapest neighbour, ``worst`` the most
  expensive), scoring a patch by ``-ln(1 - e)`` summed over its qubits'
  readout and gate errors and its spanning tree's couplings.
- ``rank_placements`` compiles the circuit onto each patch (spanning-tree
  and sorted qubit orders) and ranks the placements by routed log ESP.

These are cheap filters, not fidelity predictions; selection records every
candidate and its scores.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import heapq
import math
from statistics import median
from typing import Any

__all__ = ["layout_error_metrics", "DeviceErrors", "device_errors", "candidate_patches", "rank_placements",
           "select_layout"]

_NON_PHYSICAL = frozenset({"barrier", "delay", "snapshot", "id"})
_SINGLE_EXCLUDED = frozenset({"barrier", "delay", "reset", "id", "rz", "snapshot", "measure"})


def layout_error_metrics(target: Any, circuit: Any) -> dict[str, Any]:
    """Return CWA, ESP, log ESP, and operation counts of a compiled circuit on ``target``."""
    total, log_success, used, skipped = 0.0, 0.0, 0, 0
    for inst in circuit.data:
        name = inst.operation.name
        if name in _NON_PHYSICAL:
            skipped += 1
            continue
        qargs = tuple(circuit.find_bit(q).index for q in inst.qubits)
        props = None
        if name in target.operation_names:
            props = (target[name] or {}).get(qargs)
        if props is None or props.error is None:
            skipped += 1
            continue
        error = min(max(float(props.error), 0.0), 1.0 - 1e-12)
        total += error
        log_success += math.log1p(-error)
        used += 1
    if used == 0:
        return {"cwa": None, "esp": None, "log_esp": None, "num_operations": 0, "num_skipped": skipped}
    return {"cwa": total / used, "esp": math.exp(log_success), "log_esp": log_success,
            "num_operations": used, "num_skipped": skipped}


@dataclass(frozen=True, slots=True)
class DeviceErrors:
    """Per-qubit and per-coupling calibrated errors of a device."""

    readout: dict[int, float]
    single_qubit: dict[int, float]
    couplings: dict[tuple[int, int], float]
    imputed_qubits: tuple[int, ...]

    def drop_couplings_above(self, limit: float) -> "DeviceErrors":
        """Return a copy without couplings whose error exceeds ``limit``."""
        return DeviceErrors(self.readout, self.single_qubit, {e: v for e, v in self.couplings.items() if v <= limit},
                            self.imputed_qubits)

    def qubit_cost(self, qubit: int) -> float:
        return -math.log1p(-self.readout[qubit]) - math.log1p(-self.single_qubit[qubit])

    @staticmethod
    def edge_cost(error: float) -> float:
        return -math.log1p(-error)


def device_errors(target: Any) -> DeviceErrors:
    """Extract calibrated errors from ``target`` (readout, worst 1q gate, best 2q gate per coupling)."""
    clamp = lambda e: min(max(float(e), 0.0), 1.0 - 1e-12)  # noqa: E731
    readout, single, couplings = {}, {}, {}
    for name in target.operation_names:
        for qargs, props in (target[name] or {}).items():
            if qargs is None or props is None or props.error is None:
                continue
            if name == "measure" and len(qargs) == 1:
                readout[qargs[0]] = clamp(props.error)
            elif len(qargs) == 1 and name not in _SINGLE_EXCLUDED:
                single[qargs[0]] = max(single.get(qargs[0], 0.0), clamp(props.error))
            elif len(qargs) == 2:
                edge = tuple(sorted(qargs))
                couplings[edge] = min(couplings.get(edge, 1.0), clamp(props.error))
    qubits = range(target.num_qubits)
    imputed = tuple(q for q in qubits if q not in readout or q not in single)
    ro_median = median(readout.values()) if readout else 0.0
    sq_median = median(single.values()) if single else 0.0
    return DeviceErrors({q: readout.get(q, ro_median) for q in qubits}, {q: single.get(q, sq_median) for q in qubits},
                        couplings, imputed)


def _neighbours(errors: DeviceErrors) -> dict[int, dict[int, float]]:
    graph: dict[int, dict[int, float]] = {}
    for (a, b), error in errors.couplings.items():
        graph.setdefault(a, {})[b] = error
        graph.setdefault(b, {})[a] = error
    return graph


def _grow(errors: DeviceErrors, graph, seed: int, size: int, worst: bool) -> tuple[list[int], list[tuple[int, int]]]:
    """Grow a connected patch from ``seed``; return its qubits in attach order and tree edges."""
    patch, edges = [seed], []
    sign = -1 if worst else 1
    frontier = [(sign * (errors.qubit_cost(n) + errors.edge_cost(e)), n, seed) for n, e in graph.get(seed, {}).items()]
    heapq.heapify(frontier)
    while frontier and len(patch) < size:
        _, node, parent = heapq.heappop(frontier)
        if node in patch:
            continue
        patch.append(node)
        edges.append((parent, node))
        for n, e in graph.get(node, {}).items():
            if n not in patch:
                heapq.heappush(frontier, (sign * (errors.qubit_cost(n) + errors.edge_cost(e)), n, node))
    return patch, edges


def candidate_patches(errors: DeviceErrors, size: int, *, strategy: str = "best") -> list[dict[str, Any]]:
    """Return distinct connected patches of ``size`` qubits ranked by proxy score (lower is better for ``best``)."""
    graph = _neighbours(errors)
    seen, patches = set(), []
    for seed in sorted(graph):
        order, edges = _grow(errors, graph, seed, size, strategy == "worst")
        if len(order) < size or frozenset(order) in seen:
            continue
        seen.add(frozenset(order))
        score = sum(errors.qubit_cost(q) for q in order) + sum(errors.edge_cost(errors.couplings[tuple(sorted(e))])
                                                              for e in edges)
        patches.append({"tree_order": order, "sorted_order": sorted(order), "proxy_score": score,
                        "proxy_esp": math.exp(-score)})
    patches.sort(key=lambda p: p["proxy_score"], reverse=strategy == "worst")
    return patches


def rank_placements(circuit: Any, target: Any, patches: Sequence[dict[str, Any]], *, optimization_level: int,
                    seed_transpiler: int | None, accept: Callable[[Any], dict[str, Any] | None] | None = None,
                    worst: bool = False) -> list[dict[str, Any]]:
    """Compile ``circuit`` onto each patch (two qubit orders) and rank by routed log ESP.

    ``accept`` may return a dict of extra evidence plus ``"accepted"``; a
    placement it rejects stays in the ranking, marked unaccepted.
    """
    from qiskit import transpile

    placements = []
    for patch in patches:
        for order_name in ("tree_order", "sorted_order"):
            layout = patch[order_name][:circuit.num_qubits]
            compiled = transpile(circuit, target=target, optimization_level=optimization_level,
                                 seed_transpiler=seed_transpiler, initial_layout=layout)
            metrics = layout_error_metrics(target, compiled)
            entry = {"layout": layout, "order": order_name, "proxy_score": patch["proxy_score"], **metrics,
                     "compiled_size": compiled.size(), "accepted": True}
            if accept is not None:
                entry.update(accept(compiled) or {})
            placements.append(entry)
    key = lambda p: (p["log_esp"] if p["log_esp"] is not None else -math.inf)  # noqa: E731
    placements.sort(key=key, reverse=not worst)
    return placements


def select_layout(program: Any, *, target: Any, strategy: str = "esp_best", optimization_level: int = 3,
                  seed_transpiler: int | None = 0, max_coupling_error: float = 0.1, max_candidates: int | None = 8,
                  max_log10_gamma: float | None = None) -> dict[str, Any]:
    """Choose a layout for ``program`` on ``target`` and describe every candidate.

    ``esp_best`` takes the first acceptable placement by routed log ESP and
    compares it with the transpiler's own layout at the same level;
    ``esp_worst`` takes the least favourable acceptable placement (for
    experiments); ``transpiler`` keeps the transpiler's layout.
    ``max_log10_gamma`` accepts only placements whose calibration-derived
    noise model overhead is within it (the legacy PNA cap). Returns
    ``{"decision": {...}}`` with ``selected`` None when nothing is acceptable.
    """
    from qiskit import transpile

    from llqm.techniques.noise import build_pauli_lindblad_model

    def accept(compiled):
        if max_log10_gamma is None:
            return None
        log10_gamma = build_pauli_lindblad_model(target, compiled).summary()["log10_gamma"]
        return {"log10_gamma": log10_gamma, "accepted": log10_gamma <= max_log10_gamma}

    reference = transpile(program, target=target, optimization_level=optimization_level, seed_transpiler=seed_transpiler)
    transpiler_layout = list(reference.layout.initial_index_layout()[:program.num_qubits]) if reference.layout else None
    default = {"layout": transpiler_layout, "order": "transpiler", **layout_error_metrics(target, reference),
               "compiled_size": reference.size(), "accepted": True}
    default.update(accept(reference) or {})
    candidates = []
    if strategy in ("esp_best", "esp_worst"):
        errors = device_errors(target).drop_couplings_above(max_coupling_error)
        patches = candidate_patches(errors, program.num_qubits, strategy="worst" if strategy == "esp_worst" else "best")
        candidates = rank_placements(program, target, patches[:max_candidates], optimization_level=optimization_level,
                                     seed_transpiler=seed_transpiler, accept=accept, worst=strategy == "esp_worst")
    elif strategy != "transpiler":
        raise ValueError(f"unknown layout strategy {strategy!r}")
    acceptable = [c for c in candidates if c["accepted"]]
    if strategy == "transpiler":
        selected = default if default["accepted"] else None
    elif strategy == "esp_best":
        options = acceptable[:1] + ([default] if default["accepted"] else [])
        selected = max(options, key=lambda c: c["log_esp"] if c["log_esp"] is not None else -math.inf, default=None)
    else:
        selected = acceptable[0] if acceptable else None
    return {"decision": {"strategy": strategy, "selected": selected, "transpiler": default, "candidates": candidates,
                         "settings": {"optimization_level": optimization_level, "seed_transpiler": seed_transpiler,
                                      "max_coupling_error": max_coupling_error, "max_candidates": max_candidates,
                                      "max_log10_gamma": max_log10_gamma}}}
