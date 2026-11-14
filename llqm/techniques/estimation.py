"""Sampling-based observable estimation shared by the techniques.

Expectation values are estimated from explicit measurement circuits: the
Pauli terms of the observables are grouped into qubit-wise commuting
measurement bases, each basis becomes one measured circuit sampled with an
explicit shot count, and each term is evaluated shot by shot as the parity of
its measured bits. No provider Estimator or precision option is involved, so
``QPUOperation.shots`` keeps its meaning and every measured circuit's shots
are accounted for.

Basis labels and observables share one index space, the "measured qubits":
logical program qubits for most techniques (``qubit_map`` sends logical
qubit i to the physical qubit holding it), or physical qubits when the
observable was laid out on the compiled circuit. Labels follow Qiskit order:
the rightmost character is qubit 0. Clbit i of the measurement register reads
measured qubit i, so count keys use the same order as the labels.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import sqrt
from typing import Any

import numpy as np

__all__ = [
    "MeasurementPlan", "PreparedCircuits", "Estimate", "measurement_plan", "measure_in_basis",
    "prepare_measured_circuits", "estimate", "derive_seed", "split_shots", "final_layout",
]


def derive_seed(seed: int | None, *keys: int) -> int | None:
    """Return a reproducible 32-bit seed for one task, or None when unseeded."""
    if seed is None:
        return None
    return int(np.random.SeedSequence(seed, spawn_key=tuple(keys)).generate_state(1)[0])


def split_shots(total: int, parts: int) -> list[int]:
    """Split ``total`` shots into ``parts`` nearly equal positive counts summing to it."""
    if parts < 1 or total < parts:
        raise ValueError(f"cannot split {total} shots into {parts} positive parts")
    base, extra = divmod(total, parts)
    return [base + (1 if i < extra else 0) for i in range(parts)]


def final_layout(circuit: Any, num_qubits: int) -> list[int]:
    """Return the physical qubit holding each logical qubit at the end of ``circuit``."""
    if circuit.layout is None:
        return list(range(num_qubits))
    return list(circuit.layout.final_index_layout())[:num_qubits]


def _codes(paulis: Any) -> np.ndarray:
    """Per-qubit codes (0=I, 1=Z, 2=X, 3=Y) for a PauliList, one row per Pauli."""
    return 2 * paulis.x.astype(np.int8) + paulis.z.astype(np.int8)


_CHARS = "IZXY"


@dataclass(frozen=True, slots=True)
class MeasurementPlan:
    """Bases to measure and the term-to-basis assignment for a set of observables.

    ``bases`` are labels over ``num_qubits`` measured qubits; ``I`` marks a
    qubit no assigned term acts on, which is still read out in Z. Each term
    of each observable is assigned to one covering basis (``assignment``,
    ``-1`` for identity terms, which need no measurement). Terms no basis
    covers are recorded as uncovered and excluded from the estimate.
    """

    num_qubits: int
    bases: tuple[str, ...]
    assignment: tuple[tuple[int, ...], ...]
    uncovered_one_norm: tuple[float, ...]
    one_norm: tuple[float, ...]

    @property
    def num_bases(self) -> int:
        """Return the number of measured circuits per prepared circuit."""
        return len(self.bases)

    def describe(self) -> dict[str, Any]:
        """Return a JSON description for provenance."""
        return {"num_qubits": self.num_qubits, "bases": list(self.bases),
                "one_norm": list(self.one_norm), "uncovered_one_norm": list(self.uncovered_one_norm)}


def _assign(codes: np.ndarray, coeffs: np.ndarray, bases: np.ndarray, load: np.ndarray) -> list[int]:
    """Assign each term to the covering basis carrying the least 1-norm so far.

    Terms are placed in descending coefficient magnitude, which keeps one
    basis from absorbing every term it happens to cover.
    """
    assignment = [-2] * len(codes)
    for term in np.argsort(-np.abs(coeffs), kind="stable"):
        row = codes[term]
        if not row.any():
            assignment[term] = -1
            continue
        covers = np.all((row == 0) | (row == bases), axis=1)
        candidates = np.flatnonzero(covers)
        if candidates.size:
            chosen = int(candidates[np.argmin(load[candidates])])
            assignment[term] = chosen
            load[chosen] += abs(coeffs[term])
    return assignment


def measurement_plan(observables: Sequence[Any], *, bases: Sequence[str] = ()) -> MeasurementPlan:
    """Group the terms of ``observables`` into qubit-wise commuting bases.

    Without explicit ``bases``, one basis is formed per qubit-wise commuting
    group of all non-identity terms. Explicit bases (for example, a
    measurement plan fixed before an observable is known) are used as given,
    and terms they do not cover are reported as uncovered.
    """
    from qiskit.quantum_info import PauliList

    if not observables:
        raise ValueError("measurement_plan needs at least one observable")
    num_qubits = observables[0].num_qubits
    if any(op.num_qubits != num_qubits for op in observables):
        raise ValueError("observables must act on the same number of qubits")
    if bases:
        labels = list(dict.fromkeys(bases))
        if any(len(label) != num_qubits or set(label) - set(_CHARS) for label in labels):
            raise ValueError(f"bases must be {num_qubits}-character labels over I, X, Y, Z")
    else:
        paulis = [p for op in observables for p in op.paulis if p.x.any() or p.z.any()]
        labels = []
        if paulis:
            unique = PauliList(paulis).unique()
            for group in unique.group_qubit_wise_commuting():
                codes = _codes(group).max(axis=0)
                labels.append("".join(_CHARS[c] for c in codes[::-1]))
    basis_codes = np.array([[_CHARS.index(c) for c in label[::-1]] for label in labels],
                           dtype=np.int8).reshape(len(labels), num_qubits)
    load = np.zeros(len(labels))
    assignment, uncovered, norms = [], [], []
    for op in observables:
        coeffs = np.asarray(op.coeffs)
        if not np.allclose(coeffs.imag, 0.0):
            raise ValueError("observables must have real coefficients")
        codes = _codes(op.paulis)
        terms = _assign(codes, coeffs.real, basis_codes, load)
        uncovered.append(float(sum(abs(coeffs.real[i]) for i, b in enumerate(terms) if b == -2)))
        norms.append(float(np.abs(coeffs.real).sum()))
        assignment.append(tuple(terms))
    return MeasurementPlan(num_qubits, tuple(labels), tuple(assignment), tuple(uncovered), tuple(norms))


def measure_in_basis(circuit: Any, basis: str, qubit_map: Sequence[int], *, target: Any = None,
                     register: str = "meas") -> Any:
    """Return a copy of ``circuit`` rotated into ``basis`` and measured.

    Measured qubit i is read from physical qubit ``qubit_map[i]`` into clbit
    i of a new register. X is measured after H and Y after Sdg and H. With a
    ``target``, the added rotations are translated to its native gates
    without changing qubit positions.
    """
    from qiskit import ClassicalRegister

    if len(basis) != len(qubit_map):
        raise ValueError("basis and qubit_map must have the same length")
    measured = circuit.copy()
    creg = ClassicalRegister(len(qubit_map), register)
    measured.add_register(creg)
    measured.barrier()
    for i, char in enumerate(reversed(basis)):
        if char == "X":
            measured.h(qubit_map[i])
        elif char == "Y":
            measured.sdg(qubit_map[i])
            measured.h(qubit_map[i])
    measured.measure(list(qubit_map), creg)
    if target is not None:
        from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.passes import BasisTranslator

        layout = measured.layout
        measured = PassManager([BasisTranslator(SessionEquivalenceLibrary, target_basis=None,
                                                target=target)]).run(measured)
        measured._layout = layout
    return measured


@dataclass(frozen=True, slots=True, eq=False)
class PreparedCircuits:
    """Compiled circuits ready for sampling, indexed ``[randomization][basis]``.

    ``compiled`` is the compiled circuit before twirling and measurement;
    ``layout`` maps each logical qubit to its final physical qubit.
    ``description`` is JSON provenance (twirling, layout, gate counts).
    """

    compiled: Any
    circuits: tuple[tuple[Any, ...], ...]
    layout: tuple[int, ...]
    plan: MeasurementPlan
    description: dict[str, Any] = field(default_factory=dict)


def prepare_measured_circuits(program: Any, plan: MeasurementPlan, *, parameters: Mapping[str, Any],
                              target: Any, optimization_level: int, seed_transpiler: int | None,
                              initial_layout: Sequence[int] | None = None, physical: bool = False,
                              twirling: Mapping[str, Any] | None = None,
                              compiled: Any = None) -> dict[str, Any]:
    """Compile ``program`` and build one measured circuit per (randomization, basis).

    ``physical=True`` means the plan's qubits are physical qubits of the
    compiled circuit rather than logical program qubits. ``twirling``
    (``num_twirls``, ``strategy``, ``seed``) draws Pauli-twirled
    randomizations of the compiled circuit. A ``compiled`` circuit skips
    compilation. Return ``{"prepared": PreparedCircuits}``; the program is
    not modified.
    """
    from qiskit import transpile

    from llqm.techniques.twirling import twirl

    if compiled is None:
        circuit = program.copy()
        if circuit.parameters:
            circuit = circuit.assign_parameters({p: parameters[p.name] for p in circuit.parameters})
        compiled = circuit if target is None else transpile(
            circuit, target=target, optimization_level=optimization_level,
            seed_transpiler=seed_transpiler, initial_layout=None if initial_layout is None else list(initial_layout))
    layout = final_layout(compiled, program.num_qubits)
    qubit_map = list(range(plan.num_qubits)) if physical else layout
    randomizations, twirl_description = [compiled], {"enabled": False}
    if twirling:
        randomizations, twirl_description = twirl(compiled, **twirling)
    circuits = tuple(tuple(measure_in_basis(c, basis, qubit_map, target=target) for basis in plan.bases)
                     for c in randomizations)
    initial = (list(range(program.num_qubits)) if compiled.layout is None
               else list(compiled.layout.initial_index_layout())[:program.num_qubits])
    description = {"initial_layout": initial, "final_layout": layout, "measured_qubits": list(qubit_map),
                   "twirling": twirl_description,
                   "num_randomizations": len(randomizations), "num_bases": plan.num_bases,
                   "compiled_ops": {k: int(v) for k, v in compiled.count_ops().items()},
                   "compiled_depth": compiled.depth()}
    return {"prepared": PreparedCircuits(compiled, circuits, tuple(layout), plan, description)}


@dataclass(frozen=True, slots=True)
class Estimate:
    """Estimated expectation values with standard errors and evidence.

    ``std_errors`` are shot-noise standard errors of the estimates.
    ``shots`` is the total of the counts used. ``uncovered_one_norm`` is the
    1-norm of terms that could not be estimated (dropped, so a bias bound).
    """

    values: tuple[float, ...]
    std_errors: tuple[float, ...]
    shots: int
    uncovered_one_norm: tuple[float, ...]

    def describe(self) -> dict[str, Any]:
        """Return a JSON description."""
        return {"values": list(self.values), "std_errors": list(self.std_errors), "shots": self.shots,
                "uncovered_one_norm": list(self.uncovered_one_norm)}


def _basis_values(counts: Mapping[str, int], codes: np.ndarray, coeffs: np.ndarray) -> tuple[float, float, int]:
    """Return (mean, variance of the mean, shots) of a sum of terms over one basis's counts."""
    keys = list(counts)
    weights = np.array([counts[k] for k in keys], dtype=float)
    shots = int(weights.sum())
    if shots == 0:
        raise ValueError("a measured basis has no shots")
    bits = np.array([[int(ch) for ch in reversed(k)] for k in keys], dtype=np.int64)
    support = (codes != 0).astype(np.int64)
    if bits.shape[1] < support.shape[1]:
        raise ValueError("count keys are shorter than the measured qubits")
    parity = (bits[:, :support.shape[1]] @ support.T) & 1
    values = (1 - 2 * parity) @ coeffs
    mean = float(weights @ values / shots)
    if shots < 2:
        return mean, 0.0, shots
    variance = float(weights @ (values - mean) ** 2 / (shots - 1))
    return mean, variance / shots, shots


def estimate(observables: Sequence[Any], plan: MeasurementPlan,
             counts: Sequence[Sequence[Mapping[str, int]]]) -> Estimate:
    """Estimate ``observables`` from counts indexed ``[randomization][basis]``.

    Bases are independent circuits, so their variances add; randomizations
    each estimate the same value and are averaged.
    """
    if not counts or any(len(row) != plan.num_bases for row in counts):
        raise ValueError(f"counts must hold {plan.num_bases} bases per randomization")
    values, errors, total_shots = [], [], 0
    for index, op in enumerate(observables):
        codes = _codes(op.paulis)
        coeffs = np.asarray(op.coeffs).real
        assignment = np.array(plan.assignment[index])
        identity = float(coeffs[assignment == -1].sum())
        means, variance = [], 0.0
        for row in counts:
            total = identity
            for basis in range(plan.num_bases):
                terms = np.flatnonzero(assignment == basis)
                if terms.size == 0:
                    continue
                mean, var, _ = _basis_values(row[basis], codes[terms], coeffs[terms])
                total += mean
                variance += var
            means.append(total)
        values.append(float(np.mean(means)))
        errors.append(sqrt(variance) / len(counts))
    total_shots = sum(sum(c.values()) for row in counts for c in row)
    return Estimate(tuple(values), tuple(errors), int(total_shots), plan.uncovered_one_norm)
