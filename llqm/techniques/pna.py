"""Propagated noise absorption (PNA) with qiskit-addon-pna, expressed as LLQM tasks.

PNA propagates the inverse of a sparse Pauli-Lindblad noise model through
the circuit and absorbs it into the observable; measuring the resulting
noise-mitigating observable on the noisy circuit estimates the noise-free
value. Two variants place the classical propagation differently:

``pre`` (legacy ``PNA_Open`` and ``PNA_OpenOptimized``):

1. A preparation task compiles the program, draws twirled randomizations
   if requested, builds the noise model, checks that the addon's scale
   factor stays representable, and lays the observables out on the
   measured physical qubits.
2. A propagation task builds the mitigating observable, truncates it to
   the ``num_terms_to_measure`` largest terms, splits it into precision
   tiers (``precision_tier_fractions``), and groups each tier into
   measurement bases.
3. A measurement task builds the measured circuits; their QPU tasks (the
   raw observable's bases and every tier's bases, per randomization) fan
   into one estimation.

``post`` (legacy ``PNA_Open_Post``): the preparation task also fixes the
measurement bases from the original observable (plus optional random
bases). The QPU tasks and the propagation task are then independent and
run concurrently; the contraction fans in over both and estimates the
mitigating observable's covered terms from the collected counts. Terms no
measured basis covers are dropped and their 1-norm is reported.

Shots are explicit: ``shots`` is the per-basis count of an untiered pass
(split across randomizations when twirling), and a tier measured at
precision ``eps`` uses ``ceil(1/eps^2)`` shots per basis. The legacy
optimized propagation (several processes, ``batch_size`` above 1) is a
configuration of this technique; batches above 1 change the propagated
observable and are recorded as approximate.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np

from llqm.backends.base import PYTHON_CPU, BackendDescription
from llqm.common.types import JSONObject, JSONValue
from llqm.common.validation import validate_nonnegative_integer, validate_positive_integer
from llqm.core.application import Application
from llqm.core.artifact import Artifact, ArtifactKind
from llqm.core.continuation import ContinuationInputs
from llqm.core.job import JobContext, JobStatus
from llqm.core.task import ResourceRequirements
from llqm.techniques.base import (
    COMMON_OPTIONS,
    ArtifactView,
    Technique,
    TechniqueContext,
    circuit_problems,
    cpu_resources,
    new_id,
    parse_common_options,
)
from llqm.techniques.estimation import (
    MeasurementPlan,
    PreparedCircuits,
    estimate,
    final_layout,
    measure_in_basis,
    measurement_plan,
    split_shots,
)
from llqm.techniques.unmitigated import estimate_artifact_data

__all__ = ["PNA", "PNAProblem", "pna_prepare", "pna_propagate", "pna_measurements", "partition_tiers",
           "compact_observable"]

STAGE_PREPARE = "pna_prepare"
STAGE_PROPAGATE = "pna_propagate"
STAGE_MEASUREMENTS = "pna_measurement_circuits"
STAGE_DISPATCH = "pna_dispatch"
STAGE_MEASURE = "pna_execute"
STAGE_ESTIMATE = "pna_estimate"
OVERHEAD_REASON = "pna noise model overhead is not representable"
_I = "I"


def compact_observable(observable: Any, measured: Sequence[int]) -> tuple[Any, float]:
    """Restrict a full-width observable to ``measured`` qubits; return it and the dropped 1-norm."""
    from qiskit.quantum_info import PauliList, SparsePauliOp

    paulis = observable.paulis
    outside = np.ones(paulis.num_qubits, dtype=bool)
    outside[list(measured)] = False
    reaches = (paulis.x[:, outside] | paulis.z[:, outside]).any(axis=1)
    coeffs = np.asarray(observable.coeffs).real
    keep = ~reaches
    compact = PauliList.from_symplectic(paulis.z[keep][:, list(measured)], paulis.x[keep][:, list(measured)])
    if not keep.any():
        return SparsePauliOp(["I" * len(measured)], [0.0]), float(np.abs(coeffs).sum())
    return SparsePauliOp(compact, coeffs[keep]).simplify(atol=0), float(np.abs(coeffs[reaches]).sum())


@dataclass(frozen=True, slots=True, eq=False)
class PNAProblem:
    """A compiled program, its randomizations, and its observables on the measured qubits."""

    compiled: Any
    randomizations: tuple[Any, ...]
    measured_qubits: tuple[int, ...]
    observables: tuple[Any, ...]
    compact_observables: tuple[Any, ...]
    description: dict[str, Any] = field(default_factory=dict)


def pna_prepare(program: Any, observables: Sequence[Any], *, parameters: Mapping[str, Any], target: Any,
                optimization_level: int, seed_transpiler: int | None, initial_layout: Sequence[int] | None,
                twirling: Mapping[str, Any] | None, measured_qubits: str, fallback_1q_error: float,
                fallback_2q_error: float, post_bases: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compile, twirl, model the noise, and lay out the observables (and, for ``post``, the bases).

    Raise ValueError when the addon's scale factor would overflow float64.
    """
    from qiskit import transpile

    from llqm.techniques.noise import MAX_LOG_FLOAT, build_pauli_lindblad_model, pna_log_scale_factor
    from llqm.techniques.twirling import twirl

    circuit = program.copy()
    if circuit.parameters:
        circuit = circuit.assign_parameters({p: parameters[p.name] for p in circuit.parameters})
    compiled = circuit if target is None else transpile(
        circuit, target=target, optimization_level=optimization_level, seed_transpiler=seed_transpiler,
        initial_layout=None if initial_layout is None else list(initial_layout))
    model = build_pauli_lindblad_model(target, compiled, fallback_1q_error=fallback_1q_error,
                                       fallback_2q_error=fallback_2q_error)
    log_factor = pna_log_scale_factor(model)
    if log_factor > MAX_LOG_FLOAT:
        raise ValueError(f"{OVERHEAD_REASON}: the addon's scale factor is exp({log_factor:.1f}), beyond float64 "
                         f"(exp({MAX_LOG_FLOAT:.1f})); choose better qubits or a shorter circuit")
    physical = [op.apply_layout(compiled.layout, num_qubits=compiled.num_qubits) if compiled.layout else op
                for op in observables]
    support = {q for op in physical for p in op.paulis for q in np.flatnonzero(p.x | p.z)}
    active = {compiled.find_bit(q).index for inst in compiled.data
              if inst.operation.name not in ("barrier", "delay") for q in inst.qubits}
    measured = {"active": sorted(active | support), "observable": sorted(support),
                "all": list(range(compiled.num_qubits))}[measured_qubits]
    compact = tuple(compact_observable(op, measured)[0] for op in physical)
    randomizations, twirl_description = [compiled], {"enabled": False}
    if twirling:
        randomizations, twirl_description = twirl(compiled, **twirling)
    problem = PNAProblem(compiled, tuple(randomizations), tuple(int(q) for q in measured), tuple(physical), compact,
                         {"final_layout": final_layout(compiled, program.num_qubits), "measured_qubits": list(measured),
                          "twirling": twirl_description, "num_randomizations": len(randomizations),
                          "compiled_ops": {k: int(v) for k, v in compiled.count_ops().items()},
                          "noise_model": model.summary()})
    outputs = {"problem": problem, "noise_model": model}
    if post_bases is not None:
        outputs["circuits"] = _post_circuits(problem, target, **post_bases)
    return outputs


def _post_circuits(problem: PNAProblem, target: Any, *, plan: str, num_random_bases: int,
                   basis_seed: int | None) -> PreparedCircuits:
    """Fix the post variant's bases from the original observables and build their circuits.

    One basis per qubit-wise commuting group, with every other measured qubit
    read in Z; ``randomized`` adds uniformly random Pauli bases.
    """
    groups = measurement_plan(problem.compact_observables)
    bases = [label.replace(_I, "Z") for label in groups.bases]
    if plan == "randomized":
        rng = np.random.default_rng(basis_seed)
        bases += ["".join(rng.choice(list("XYZ"), size=len(problem.measured_qubits))) for _ in range(num_random_bases)]
    elif plan != "observable":
        raise ValueError("measurement_plan must be 'observable' or 'randomized'")
    mplan = measurement_plan(problem.compact_observables, bases=list(dict.fromkeys(bases)))
    return _measured(problem, mplan, target)


def _measured(problem: PNAProblem, mplan: MeasurementPlan, target: Any) -> PreparedCircuits:
    circuits = tuple(tuple(measure_in_basis(c, basis, problem.measured_qubits, target=target)
                           for basis in mplan.bases) for c in problem.randomizations)
    return PreparedCircuits(problem.compiled, circuits, tuple(problem.description["final_layout"]), mplan,
                            dict(problem.description))


def partition_tiers(observable: Any, fractions: Sequence[float], base_precision: float, *,
                    match_uniform_variance: bool = True, max_precision_ratio: float = 8.0) -> list[tuple[Any, float | None]]:
    """Split an observable into tiers by cumulative 1-norm and choose each tier's precision.

    Ported from legacy ``PNA_OpenOptimized``: minimizing the predicted
    variance ``sum_t (lambda_t eps_t)^2`` at a fixed shot count gives
    ``eps_t ~ bases_t^(1/4) / sqrt(lambda_t)``; with
    ``match_uniform_variance`` the precisions are rescaled so the predicted
    error equals a uniform pass at ``base_precision``; each is clipped to
    within ``max_precision_ratio`` of it. Without fractions, one tier with
    precision None (the untiered shot count) is returned.
    """
    coeffs = np.abs(np.asarray(observable.coeffs).real)
    if not fractions or len(observable) < 2 or coeffs.sum() <= 0:
        return [(observable, None)]
    order = np.argsort(coeffs)[::-1]
    cumulative = np.cumsum(coeffs[order]) / coeffs.sum()
    cuts = np.clip(np.searchsorted(cumulative, np.cumsum(fractions), side="left") + 1, 1, len(order))
    slices, start = [], 0
    for cut in [*cuts, len(order)]:
        if cut > start:
            slices.append(order[start:cut])
            start = int(cut)
    if len(slices) < 2:
        return [(observable, None)]
    tiers = [observable[idx] for idx in slices]
    norms = np.array([np.abs(t.coeffs).sum() for t in tiers])
    bases = np.maximum(np.array([measurement_plan((t,)).num_bases for t in tiers], dtype=float), 1.0)
    shape = bases ** 0.25 / np.sqrt(norms)
    shape /= shape[0]
    scale = float(np.sqrt(np.sum(norms ** 2) / np.sum((norms * shape) ** 2))) if match_uniform_variance else 1.0
    precisions = np.clip(base_precision * scale * shape, base_precision / max_precision_ratio,
                         base_precision * max_precision_ratio)
    return [(tier, float(eps)) for tier, eps in zip(tiers, precisions, strict=False)]


def pna_propagate(problem: PNAProblem, noise_model: Any, *, max_err_terms: int, max_obs_terms: int, search_step: int,
                  atol: float, num_processes: int, batch_size: int, num_terms_to_measure: int | None,
                  tier_fractions: Sequence[float], base_precision: float, match_uniform_variance: bool,
                  max_precision_ratio: float, shots: int, min_shots_per_basis: int = 1) -> dict[str, Any]:
    """Build each observable's mitigating observable, truncate it, and tier it.

    Returns ``{"mitigating": [per-observable dict]}`` with the measured
    (compact) observable, the tiers as (observable, precision, shots per
    basis, MeasurementPlan), and truncation evidence.
    """
    import os

    from qiskit.quantum_info import SparsePauliOp
    from qiskit_addon_pna import generate_noise_mitigating_observable

    noisy = noise_model.to_noisy_circuit()
    results = []
    for observable in problem.observables:
        observable = SparsePauliOp(observable.paulis, np.asarray(observable.coeffs).real)
        saved = {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        os.environ.update({name: "1" for name in saved})
        try:
            mitigating = generate_noise_mitigating_observable(
                noisy, observable, max_err_terms=max_err_terms, max_obs_terms=max(max_obs_terms, len(observable)),
                search_step=search_step, num_processes=num_processes, atol=atol, batch_size=batch_size)
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        coeffs = np.asarray(mitigating.coeffs)
        if not np.all(np.isfinite(coeffs)):
            raise ValueError(f"{OVERHEAD_REASON}: the mitigating observable has non-finite coefficients")
        scale = float(np.abs(coeffs.real).max()) if len(coeffs) else 0.0
        if float(np.abs(coeffs.imag).max(initial=0.0)) > 1e-10 * max(scale, 1.0):
            raise ValueError("the mitigating observable is not Hermitian")
        mitigating = SparsePauliOp(mitigating.paulis, coeffs.real)
        truncated = 0.0
        if num_terms_to_measure is not None and len(mitigating) > num_terms_to_measure:
            order = np.argsort(np.abs(mitigating.coeffs))[::-1]
            truncated = float(np.abs(mitigating.coeffs[order[num_terms_to_measure:]]).sum())
            mitigating = mitigating[order[:num_terms_to_measure]]
        compact, outside = compact_observable(mitigating, problem.measured_qubits)
        tiers = []
        for tier, precision in partition_tiers(compact, tier_fractions, base_precision,
                                               match_uniform_variance=match_uniform_variance,
                                               max_precision_ratio=max_precision_ratio):
            # Every randomization needs at least one shot per basis.
            per_basis = shots if precision is None else max(math.ceil(1 / precision ** 2), min_shots_per_basis)
            tiers.append((tier, precision, per_basis, measurement_plan((tier,))))
        results.append({"measured": compact, "tiers": tiers, "terms_full": int(len(coeffs)),
                        "terms_measured": int(len(compact)), "truncated_one_norm": truncated,
                        "outside_measured_one_norm": outside,
                        "measured_one_norm": float(np.abs(compact.coeffs).sum())})
    return {"mitigating": results}


def pna_measurements(problem: PNAProblem, mitigating: Sequence[Mapping[str, Any]], *, target: Any) -> dict[str, Any]:
    """Build the raw pass's and every tier's measured circuits for each randomization."""
    raw = _measured(problem, measurement_plan(problem.compact_observables), target)
    tiers = [[_measured(problem, plan, target) for _, _, _, plan in entry["tiers"]] for entry in mitigating]
    return {"circuits": {"raw": raw, "tiers": tiers}}


class PNA(Technique):
    """Propagated noise absorption with qiskit-addon-pna (``pre`` or ``post`` variant).

    Options, besides the common ``shots``, ``seed``, ``optimization_level``,
    ``initial_layout``, ``twirling`` and ``process_isolation``: ``variant``
    (``pre`` or ``post``), ``max_err_terms`` and ``max_obs_terms`` (10000),
    ``search_step`` (4), ``atol`` (1e-8), ``num_processes`` (1),
    ``batch_size`` (1), ``num_terms_to_measure`` (None keeps all),
    ``precision_tier_fractions`` (``pre`` only; [] is untiered),
    ``base_precision`` (None means 1/sqrt(shots)),
    ``match_uniform_variance`` (True), ``max_precision_ratio`` (8),
    ``measured_qubits`` (``active``, ``observable``, ``all``),
    ``measurement_plan`` (``post``: ``observable`` or ``randomized``),
    ``num_random_bases``, ``basis_seed``, ``coverage_warning_threshold``
    (0.05), and the fallback gate errors. Twirled randomizations share the
    noise model built for the compiled circuit, as in the legacy code.
    """

    name = "pna"
    implementation = "llqm.pna.qiskit_addon_pna"

    def __init__(self, options: Mapping[str, JSONValue] | None = None) -> None:
        """Validate options; unknown option names are rejected."""
        options = dict(options or {})
        own = {"variant": "pre", "max_err_terms": 10_000, "max_obs_terms": 10_000, "search_step": 4, "atol": 1e-8,
               "num_processes": 1, "batch_size": 1, "num_terms_to_measure": None, "precision_tier_fractions": [],
               "base_precision": None, "match_uniform_variance": True, "max_precision_ratio": 8.0,
               "measured_qubits": "active", "measurement_plan": "observable", "num_random_bases": 0,
               "basis_seed": None, "coverage_warning_threshold": 0.05, "fallback_1q_error": 1e-4,
               "fallback_2q_error": 1e-2}
        specific = {key: options.pop(key, default) for key, default in own.items()}
        self.options = {**parse_common_options(self.name, options, COMMON_OPTIONS), **specific}
        if specific["variant"] not in ("pre", "post"):
            raise ValueError("variant must be 'pre' or 'post'")
        for key in ("max_err_terms", "max_obs_terms", "search_step", "num_processes", "batch_size"):
            validate_positive_integer(specific[key], key)
        if specific["num_terms_to_measure"] is not None:
            validate_positive_integer(specific["num_terms_to_measure"], "num_terms_to_measure")
        validate_nonnegative_integer(specific["num_random_bases"], "num_random_bases")
        fractions = list(specific["precision_tier_fractions"])
        if any(not 0 < f < 1 for f in fractions) or sum(fractions) >= 1:
            raise ValueError("precision_tier_fractions must be fractions in (0, 1) summing below 1")
        if fractions and specific["variant"] == "post":
            raise ValueError("precision tiers apply to the pre variant; post fixes its bases before propagation")
        if specific["measured_qubits"] not in ("active", "observable", "all"):
            raise ValueError("measured_qubits must be 'active', 'observable', or 'all'")
        self.options["precision_tier_fractions"] = fractions

    @property
    def configuration(self) -> JSONObject:
        """Return the options recorded as provenance."""
        return {**self.options, "mitigation": "pna", "approximate_propagation": self.options["batch_size"] > 1}

    def planned_shots(self, application: Application) -> int | None:
        """Return the shots of the post variant; the pre variant's depend on the propagated observable."""
        if self.options["variant"] == "post" and application.observables and self.options["measurement_plan"] == "observable":
            return self.options["shots"] * measurement_plan(application.observables).num_bases
        return None

    def admission_problems(self, application: Application, backend: BackendDescription) -> tuple[str, ...]:
        """Reject programs PNA cannot propagate or estimate on ``backend``."""
        problems = circuit_problems(application, backend, layout=self.options["initial_layout"],
                                    seeded=self.options["seed"] is not None, needs_observables=True)
        return tuple(problems)

    def start(self, job: JobContext, context: TechniqueContext) -> None:
        """Register the preparation task and its continuation."""
        plan_version = job.plan_version
        app = job.application
        layout = list(context.initial_layout) if context.initial_layout is not None else self.options["initial_layout"]
        post = self.options["variant"] == "post"
        operation = partial(
            pna_prepare, app.program, app.observables, parameters=dict(app.parameters),
            target=context.compilation_target, optimization_level=self.options["optimization_level"],
            seed_transpiler=self.options["seed"], initial_layout=layout, twirling=self.options["twirling"],
            measured_qubits=self.options["measured_qubits"], fallback_1q_error=self.options["fallback_1q_error"],
            fallback_2q_error=self.options["fallback_2q_error"],
            post_bases={"plan": self.options["measurement_plan"], "num_random_bases": self.options["num_random_bases"],
                        "basis_seed": self.options["basis_seed"]} if post else None)
        outputs = {"problem": "pna_problem", "noise_model": "noise_model"}
        if post:
            outputs["circuits"] = "measurement_circuits"
        cid = new_id()
        task = self._task(job, plan_version=plan_version, task_type=PYTHON_CPU, operation=operation,
                          stage=STAGE_PREPARE, continuation_id=cid, expected_outputs=outputs,
                          resources=cpu_resources(self.options["process_isolation"]),
                          calibration_snapshot_ids=context.snapshot_ids)
        handler = self._post_dispatch if post else self._schedule_propagation
        job.register(tasks=(task,), continuations=(self._continuation(
            job, continuation_id=cid, plan_version=plan_version, stage=STAGE_PREPARE,
            handler=partial(handler, job, cid, plan_version, context), required_task_ids=(task.task_id,)),))

    def recover(self, job: JobContext, continuation_id: str, reason: str) -> bool:
        """End the job as infeasible when the noise overhead cannot be represented."""
        if OVERHEAD_REASON in reason and job.status is JobStatus.ACTIVE:
            job.terminate(JobStatus.INFEASIBLE, reason=reason)
        return False

    def _propagation_task(self, job, plan, cid, problem, model):
        base = self.options["base_precision"] or 1 / math.sqrt(self.options["shots"])
        operation = partial(
            pna_propagate, max_err_terms=self.options["max_err_terms"], max_obs_terms=self.options["max_obs_terms"],
            search_step=self.options["search_step"], atol=self.options["atol"],
            num_processes=self.options["num_processes"], batch_size=self.options["batch_size"],
            num_terms_to_measure=self.options["num_terms_to_measure"],
            tier_fractions=self.options["precision_tier_fractions"], base_precision=base,
            match_uniform_variance=self.options["match_uniform_variance"],
            max_precision_ratio=self.options["max_precision_ratio"], shots=self.options["shots"],
            min_shots_per_basis=(self.options["twirling"] or {}).get("num_twirls", 1))
        isolated = cpu_resources(self.options["process_isolation"])
        return self._task(job, plan_version=plan, task_type=PYTHON_CPU, operation=operation, stage=STAGE_PROPAGATE,
                          continuation_id=cid, expected_outputs={"mitigating": "pna_observable"},
                          input_refs={"problem": problem.artifact_id, "noise_model": model.artifact_id},
                          resources=ResourceRequirements(cpu_cores=self.options["num_processes"],
                                                         capabilities=isolated.capabilities))

    @staticmethod
    def _outputs(inputs: ContinuationInputs) -> dict[str, Artifact]:
        (artifacts,) = inputs.values()
        return {a.output_name: a for a in artifacts}

    # -- pre variant --

    def _schedule_propagation(self, job, cid, plan, context, inputs):
        """Register the propagation task after preparation."""
        outputs = self._outputs(inputs)
        next_cid = new_id()
        task = self._propagation_task(job, plan, next_cid, outputs["problem"], outputs["noise_model"])
        job.stage_continuation(cid, tasks=(task,), continuations=(self._continuation(
            job, continuation_id=next_cid, plan_version=plan, stage=STAGE_PROPAGATE,
            handler=partial(self._schedule_measurements, job, next_cid, plan, context, outputs["problem"]),
            required_task_ids=(task.task_id,)),))

    def _schedule_measurements(self, job, cid, plan, context, problem, inputs):
        """Register the task building the raw and tiered measured circuits."""
        (mitigating,) = self._outputs(inputs).values()
        next_cid = new_id()
        operation = partial(pna_measurements, target=context.compilation_target)
        task = self._task(job, plan_version=plan, task_type=PYTHON_CPU, operation=operation,
                          stage=STAGE_MEASUREMENTS, continuation_id=next_cid,
                          expected_outputs={"circuits": "measurement_circuits"},
                          input_refs={"problem": problem.artifact_id, "mitigating": mitigating.artifact_id},
                          resources=cpu_resources(self.options["process_isolation"]))
        job.stage_continuation(cid, tasks=(task,), continuations=(self._continuation(
            job, continuation_id=next_cid, plan_version=plan, stage=STAGE_DISPATCH,
            handler=partial(self._pre_dispatch, job, next_cid, plan, context, problem, mitigating),
            required_task_ids=(task.task_id,)),))

    def _pre_dispatch(self, job, cid, plan, context, problem, mitigating, inputs):
        """Create the raw and tiered QPU tasks and the estimation fan-in."""
        (circuits,) = self._outputs(inputs).values()
        num_r = len(problem.data.randomizations)
        estimate_cid = new_id()
        groups = {"raw": self._tasks_for(job, plan, context, ArtifactView(circuits, circuits.data["raw"]),
                                         [self.options["shots"]], estimate_cid, num_r, ("raw",), (0,))}
        for k, entry in enumerate(mitigating.data):
            for t, (_, _, per_basis, _) in enumerate(entry["tiers"]):
                view = ArtifactView(circuits, circuits.data["tiers"][k][t])
                groups[(k, t)] = self._tasks_for(job, plan, context, view, [per_basis], estimate_cid, num_r,
                                                 (f"tier{t}", k), (1, k, t))
        required = tuple(tid for indices in groups.values() for tid in indices)
        tasks = [task for indices in groups.values() for task in indices.values()]
        job.stage_continuation(cid, tasks=[t for t, _ in tasks], continuations=(self._continuation(
            job, continuation_id=estimate_cid, plan_version=plan, stage=STAGE_ESTIMATE,
            handler=partial(self._estimate_pre, job, estimate_cid, plan, problem, mitigating, circuits,
                            {g: {tid: rb for tid, (_, rb) in ix.items()} for g, ix in groups.items()}),
            required_task_ids=required, expected_outputs={"estimate": "expectation_values"},
            requires_common_snapshot=True),))

    def _tasks_for(self, job, plan, context, view, shots, cid, num_r, role, seed_keys):
        """Return {task_id: (task, (r, b))} for one prepared-circuit set, splitting shots over randomizations."""
        split = split_shots(shots[0], num_r) if num_r > 1 else shots
        made = self._measurement_tasks(
            job, plan_version=plan, prepared=view, shots=split, backend_id=context.backend.backend_id,
            continuation_id=cid, stage=STAGE_MEASURE, seed=self.options["seed"], seed_keys=seed_keys,
            snapshot_ids=context.snapshot_ids, layout={"role": list(map(str, role))})
        return {task.task_id: (task, (r, b)) for task, r, b in made}

    def _estimate_pre(self, job, cid, plan, problem, mitigating, circuits, groups, inputs):
        """Estimate the raw and mitigating observables and submit the result."""
        data = problem.data
        num_r = len(data.randomizations)
        raw_set = circuits.data["raw"]
        raw = estimate(data.compact_observables, raw_set.plan,
                       self._counts_matrix(inputs, groups["raw"], num_r, raw_set.plan.num_bases))
        values, errors, evidence = [], [], []
        for k, entry in enumerate(mitigating.data):
            total, variance, tiers = 0.0, 0.0, []
            for t, (tier, precision, per_basis, tplan) in enumerate(entry["tiers"]):
                result = estimate((tier,), tplan, self._counts_matrix(inputs, groups[(k, t)], num_r, tplan.num_bases))
                total += result.values[0]
                variance += result.std_errors[0] ** 2
                tiers.append({"terms": len(tier), "bases": tplan.num_bases, "precision": precision,
                              "shots_per_basis": per_basis, "value": result.values[0]})
            values.append(total)
            errors.append(math.sqrt(variance))
            evidence.append({**{key: entry[key] for key in ("terms_full", "terms_measured", "truncated_one_norm",
                                                            "outside_measured_one_norm", "measured_one_norm")},
                             "tiers": tiers})
        self._submit(job, cid, plan, data, raw, values, errors, evidence, inputs, groups)

    # -- post variant --

    def _post_dispatch(self, job, cid, plan, context, inputs):
        """Create the measurement QPU tasks and the propagation task, which run concurrently."""
        outputs = self._outputs(inputs)
        problem, circuits = outputs["problem"], outputs["circuits"]
        num_r = len(problem.data.randomizations)
        estimate_cid = new_id()
        indices = self._tasks_for(job, plan, context, circuits, [self.options["shots"]], estimate_cid, num_r,
                                  ("measure",), (0,))
        propagation = self._propagation_task(job, plan, estimate_cid, problem, outputs["noise_model"])
        job.stage_continuation(cid, tasks=[*(t for t, _ in indices.values()), propagation], continuations=(
            self._continuation(
                job, continuation_id=estimate_cid, plan_version=plan, stage=STAGE_ESTIMATE,
                handler=partial(self._estimate_post, job, estimate_cid, plan, problem, circuits, propagation.task_id,
                                {tid: rb for tid, (_, rb) in indices.items()}),
                required_task_ids=(*indices, propagation.task_id), expected_outputs={"estimate": "expectation_values"},
                requires_common_snapshot=True),))

    def _estimate_post(self, job, cid, plan, problem, circuits, propagation_id, indices, inputs):
        """Contract the mitigating observable against the collected counts."""
        data = problem.data
        prepared = circuits.data
        num_r = len(data.randomizations)
        counts = self._counts_matrix(inputs, indices, num_r, prepared.plan.num_bases)
        raw = estimate(data.compact_observables, prepared.plan, counts)
        (mitigating,) = inputs[propagation_id]
        values, errors, evidence = [], [], []
        for entry in mitigating.data:
            mplan = measurement_plan((entry["measured"],), bases=prepared.plan.bases)
            result = estimate((entry["measured"],), mplan, counts)
            uncovered = mplan.uncovered_one_norm[0]
            fraction = uncovered / entry["measured_one_norm"] if entry["measured_one_norm"] else 0.0
            values.append(result.values[0])
            errors.append(result.std_errors[0])
            evidence.append({**{key: entry[key] for key in ("terms_full", "terms_measured", "truncated_one_norm",
                                                            "outside_measured_one_norm", "measured_one_norm")},
                             "uncovered_one_norm": uncovered, "uncovered_one_norm_fraction": fraction,
                             "coverage_warning": fraction > self.options["coverage_warning_threshold"],
                             "num_bases": prepared.plan.num_bases})
        self._submit(job, cid, plan, data, raw, values, errors, evidence, inputs, {"all": indices})

    def _submit(self, job, cid, plan, data, raw, values, errors, evidence, inputs, groups):
        sources = [a for tid in inputs for a in inputs[tid]]
        qpu = [a for a in sources if a.kind == "counts"]
        final = Artifact(
            kind=ArtifactKind.EXPECTATION_VALUES, output_name="estimate", job_id=job.job_id, plan_version=plan,
            data=estimate_artifact_data(
                job.application, values, errors, raw_values=list(raw.values), raw_std_errors=list(raw.std_errors),
                variant=self.options["variant"], mitigating=evidence, shots=sum(sum(a.data.values()) for a in qpu),
                num_qpu_tasks=len(qpu), num_randomizations=len(data.randomizations)),
            producer_continuation_id=cid, dependency_ids=tuple(a.artifact_id for a in sources),
            backend_id=qpu[0].backend_id, layout={k: v for k, v in data.description.items() if k != "noise_model"},
            configuration=self.configuration,
            calibration_snapshot_ids=tuple(dict.fromkeys(s for a in sources for s in a.calibration_snapshot_ids)),
            metadata={"mitigation": "pna", "noise_model": data.description["noise_model"]})
        job.stage_continuation(cid, artifacts=(final,), candidate_artifact_id=final.artifact_id)
