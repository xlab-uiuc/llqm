"""Zero-noise extrapolation (ZNE) with Mitiq folding, expressed as LLQM tasks.

The program is folded to several noise scale factors, each folded circuit is
measured on the bound backend, and the expectation values are extrapolated
to zero noise. Phases:

1. ``start`` registers one CPU fold task per (folding method, scale factor,
   trial). Each folds the logical program with Mitiq, compiles it at
   optimization level 0 against a shared initial layout (so folded gates are
   never cancelled), and builds one measured circuit per measurement basis.
   When 1 is not among the scale factors, an unfolded baseline circuit is
   added, since every run reports an unmitigated value.
2. Each folded circuit's QPU tasks (one per basis) are created by a
   continuation. In ``pipelined`` mode every fold task has its own
   continuation, so a folded circuit executes as soon as it exists while
   other folds are still running; the extrapolation continuation reserves
   those QPU tasks up front. In ``barrier`` mode one continuation waits for
   every fold and then creates all QPU tasks, so folding and execution do
   not overlap (the legacy profiled runs used this to attribute resources).
3. The extrapolation continuation, a common-snapshot group over every QPU
   task, estimates each circuit, averages trials, and extrapolates each
   folding method with each configured extrapolator. The first folding
   method with the first extrapolator gives the mitigated value; every other
   result is recorded. A result is never chosen by comparing it with a
   known ideal value.

Linear, polynomial, and Richardson extrapolations are linear in the data, so
their standard errors are propagated exactly; the exponential fit's error is
reported as unavailable.
"""

from collections.abc import Mapping, Sequence
from functools import partial
from math import sqrt
from typing import Any

import numpy as np
from mitiq.zne.inference import ExpFactory, LinearFactory, PolyFactory, RichardsonFactory
from mitiq.zne.scaling.folding import fold_gates_at_random, fold_global

from llqm.backends.base import PYTHON_CPU, BackendDescription
from llqm.common.types import JSONObject, JSONValue
from llqm.common.validation import validate_positive_integer
from llqm.core.application import Application
from llqm.core.artifact import Artifact, ArtifactKind
from llqm.core.continuation import ContinuationInputs
from llqm.core.job import JobContext, TaskReservation
from llqm.techniques.base import (
    COMMON_OPTIONS,
    Technique,
    TechniqueContext,
    circuit_problems,
    cpu_resources,
    new_id,
    parse_common_options,
)
from llqm.techniques.estimation import estimate, measurement_plan, prepare_measured_circuits
from llqm.techniques.unmitigated import estimate_artifact_data

__all__ = ["ZNE", "fold_and_prepare", "extrapolate", "FOLDING_METHODS", "EXTRAPOLATORS"]

FOLDING_METHODS = ("global", "random")
EXTRAPOLATORS = ("linear", "polynomial", "exponential", "richardson")
STAGE_FOLD = "zne_fold"
STAGE_MEASURE = "zne_execute"
STAGE_DISPATCH = "zne_dispatch"
STAGE_EXTRAPOLATE = "zne_extrapolate"


def fold_and_prepare(program: Any, plan: Any, *, method: str, scale_factor: float, fold_seed: int | None,
                     parameters: Mapping[str, Any], target: Any, initial_layout: Sequence[int] | None,
                     seed_transpiler: int | None) -> dict[str, Any]:
    """Fold ``program`` to ``scale_factor`` and build its measured circuits.

    ``method`` is ``global`` (Mitiq ``fold_global``), ``random``
    (``fold_gates_at_random`` with ``fold_seed``), or ``none`` for the
    unfolded baseline. The folded circuit is compiled at optimization
    level 0 so its inverse pairs survive. The description records the
    folded and compiled gate counts and the achieved two-qubit scaling.
    """

    circuit = program.copy()
    if circuit.parameters:
        circuit = circuit.assign_parameters({p: parameters[p.name] for p in circuit.parameters})
    if method == "global":
        folded = fold_global(circuit, scale_factor)
    elif method == "random":
        folded = fold_gates_at_random(circuit, scale_factor, seed=fold_seed)
    elif method == "none":
        folded = circuit
    else:
        raise ValueError(f"unknown folding method {method!r}")
    out = prepare_measured_circuits(folded, plan, parameters={}, target=target, optimization_level=0,
                                    seed_transpiler=seed_transpiler, initial_layout=initial_layout)
    original = sum(1 for inst in circuit.data if len(inst.qubits) == 2)
    scaled = sum(1 for inst in folded.data if len(inst.qubits) == 2)
    out["prepared"].description.update({
        "folding_method": method, "scale_factor": scale_factor, "fold_seed": fold_seed,
        "folded_size": folded.size(), "original_size": circuit.size(),
        "achieved_two_qubit_scale": None if original == 0 else scaled / original,
    })
    return out


def extrapolate(name: str, scale_factors: Sequence[float], values: Sequence[float],
                std_errors: Sequence[float | None], *, order: int = 2) -> tuple[float, float | None]:
    """Extrapolate ``values`` to zero noise and return (value, standard error).

    Linear-in-data extrapolators propagate the standard errors through
    their weights, which are obtained by extrapolating unit vectors. The
    exponential fit is nonlinear, so its error is None.
    """

    functions = {
        "linear": LinearFactory.extrapolate,
        "polynomial": partial(PolyFactory.extrapolate, order=order),
        "richardson": RichardsonFactory.extrapolate,
        "exponential": ExpFactory.extrapolate,
    }
    if name not in functions:
        raise ValueError(f"unknown extrapolator {name!r}")
    function = functions[name]
    value = float(function(list(scale_factors), list(values)))
    if name == "exponential" or any(e is None for e in std_errors):
        return value, None
    weights = [float(function(list(scale_factors), list(np.eye(len(values))[i]))) for i in range(len(values))]
    return value, sqrt(sum((w * e) ** 2 for w, e in zip(weights, std_errors, strict=False)))


class ZNE(Technique):
    """Zero-noise extrapolation with Mitiq folding and extrapolation.

    Options, besides the common ``shots`` (per measured circuit), ``seed``,
    ``initial_layout`` and ``process_isolation``: ``scale_factors``
    (default [1, 3, 5], each at least 1), ``folding_methods`` (subset of
    ``global`` and ``random``, default ``["global"]``), ``num_trials``
    (folds per scale factor for random folding, default 1),
    ``extrapolators`` (ordered, the first is primary; default
    ``["linear"]``), ``polynomial_order`` (default 2), and ``mode``
    (``pipelined`` or ``barrier``, default ``pipelined``). Optimization
    levels above 0 and twirling are rejected: transpiler optimization can
    cancel folded gates.
    """

    name = "zne"
    implementation = "llqm.zne.mitiq"

    def __init__(self, options: Mapping[str, JSONValue] | None = None) -> None:
        """Validate options; unknown option names are rejected."""
        options = dict(options or {})
        own = {"scale_factors": [1, 3, 5], "folding_methods": ["global"], "num_trials": 1,
               "extrapolators": ["linear"], "polynomial_order": 2, "mode": "pipelined"}
        specific = {key: options.pop(key, default) for key, default in own.items()}
        self.options = {**parse_common_options(self.name, options, COMMON_OPTIONS), **specific}
        scales = [float(s) for s in specific["scale_factors"]]
        if len(scales) < 2 or len(set(scales)) != len(scales) or min(scales) < 1:
            raise ValueError("scale_factors needs at least two distinct values, each at least 1")
        methods = list(specific["folding_methods"])
        if not methods or set(methods) - set(FOLDING_METHODS) or len(set(methods)) != len(methods):
            raise ValueError(f"folding_methods must be distinct entries of {FOLDING_METHODS}")
        extrapolators = list(specific["extrapolators"])
        if not extrapolators or set(extrapolators) - set(EXTRAPOLATORS):
            raise ValueError(f"extrapolators must be entries of {EXTRAPOLATORS}")
        validate_positive_integer(specific["num_trials"], "num_trials")
        validate_positive_integer(specific["polynomial_order"], "polynomial_order")
        if specific["mode"] not in ("pipelined", "barrier"):
            raise ValueError("mode must be 'pipelined' or 'barrier'")
        self.options.update(scale_factors=scales, folding_methods=methods, extrapolators=extrapolators)

    @property
    def configuration(self) -> JSONObject:
        """Return the options recorded as provenance."""
        return {**self.options, "mitigation": "zne", "folding_provider": "mitiq"}

    def _circuits(self) -> list[tuple[str, float, int]]:
        """Return (method, scale factor, trial) for every executed circuit, baseline first."""
        circuits = [] if 1.0 in self.options["scale_factors"] else [("none", 1.0, 0)]
        for method in self.options["folding_methods"]:
            trials = self.options["num_trials"] if method == "random" else 1
            circuits += [(method, s, t) for s in self.options["scale_factors"] for t in range(trials)]
        return circuits

    def planned_shots(self, application: Application) -> int | None:
        """Return shots per circuit times bases times executed circuits."""
        if not application.observables:
            return None
        bases = measurement_plan(application.observables).num_bases
        return self.options["shots"] * bases * len(self._circuits())

    def admission_problems(self, application: Application, backend: BackendDescription) -> tuple[str, ...]:
        """Reject programs ZNE cannot fold or estimate on ``backend``."""
        problems = circuit_problems(application, backend, layout=self.options["initial_layout"],
                                    seeded=self.options["seed"] is not None, needs_observables=True)
        if self.options["optimization_level"] != 0:
            problems.append("zne compiles folded circuits at optimization_level 0; higher levels can cancel folds")
        if self.options["twirling"] is not None:
            problems.append("zne does not support twirling")
        return tuple(problems)

    def start(self, job: JobContext, context: TechniqueContext) -> None:
        """Register the fold tasks, their dispatch continuations, and the extrapolation."""
        plan_version = job.plan_version
        app = job.application
        mplan = measurement_plan(app.observables)
        layout = list(context.initial_layout) if context.initial_layout is not None else (
            self.options["initial_layout"] or list(range(app.program.num_qubits)))
        circuits = self._circuits()
        seed = self.options["seed"]
        fold_tasks, dispatch_cids = [], []
        extrapolate_cid = new_id()
        qpu_ids = {(i, b): new_id() for i in range(len(circuits)) for b in range(mplan.num_bases)}
        barrier_cid = new_id()
        for index, (method, scale, trial) in enumerate(circuits):
            dispatch_cid = new_id() if self.options["mode"] == "pipelined" else barrier_cid
            operation = partial(
                fold_and_prepare, app.program, mplan, method=method, scale_factor=scale,
                fold_seed=None if seed is None else seed + 1000 * index + trial, parameters=dict(app.parameters),
                target=context.compilation_target, initial_layout=layout if context.compilation_target else None,
                seed_transpiler=seed)
            fold_tasks.append(self._task(
                job, plan_version=plan_version, task_type=PYTHON_CPU, operation=operation, stage=STAGE_FOLD,
                continuation_id=dispatch_cid, expected_outputs={"prepared": "measurement_circuits"},
                configuration={**self.configuration, "folding_method": method, "scale_factor": scale, "trial": trial},
                resources=cpu_resources(self.options["process_isolation"]), calibration_snapshot_ids=context.snapshot_ids))
            dispatch_cids.append(dispatch_cid)
        continuations, reservations = [], []
        if self.options["mode"] == "pipelined":
            for index, (task, dispatch_cid) in enumerate(zip(fold_tasks, dispatch_cids, strict=False)):
                continuations.append(self._continuation(
                    job, continuation_id=dispatch_cid, plan_version=plan_version, stage=STAGE_DISPATCH,
                    handler=partial(self._dispatch, job, dispatch_cid, plan_version, context,
                                    {task.task_id: index}, qpu_ids, circuits),
                    required_task_ids=(task.task_id,)))
                reservations += [TaskReservation(task_id=qpu_ids[(index, b)], creator_continuation_id=dispatch_cid)
                                 for b in range(mplan.num_bases)]
        else:
            continuations.append(self._continuation(
                job, continuation_id=barrier_cid, plan_version=plan_version, stage=STAGE_DISPATCH,
                handler=partial(self._dispatch, job, barrier_cid, plan_version, context,
                                {t.task_id: i for i, t in enumerate(fold_tasks)}, qpu_ids, circuits),
                required_task_ids=tuple(t.task_id for t in fold_tasks)))
            reservations += [TaskReservation(task_id=tid, creator_continuation_id=barrier_cid)
                             for tid in qpu_ids.values()]
        continuations.append(self._continuation(
            job, continuation_id=extrapolate_cid, plan_version=plan_version, stage=STAGE_EXTRAPOLATE,
            handler=partial(self._extrapolate, job, extrapolate_cid, plan_version, mplan, qpu_ids, circuits),
            required_task_ids=tuple(qpu_ids.values()), expected_outputs={"estimate": "expectation_values"},
            requires_common_snapshot=True))
        self._extrapolate_cid = extrapolate_cid
        job.register(tasks=fold_tasks, continuations=continuations, reservations=reservations)

    def _dispatch(self, job: JobContext, cid: str, plan: int, context: TechniqueContext,
                  fold_index: Mapping[str, int], qpu_ids: Mapping[tuple[int, int], str],
                  circuits: Sequence[tuple[str, float, int]], inputs: ContinuationInputs) -> None:
        """Create the QPU tasks of the folded circuits whose preparation finished."""
        tasks = []
        for task_id, index in fold_index.items():
            (prepared,) = inputs[task_id]
            method, scale, trial = circuits[index]
            num_bases = prepared.data.plan.num_bases
            tasks += [task for task, _, _ in self._measurement_tasks(
                job, plan_version=plan, prepared=prepared, shots=[self.options["shots"]],
                backend_id=context.backend.backend_id, continuation_id=self._extrapolate_cid, stage=STAGE_MEASURE,
                seed=self.options["seed"], seed_keys=(index,), snapshot_ids=context.snapshot_ids,
                layout={"circuit_index": index},
                configuration={**self.configuration, "folding_method": method, "scale_factor": scale, "trial": trial},
                task_ids={(0, b): qpu_ids[(index, b)] for b in range(num_bases)})]
        job.stage_continuation(cid, tasks=tasks)

    def _extrapolate(self, job: JobContext, cid: str, plan: int, mplan: Any,
                     qpu_ids: Mapping[tuple[int, int], str], circuits: Sequence[tuple[str, float, int]],
                     inputs: ContinuationInputs) -> None:
        """Estimate every circuit, extrapolate, and submit the primary result."""
        app = job.application
        per_circuit = []
        for index in range(len(circuits)):
            counts = [[next(a for a in inputs[qpu_ids[(index, b)]] if a.kind == "counts").data
                       for b in range(mplan.num_bases)]]
            per_circuit.append(estimate(app.observables, mplan, counts))
        scales = self.options["scale_factors"]

        def curve(method):
            """Return trial-averaged values and errors per scale factor for each observable."""
            values, errors = [], []
            for s in scales:
                group = [e for (m, f, _), e in zip(circuits, per_circuit, strict=False) if m == method and f == s]
                values.append(np.mean([e.values for e in group], axis=0))
                errors.append(np.sqrt(np.sum([np.square(e.std_errors) for e in group], axis=0)) / len(group))
            return np.array(values), np.array(errors)

        results, failures, curves = {}, {}, {}
        for method in self.options["folding_methods"]:
            values, errors = curve(method)
            curves[method] = {"scale_factors": scales, "values": values.T.tolist(), "std_errors": errors.T.tolist()}
            for name in self.options["extrapolators"]:
                try:
                    pairs = [extrapolate(name, scales, values[:, k], errors[:, k],
                                         order=self.options["polynomial_order"]) for k in range(values.shape[1])]
                except Exception as exc:
                    failures[f"{method}/{name}"] = f"{type(exc).__name__}: {exc}"
                    continue
                results[f"{method}/{name}"] = {"values": [v for v, _ in pairs], "std_errors": [e for _, e in pairs]}
        primary = f"{self.options['folding_methods'][0]}/{self.options['extrapolators'][0]}"
        if primary not in results:
            raise ValueError(f"primary extrapolation {primary} failed: {failures.get(primary)}")
        baseline = next(i for i, (m, f, _) in enumerate(circuits) if f == 1.0 and m in ("none", self.options["folding_methods"][0]))
        sources = [a for tid in qpu_ids.values() for a in inputs[tid]]
        final = Artifact(
            kind=ArtifactKind.EXPECTATION_VALUES, output_name="estimate", job_id=job.job_id, plan_version=plan,
            data=estimate_artifact_data(
                app, results[primary]["values"], results[primary]["std_errors"], primary=primary,
                raw_values=list(per_circuit[baseline].values), raw_std_errors=list(per_circuit[baseline].std_errors),
                extrapolations=results, failed_extrapolations=failures, curves=curves,
                shots=sum(e.shots for e in per_circuit), num_bases=mplan.num_bases, num_circuits=len(circuits)),
            producer_continuation_id=cid, dependency_ids=tuple(a.artifact_id for a in sources),
            backend_id=sources[0].backend_id, configuration=self.configuration,
            calibration_snapshot_ids=tuple(dict.fromkeys(s for a in sources for s in a.calibration_snapshot_ids)),
            metadata={"mitigation": "zne", "measurement_plan": mplan.describe()})
        job.stage_continuation(cid, artifacts=(final,), candidate_artifact_id=final.artifact_id)
