"""Probabilistic error cancellation (PEC) with Mitiq sampling, expressed as LLQM tasks.

PEC's estimator is the mean of independent terms ``gamma * sign_i * <O>_i``,
one per sampled circuit, and gamma is fixed by the noise model before any
sampling. The phases are:

1. ``start`` registers a CPU task that compiles the program, builds the
   noise model (a calibration-derived or learned sparse Pauli-Lindblad
   model, or Mitiq local depolarizing representations) for the compiled
   circuit, computes gamma, and prepares the unmitigated baseline's measured
   circuits.
2. The plan continuation derives the sample count as Mitiq does,
   ``N = ceil((gamma / precision)^2)`` capped at ``max_num_samples``, and
   rejects an overhead above ``max_log10_gamma`` before any sampling. It
   registers the sampling CPU tasks (``samples_per_task`` circuits each,
   with independent seeds), the baseline's QPU tasks, and the estimation
   continuation, which reserves every sample's QPU tasks up front.
3. In ``pipelined`` mode each sampling task has its own continuation, which
   creates its samples' QPU tasks (one per measurement basis) as soon as
   they exist, so execution overlaps sampling. In ``barrier`` mode one
   continuation creates them after every sample is drawn.
4. Estimation, a common-snapshot group, averages ``gamma * sign * value``
   over the samples, with the standard error of that mean.

Sampling tasks can run in isolated worker processes (``process_isolation``),
since Mitiq sampling is pure Python and does not scale on threads.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from llqm.backends.base import PYTHON_CPU, BackendDescription
from llqm.common.types import JSONObject, JSONValue
from llqm.common.validation import validate_positive_integer
from llqm.core.application import Application
from llqm.core.artifact import Artifact, ArtifactKind
from llqm.core.continuation import ContinuationInputs
from llqm.core.job import JobContext, JobStatus, TaskReservation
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
from llqm.techniques.estimation import estimate, measurement_plan, prepare_measured_circuits
from llqm.techniques.unmitigated import estimate_artifact_data

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

__all__ = ["PEC", "PECModel", "build_pec_model", "sample_pec_circuits", "num_samples_for_gamma"]

STAGE_MODEL = "pec_noise_model"
STAGE_PLAN = "pec_plan"
STAGE_SAMPLE = "pec_sampling"
STAGE_DISPATCH = "pec_dispatch"
STAGE_MEASURE = "pec_execute"
STAGE_ESTIMATE = "pec_estimate"
OVERHEAD_REASON = "pec overhead exceeds max_log10_gamma"


def num_samples_for_gamma(gamma: float, precision: float, max_num_samples: int) -> tuple[int, float]:
    """Return (samples to draw, samples required) by Mitiq's rule ``(gamma / precision)^2``.

    The rule assumes an observable bounded by 1. The required count is kept
    uncapped (it may be inf when gamma overflows).
    """
    required = (gamma / precision) ** 2 if math.isfinite(gamma) else math.inf
    if math.isfinite(required) and required <= max_num_samples:
        return max(1, math.ceil(required)), required
    return max_num_samples, required


@dataclass(frozen=True, slots=True, eq=False)
class PECModel:
    """A compiled circuit, its quasi-probability representations, and their overhead.

    ``gamma`` is the representations' one-norm product (what Mitiq samples
    with; inf if it overflows) and ``log10_gamma`` its finite logarithm.
    """

    compiled: Any
    representations: list[Any]
    gamma: float
    log10_gamma: float
    summary: dict[str, Any] = field(default_factory=dict)


def build_pec_model(program: Any, plan: Any, *, parameters: Mapping[str, Any], target: Any,
                    optimization_level: int, seed_transpiler: int | None, initial_layout: Sequence[int] | None,
                    noise_model: str, fallback_1q_error: float, fallback_2q_error: float,
                    learned: Sequence[Any] | None = None) -> dict[str, Any]:
    """Compile the program, build its PEC representations, and prepare the baseline.

    Returns ``{"model": PECModel, "baseline": PreparedCircuits}``.
    """
    from mitiq.pec.sampling import sample_circuit

    from llqm.techniques.noise import build_pauli_lindblad_model, local_depolarizing_representations

    baseline = prepare_measured_circuits(program, plan, parameters=parameters, target=target,
                                         optimization_level=optimization_level, seed_transpiler=seed_transpiler,
                                         initial_layout=initial_layout)["prepared"]
    compiled = baseline.compiled
    if noise_model == "local_depolarizing":
        representations, summary = local_depolarizing_representations(
            target, compiled, fallback_1q_error=fallback_1q_error, fallback_2q_error=fallback_2q_error)
        log_gamma = None
    else:
        source = "learned" if noise_model == "pauli_lindblad_learned" else "calibration"
        model = build_pauli_lindblad_model(target, compiled, source=source, learned=learned,
                                           fallback_1q_error=fallback_1q_error, fallback_2q_error=fallback_2q_error)
        representations, summary = model.to_mitiq_representations(), model.summary()
        log_gamma = model.gate_local_log_gamma
    _, _, gamma = sample_circuit(compiled, representations, num_samples=1,
                                 random_state=np.random.RandomState(0))
    gamma = float(gamma)
    log10_gamma = log_gamma / math.log(10) if log_gamma is not None else (
        math.log10(gamma) if math.isfinite(gamma) else math.inf)
    summary = {**summary, "gamma": gamma if math.isfinite(gamma) else None,
               "log10_gamma": log10_gamma if math.isfinite(log10_gamma) else None}
    return {"model": PECModel(compiled, representations, gamma, log10_gamma, summary), "baseline": baseline}


def sample_pec_circuits(model: PECModel, plan: Any, *, indices: Sequence[int], seeds: Sequence[int],
                        target: Any, layout: Sequence[int]) -> dict[str, Any]:
    """Draw one sampled circuit per index with its own seed and build its measured circuits.

    Returns ``{"samples": [(index, sign, norm, PreparedCircuits), ...]}``.
    """
    import warnings

    from mitiq.pec.sampling import sample_circuit

    samples = []
    for index, seed in zip(indices, seeds, strict=False):
        state = np.random.RandomState(np.random.MT19937(np.random.SeedSequence(seed)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            circuits, signs, norm = sample_circuit(model.compiled.copy(), model.representations,
                                                   random_state=state, num_samples=1)
        # Operations without a representation are executed as they are (no cancellation).
        missing = [str(w.message) for w in caught if "No representation found" in str(w.message)]
        non_identity = [m for m in missing if not set(m.split("for", 1)[1]) <= set(" \n:─.Iq_0123456789")]
        # The input is a qiskit circuit, so Mitiq returns one (its stubs give the QPROGRAM union).
        sampled = cast("QuantumCircuit", circuits[0])
        sampled._layout = model.compiled.layout
        prepared = prepare_measured_circuits(sampled, plan, parameters={}, target=target, optimization_level=0,
                                             seed_transpiler=None, compiled=sampled)["prepared"]
        if list(prepared.layout) != list(layout):
            raise ValueError("a sampled circuit lost the compiled layout")
        prepared.description.update(unrepresented_operations=len(missing),
                                    unrepresented_non_identity=len(non_identity))
        samples.append((index, int(signs[0]), float(norm), prepared))
    return {"samples": samples}


class PEC(Technique):
    """Probabilistic error cancellation with Mitiq sampling.

    Options, besides the common ``shots`` (per sampled circuit and basis),
    ``seed``, ``optimization_level``, ``initial_layout`` and
    ``process_isolation``: ``noise_model`` (``pauli_lindblad``, default;
    ``pauli_lindblad_learned``, which needs a backend offering a noise
    learner; or ``local_depolarizing``), ``precision`` (default 0.03),
    ``max_num_samples`` (default 100), ``max_log10_gamma`` (None, or the
    largest admissible overhead), ``samples_per_task`` (default 1),
    ``mode`` (``pipelined`` or ``barrier``), and the fallback errors for
    gates without calibration.
    """

    name = "pec"
    implementation = "llqm.pec.mitiq"

    def __init__(self, options: Mapping[str, JSONValue] | None = None) -> None:
        """Validate options; unknown option names are rejected."""
        options = dict(options or {})
        own = {"noise_model": "pauli_lindblad", "precision": 0.03, "max_num_samples": 100,
               "max_log10_gamma": None, "samples_per_task": 1, "mode": "pipelined",
               "fallback_1q_error": 1e-4, "fallback_2q_error": 1e-2}
        specific = {key: options.pop(key, default) for key, default in own.items()}
        self.options = {**parse_common_options(self.name, options, COMMON_OPTIONS), **specific}
        if specific["noise_model"] not in ("pauli_lindblad", "pauli_lindblad_learned", "local_depolarizing"):
            raise ValueError("noise_model must be pauli_lindblad, pauli_lindblad_learned, or local_depolarizing")
        if not 0 < specific["precision"] <= 1:
            raise ValueError("precision must lie in (0, 1]")
        validate_positive_integer(specific["max_num_samples"], "max_num_samples")
        validate_positive_integer(specific["samples_per_task"], "samples_per_task")
        if specific["mode"] not in ("pipelined", "barrier"):
            raise ValueError("mode must be 'pipelined' or 'barrier'")

    @property
    def configuration(self) -> JSONObject:
        """Return the options recorded as provenance."""
        return {**self.options, "mitigation": "pec", "sampling_provider": "mitiq"}

    def planned_shots(self, application: Application) -> int | None:
        """Return the bound: every sample at its cap plus the baseline, in every basis."""
        if not application.observables:
            return None
        bases = measurement_plan(application.observables).num_bases
        return self.options["shots"] * bases * (self.options["max_num_samples"] + 1)

    def admission_problems(self, application: Application, backend: BackendDescription) -> tuple[str, ...]:
        """Reject programs PEC cannot sample or estimate on ``backend``."""
        problems = circuit_problems(application, backend, layout=self.options["initial_layout"],
                                    seeded=self.options["seed"] is not None, needs_observables=True)
        if self.options["twirling"] is not None:
            problems.append("pec does not support twirling")
        if self.options["noise_model"] == "pauli_lindblad_learned":
            problems.append("pauli_lindblad_learned is not supported yet: the IBM adapter offers a noise-learner "
                            "task, but PEC does not schedule it; use pauli_lindblad (calibration) or "
                            "local_depolarizing")
        return tuple(problems)

    def start(self, job: JobContext, context: TechniqueContext) -> None:
        """Register the noise-model task and the plan continuation."""
        plan_version = job.plan_version
        app = job.application
        mplan = measurement_plan(app.observables)
        layout = list(context.initial_layout) if context.initial_layout is not None else self.options["initial_layout"]
        cid = new_id()
        operation = partial(
            build_pec_model, app.program, mplan, parameters=dict(app.parameters), target=context.compilation_target,
            optimization_level=self.options["optimization_level"], seed_transpiler=self.options["seed"],
            initial_layout=layout, noise_model=self.options["noise_model"],
            fallback_1q_error=self.options["fallback_1q_error"], fallback_2q_error=self.options["fallback_2q_error"])
        task = self._task(job, plan_version=plan_version, task_type=PYTHON_CPU, operation=operation,
                          stage=STAGE_MODEL, continuation_id=cid,
                          expected_outputs={"model": "pec_model", "baseline": "measurement_circuits"},
                          resources=cpu_resources(self.options["process_isolation"]),
                          calibration_snapshot_ids=context.snapshot_ids)
        continuation = self._continuation(job, continuation_id=cid, plan_version=plan_version, stage=STAGE_PLAN,
                                          handler=partial(self._plan, job, cid, plan_version, context, mplan),
                                          required_task_ids=(task.task_id,))
        job.register(tasks=(task,), continuations=(continuation,))

    def recover(self, job: JobContext, continuation_id: str, reason: str) -> bool:
        """End the job as infeasible when the overhead check rejected it; otherwise no recovery."""
        if OVERHEAD_REASON in reason and job.status is JobStatus.ACTIVE:
            job.terminate(JobStatus.INFEASIBLE, reason=reason)
        return False

    def _plan(self, job: JobContext, cid: str, plan: int, context: TechniqueContext, mplan: Any,
              inputs: ContinuationInputs) -> None:
        """Check the overhead, then register sampling, baseline, and estimation work."""
        (artifacts,) = inputs.values()
        model_artifact = next(a for a in artifacts if a.output_name == "model")
        baseline = next(a for a in artifacts if a.output_name == "baseline")
        model = model_artifact.data
        limit = self.options["max_log10_gamma"]
        if limit is not None and model.log10_gamma > limit:
            raise ValueError(f"{OVERHEAD_REASON}: log10(gamma)={model.log10_gamma:.3g} > {limit}")
        num_samples, required = num_samples_for_gamma(model.gamma, self.options["precision"],
                                                      self.options["max_num_samples"])
        entropy = self.options["seed"] if self.options["seed"] is not None else int(
            np.random.SeedSequence().entropy % 2**63)
        seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(entropy).spawn(num_samples)]
        per_task = self.options["samples_per_task"]
        groups = [list(range(i, min(i + per_task, num_samples))) for i in range(0, num_samples, per_task)]
        estimate_cid = new_id()
        sample_ids = {(i, b): new_id() for i in range(num_samples) for b in range(mplan.num_bases)}
        barrier_cid = new_id()
        sampling_tasks, continuations, reservations = [], [], []
        for group in groups:
            dispatch_cid = new_id() if self.options["mode"] == "pipelined" else barrier_cid
            operation = partial(sample_pec_circuits, plan=mplan, indices=group, seeds=[seeds[i] for i in group],
                                target=context.compilation_target, layout=list(baseline.data.layout))
            sampling_tasks.append(self._task(
                job, plan_version=plan, task_type=PYTHON_CPU, operation=operation, stage=STAGE_SAMPLE,
                continuation_id=dispatch_cid, expected_outputs={"samples": "pec_samples"},
                input_refs={"model": model_artifact.artifact_id},
                resources=cpu_resources(self.options["process_isolation"]),
                configuration={**self.configuration, "sample_indices": group}))
            if self.options["mode"] == "pipelined":
                continuations.append(self._dispatch_continuation(
                    job, dispatch_cid, plan, context, (sampling_tasks[-1],), sample_ids, estimate_cid, mplan))
                reservations += [TaskReservation(task_id=sample_ids[(i, b)], creator_continuation_id=dispatch_cid)
                                 for i in group for b in range(mplan.num_bases)]
        if self.options["mode"] == "barrier":
            continuations.append(self._dispatch_continuation(job, barrier_cid, plan, context, sampling_tasks,
                                                             sample_ids, estimate_cid, mplan))
            reservations += [TaskReservation(task_id=t, creator_continuation_id=barrier_cid)
                             for t in sample_ids.values()]
        baseline_tasks = self._measurement_tasks(
            job, plan_version=plan, prepared=baseline, shots=[self.options["shots"]],
            backend_id=context.backend.backend_id, continuation_id=estimate_cid, stage=STAGE_MEASURE,
            seed=self.options["seed"], seed_keys=(10**6,), snapshot_ids=context.snapshot_ids,
            layout={"role": "baseline"})
        baseline_ids = {task.task_id: b for task, _, b in baseline_tasks}
        details = {"num_samples": num_samples, "required_num_samples": required if math.isfinite(required) else None,
                   "num_samples_capped": required > self.options["max_num_samples"], "seed_entropy": entropy}
        continuations.append(self._continuation(
            job, continuation_id=estimate_cid, plan_version=plan, stage=STAGE_ESTIMATE,
            handler=partial(self._estimate, job, estimate_cid, plan, mplan, model_artifact, sample_ids,
                            baseline_ids, details),
            required_task_ids=(*sample_ids.values(), *baseline_ids), expected_outputs={"estimate": "expectation_values"},
            requires_common_snapshot=True))
        job.stage_continuation(cid, tasks=(*sampling_tasks, *(t for t, _, _ in baseline_tasks)),
                               continuations=continuations, reservations=reservations)

    def _dispatch_continuation(self, job, cid, plan, context, tasks, sample_ids, estimate_cid, mplan):
        return self._continuation(
            job, continuation_id=cid, plan_version=plan, stage=STAGE_DISPATCH,
            handler=partial(self._dispatch, job, cid, plan, context, tuple(t.task_id for t in tasks),
                            sample_ids, estimate_cid, mplan),
            required_task_ids=tuple(t.task_id for t in tasks))

    def _dispatch(self, job: JobContext, cid: str, plan: int, context: TechniqueContext,
                  sampling_ids: Sequence[str], sample_ids: Mapping[tuple[int, int], str], estimate_cid: str,
                  mplan: Any, inputs: ContinuationInputs) -> None:
        """Create the QPU tasks of every sampled circuit whose sampling task finished."""
        tasks = []
        for task_id in sampling_ids:
            (artifact,) = inputs[task_id]
            for index, sign, _norm, prepared in artifact.data:
                tasks += [task for task, _, _ in self._measurement_tasks(
                    job, plan_version=plan, prepared=ArtifactView(artifact, prepared), shots=[self.options["shots"]],
                    backend_id=context.backend.backend_id, continuation_id=estimate_cid, stage=STAGE_MEASURE,
                    seed=self.options["seed"], seed_keys=(index,), snapshot_ids=context.snapshot_ids,
                    layout={"role": "sample", "sample_index": index, "sign": sign},
                    task_ids={(0, b): sample_ids[(index, b)] for b in range(mplan.num_bases)})]
        job.stage_continuation(cid, tasks=tasks)

    def _estimate(self, job: JobContext, cid: str, plan: int, mplan: Any, model_artifact: Artifact,
                  sample_ids: Mapping[tuple[int, int], str], baseline_ids: Mapping[str, int],
                  details: dict[str, Any], inputs: ContinuationInputs) -> None:
        """Combine ``gamma * sign * value`` over the samples and submit the estimate."""
        app = job.application
        model = model_artifact.data
        num_samples = details["num_samples"]
        terms, signs = [], []
        for i in range(num_samples):
            counts, sign = [], None
            for b in range(mplan.num_bases):
                (artifact,) = inputs[sample_ids[(i, b)]]
                counts.append(artifact.data)
                sign = job.tasks[sample_ids[(i, b)]].layout["sign"]
            signs.append(sign)
            terms.append(model.gamma * sign * np.array(estimate(app.observables, mplan, [counts]).values))
        terms = np.array(terms)
        values = terms.mean(axis=0)
        errors = terms.std(axis=0) / math.sqrt(num_samples) if num_samples > 1 else [None] * len(values)
        baseline_counts = [None] * mplan.num_bases
        for task_id, b in baseline_ids.items():
            (artifact,) = inputs[task_id]
            baseline_counts[b] = artifact.data
        raw = estimate(app.observables, mplan, [baseline_counts])
        sources = [a for tid in (*sample_ids.values(), *baseline_ids) for a in inputs[tid]]
        expected = model.gamma / math.sqrt(num_samples)
        final = Artifact(
            kind=ArtifactKind.EXPECTATION_VALUES, output_name="estimate", job_id=job.job_id, plan_version=plan,
            data=estimate_artifact_data(
                app, values, errors, raw_values=list(raw.values), raw_std_errors=list(raw.std_errors),
                gamma=model.gamma if math.isfinite(model.gamma) else None,
                log10_gamma=model.log10_gamma if math.isfinite(model.log10_gamma) else None,
                positive_samples=signs.count(1), expected_precision=expected if math.isfinite(expected) else None,
                shots=sum(sum(a.data.values()) for a in sources), num_bases=mplan.num_bases, **details),
            producer_continuation_id=cid, dependency_ids=tuple(a.artifact_id for a in sources),
            backend_id=sources[0].backend_id, configuration=self.configuration,
            calibration_snapshot_ids=tuple(dict.fromkeys(s for a in sources for s in a.calibration_snapshot_ids)),
            metadata={"mitigation": "pec", "noise_model": model.summary, "measurement_plan": mplan.describe()})
        job.stage_continuation(cid, artifacts=(final,), candidate_artifact_id=final.artifact_id)
