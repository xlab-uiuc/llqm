"""Provider-managed mitigation through the IBM Runtime Estimator.

The provider performs the mitigation (TREX readout mitigation, ZNE, or PEC
with a server-learned noise model) inside one Runtime job, so LLQM sees one
QPU task and cannot observe the circuits, shots, or classical work the
provider adds. The technique keeps this distinct from the LLQM-decomposed
ZNE and PEC: its identity is ``ibm_estimator`` and its implementation
``ibm.runtime.estimator``, and the reported value, standard error, and
provider metadata are recorded as returned.

Phases: a CPU task compiles the program for the backend and lays the
observables out on the compiled circuit; its continuation creates the one
estimator QPU task; the terminal continuation records the provider's
estimate as the candidate. A shot budget cannot be enforced because the
provider's added shots are not reported, so it is rejected.
"""

from collections.abc import Mapping
from functools import partial
from typing import Any

from llqm.backends.base import PYTHON_CPU, BackendDescription
from llqm.common.types import JSONObject, JSONValue
from llqm.core.application import Application
from llqm.core.artifact import Artifact, ArtifactKind
from llqm.core.continuation import ContinuationInputs
from llqm.core.job import JobContext
from llqm.core.task import QPUOperation
from llqm.techniques.base import (
    Technique,
    TechniqueContext,
    circuit_problems,
    cpu_resources,
    new_id,
    parse_common_options,
)
from llqm.techniques.unmitigated import estimate_artifact_data

__all__ = ["ProviderEstimator", "estimator_options", "compile_for_estimator"]

MITIGATIONS = ("none", "trex", "zne", "pec")


def estimator_options(mitigation: str, *, zne: Mapping[str, Any] | None = None,
                      pec: Mapping[str, Any] | None = None, measure_mitigation: bool = False) -> dict[str, Any]:
    """Return Runtime EstimatorV2 options for a provider mitigation.

    ``trex`` is resilience level 1 (twirled readout error extinction), as
    the legacy runs used. ``zne`` sets ``zne_mitigation`` with the given
    ``noise_factors`` and ``extrapolator``; ``pec`` sets ``pec_mitigation``
    with ``max_overhead`` and optional ``noise_gain``. ``measure_mitigation``
    adds TREX to ZNE or PEC.
    """
    if mitigation == "none":
        return {"resilience_level": 0}
    if mitigation == "trex":
        return {"resilience_level": 1}
    resilience: dict[str, Any] = {"measure_mitigation": measure_mitigation}
    if mitigation == "zne":
        settings = dict(zne or {})
        unknown = set(settings) - {"noise_factors", "extrapolator"}
        if unknown:
            raise ValueError(f"unknown zne settings: {sorted(unknown)}")
        resilience.update(zne_mitigation=True, zne={k: (list(v) if isinstance(v, (list, tuple)) else v)
                                                    for k, v in settings.items()})
    elif mitigation == "pec":
        settings = dict(pec or {})
        unknown = set(settings) - {"max_overhead", "noise_gain"}
        if unknown:
            raise ValueError(f"unknown pec settings: {sorted(unknown)}")
        resilience.update(pec_mitigation=True, pec=settings)
    else:
        raise ValueError(f"mitigation must be one of {MITIGATIONS}")
    return {"resilience_level": 0, "resilience": resilience}


def compile_for_estimator(program: Any, observables: Any, *, parameters: Mapping[str, Any], target: Any,
                          optimization_level: int, seed_transpiler: int | None,
                          initial_layout: list[int] | None) -> dict[str, Any]:
    """Compile the program and lay the observables out on the compiled circuit."""
    from qiskit import transpile

    circuit = program.copy()
    if circuit.parameters:
        circuit = circuit.assign_parameters({p: parameters[p.name] for p in circuit.parameters})
    compiled = transpile(circuit, target=target, optimization_level=optimization_level,
                         seed_transpiler=seed_transpiler, initial_layout=initial_layout)
    laid_out = [op.apply_layout(compiled.layout, num_qubits=compiled.num_qubits) if compiled.layout else op
                for op in observables]
    return {"isa": {"circuit": compiled, "observables": laid_out}}


class ProviderEstimator(Technique):
    """Run the program through the provider Estimator with provider-managed mitigation.

    Options: ``shots`` (the Estimator's default shots per basis),
    ``optimization_level``, ``initial_layout``, ``mitigation``
    (``none``, ``trex``, ``zne``, ``pec``), ``zne`` (``noise_factors``,
    ``extrapolator``), ``pec`` (``max_overhead``, ``noise_gain``), and
    ``measure_mitigation`` (TREX with ZNE or PEC).
    """

    name = "ibm_estimator"
    implementation = "ibm.runtime.estimator"

    def __init__(self, options: Mapping[str, JSONValue] | None = None) -> None:
        """Validate options; unknown option names are rejected."""
        options = dict(options or {})
        own = {"mitigation": "none", "zne": None, "pec": None, "measure_mitigation": False}
        specific = {key: options.pop(key, default) for key, default in own.items()}
        self.options = {**parse_common_options(self.name, options, ("shots", "optimization_level",
                                                                     "initial_layout", "process_isolation")),
                        **specific}
        self.provider_options = estimator_options(specific["mitigation"], zne=specific["zne"], pec=specific["pec"],
                                                  measure_mitigation=specific["measure_mitigation"])

    @property
    def configuration(self) -> JSONObject:
        """Return the options and the provider options sent."""
        return {**self.options, "provider_options": self.provider_options, "mitigation_owner": "provider"}

    def admission_problems(self, application: Application, backend: BackendDescription) -> tuple[str, ...]:
        """Require a backend with provider resilience; reject unenforceable shot budgets."""
        from llqm.backends.ibm.ibm import PROVIDER_RESILIENCE, QISKIT_ESTIMATOR

        problems = circuit_problems(application, backend, layout=self.options["initial_layout"], seeded=False,
                                    needs_observables=True)
        problems = [p for p in problems if "qiskit.sampler" not in p]
        if QISKIT_ESTIMATOR not in backend.task_types or not backend.has_capability(PROVIDER_RESILIENCE):
            problems.append(f"backend {backend.backend_id} offers no provider-managed mitigation "
                            "(a simulator is never substituted for hardware)")
        if application.constraints.shot_budget is not None:
            problems.append("shot_budget cannot be enforced for provider-managed mitigation: "
                            "the provider does not report the shots it adds")
        return tuple(problems)

    def start(self, job: JobContext, context: TechniqueContext) -> None:
        """Register the compilation task and its continuation."""
        plan = job.plan_version
        app = job.application
        layout = list(context.initial_layout) if context.initial_layout is not None else self.options["initial_layout"]
        cid = new_id()
        operation = partial(compile_for_estimator, app.program, app.observables, parameters=dict(app.parameters),
                            target=context.compilation_target, optimization_level=self.options["optimization_level"],
                            seed_transpiler=None, initial_layout=layout)
        task = self._task(job, plan_version=plan, task_type=PYTHON_CPU, operation=operation, stage="provider_compile",
                          continuation_id=cid, expected_outputs={"isa": "isa_problem"},
                          calibration_snapshot_ids=context.snapshot_ids,
                          resources=cpu_resources(self.options["process_isolation"]))
        job.register(tasks=(task,), continuations=(self._continuation(
            job, continuation_id=cid, plan_version=plan, stage="provider_compile",
            handler=partial(self._on_compiled, job, cid, plan, context), required_task_ids=(task.task_id,)),))

    def _on_compiled(self, job: JobContext, cid: str, plan: int, context: TechniqueContext,
                     inputs: ContinuationInputs) -> None:
        """Create the single estimator QPU task and the terminal continuation."""
        from llqm.backends.ibm.ibm import QISKIT_ESTIMATOR

        (artifact,), = inputs.values()
        terminal = new_id()
        task = self._task(
            job, plan_version=plan, task_type=QISKIT_ESTIMATOR, stage="provider_estimate", continuation_id=terminal,
            operation=QPUOperation(circuit=artifact.data["circuit"], observables=artifact.data["observables"],
                                   shots=self.options["shots"], options=self.provider_options),
            backend_id=context.backend.backend_id, expected_outputs={"estimate": "provider_estimate"},
            input_refs={"isa": artifact.artifact_id}, calibration_snapshot_ids=context.snapshot_ids)
        job.stage_continuation(cid, tasks=(task,), continuations=(self._continuation(
            job, continuation_id=terminal, plan_version=plan, stage="provider_collect",
            handler=partial(self._on_estimated, job, terminal, plan, task.task_id),
            required_task_ids=(task.task_id,), expected_outputs={"estimate": "expectation_values"}),))

    def _on_estimated(self, job: JobContext, cid: str, plan: int, task_id: str, inputs: ContinuationInputs) -> None:
        """Record the provider's estimate as the candidate."""
        (source,) = inputs[task_id]
        estimate = source.data
        raw = None
        factors = (self.provider_options.get("resilience", {}).get("zne", {}) or {}).get("noise_factors")
        if "evs_noise_factors" in estimate and factors and 1 in factors:
            index = list(factors).index(1)
            raw = [row[index] if isinstance(row, list) else row for row in estimate["evs_noise_factors"]]
        final = Artifact(
            kind=ArtifactKind.EXPECTATION_VALUES, output_name="estimate", job_id=job.job_id, plan_version=plan,
            data=estimate_artifact_data(job.application, estimate["values"], estimate["std_errors"], raw_values=raw,
                                        provider_metadata=estimate.get("provider_metadata", {}),
                                        evs_noise_factors=estimate.get("evs_noise_factors"),
                                        mitigation_owner="provider", mitigation=self.options["mitigation"]),
            producer_continuation_id=cid, dependency_ids=(source.artifact_id,), backend_id=source.backend_id,
            configuration=self.configuration, calibration_snapshot_ids=source.calibration_snapshot_ids,
            metadata={"mitigation": self.options["mitigation"], "mitigation_owner": "provider"})
        job.stage_continuation(cid, artifacts=(final,), candidate_artifact_id=final.artifact_id)
