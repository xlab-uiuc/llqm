"""Unmitigated execution of the submitted circuit: sampling or observable estimation.

This technique executes the supplied program as written, with no error
mitigation, mirroring, or replacement of its computation.

Sampling (an application without observables):

1. ``start`` registers a CPU task that prepares a sampling copy of the
   program for the bound backend, and the continuation for its result.
2. ``_on_prepared`` creates one QPU task that samples the prepared circuit
   on the bound backend, and the terminal continuation for its counts.
3. ``_on_sampled`` checks the counts and submits them as the job's
   candidate final artifact.

The prepared copy is compiled for the backend's target and measures every
qubit into a new classical register, named ``meas`` unless the program
already uses that name: logical qubit i lands in bit i, the (i+1)-th
character from the right of each count key.

Estimation (an application with observables):

1. ``start`` groups the observables' terms into measurement bases and
   registers a CPU task that compiles the program and builds one measured
   circuit per (twirl randomization, basis).
2. ``_on_measurement_prepared`` creates one QPU task per measured circuit,
   each sampled with ``shots`` shots (split across randomizations when
   twirling), and one estimation continuation over all of them.
3. ``_on_measured`` estimates every observable with its standard error and
   submits the estimate as the candidate.

The submitted Application program is never modified.
"""

from collections.abc import Mapping
from functools import partial
from typing import Any

from llqm.backends.base import PYTHON_CPU, QISKIT_SAMPLER, BackendDescription
from llqm.common.types import JSONObject, JSONValue
from llqm.core.application import Application
from llqm.core.artifact import Artifact, ArtifactKind
from llqm.core.continuation import ContinuationInputs
from llqm.core.job import JobContext
from llqm.core.task import QPUOperation
from llqm.techniques.base import (
    COMMON_OPTIONS,
    Technique,
    TechniqueContext,
    circuit_problems,
    cpu_resources,
    new_id,
    parse_common_options,
)
from llqm.techniques.estimation import (
    estimate,
    measurement_plan,
    prepare_measured_circuits,
    split_shots,
)

__all__ = ["UnmitigatedSampling", "prepare_sampling_circuit", "measurement_register_name",
           "MEASUREMENT_REGISTER", "estimate_artifact_data"]

MEASUREMENT_REGISTER = "meas"
STAGE_PREPARE = "prepare_sampling_circuit"
STAGE_SAMPLE = "sample"
STAGE_COLLECT = "collect_counts"
STAGE_PREPARE_MEASUREMENTS = "prepare_measurement_circuits"
STAGE_MEASURE = "measure_basis"
STAGE_ESTIMATE = "estimate_observables"


def measurement_register_name(circuit: Any) -> str:
    """Return ``meas``, or ``meas_<n>`` with the smallest free n if the circuit uses it."""
    taken = {register.name for register in (*circuit.qregs, *circuit.cregs)}
    name, n = MEASUREMENT_REGISTER, 0
    while name in taken:
        n += 1
        name = f"{MEASUREMENT_REGISTER}_{n}"
    return name


def prepare_sampling_circuit(program: Any, *, parameters: Mapping[str, Any], target: Any,
                             optimization_level: int, seed_transpiler: int | None,
                             initial_layout: list[int] | None = None) -> dict[str, Any]:
    """Return a measured copy of ``program`` compiled for ``target``.

    Parameters are bound by name. When ``target`` is None the copy is not
    compiled. Each logical qubit is measured from the physical qubit that
    holds it at the end of the compiled circuit, into the same bit index of
    a new last classical register (see ``measurement_register_name``).
    ``program`` is left unchanged.
    """
    from qiskit import ClassicalRegister, transpile

    circuit = program.copy()
    if circuit.parameters:
        circuit = circuit.assign_parameters({p: parameters[p.name] for p in circuit.parameters})
    if target is not None:
        circuit = transpile(circuit, target=target, optimization_level=optimization_level,
                            seed_transpiler=seed_transpiler, initial_layout=initial_layout)
    layout = (circuit.layout.final_index_layout() if circuit.layout is not None
              else list(range(program.num_qubits)))
    register = ClassicalRegister(program.num_qubits, measurement_register_name(circuit))
    circuit.add_register(register)
    circuit.measure(layout[:program.num_qubits], register)
    return {"sampling_circuit": circuit}


def estimate_artifact_data(application: Application, values, std_errors, **details: Any) -> dict[str, Any]:
    """Return the payload of an ``expectation_values`` artifact.

    ``values`` and ``std_errors`` follow the application's observables;
    ``details`` adds JSON evidence (shots, bases, coverage).
    """
    return {"values": [float(v) for v in values],
            "std_errors": [None if e is None else float(e) for e in std_errors],
            "observables": [str(op) for op in application.observables], **details}


class UnmitigatedSampling(Technique):
    """Execute the program once, unmitigated, with a fixed number of shots per circuit.

    Options are the common circuit options (see
    ``techniques.base.parse_common_options``): ``shots`` (default 1024) per
    measured circuit, ``seed``, ``optimization_level`` (default 0,
    translation only), ``initial_layout``, and ``twirling`` (estimation
    only). A seed is accepted only by backends advertising seeded sampling.
    """

    name = "unmitigated"
    implementation = "llqm.unmitigated_sampling"

    def __init__(self, options: Mapping[str, JSONValue] | None = None) -> None:
        """Validate options; unknown option names are rejected."""
        self.options = parse_common_options(self.name, dict(options or {}), COMMON_OPTIONS)
        self.shots = self.options["shots"]
        self.seed = self.options["seed"]
        self.optimization_level = self.options["optimization_level"]

    @property
    def configuration(self) -> JSONObject:
        """Return the options recorded as provenance."""
        return {**self.options, "mitigation": None}

    def planned_shots(self, application: Application) -> int:
        """Return the shots of every measured circuit: one circuit, or one per basis."""
        if not application.observables:
            return self.shots
        return self.shots * measurement_plan(application.observables).num_bases

    def admission_problems(self, application: Application, backend: BackendDescription) -> tuple[str, ...]:
        """Accept only unitary programs this backend can sample."""
        problems = circuit_problems(application, backend, layout=self.options["initial_layout"],
                                    seeded=self.seed is not None, needs_observables=False)
        if self.options["twirling"] is not None and not application.observables:
            problems.append("twirling applies to observable estimation; this application samples")
        return tuple(problems)

    def start(self, job: JobContext, context: TechniqueContext) -> None:
        """Register the preparation task and the continuation that consumes it."""
        if job.application.observables:
            self._start_estimation(job, context)
            return
        plan = job.plan_version
        cid = new_id()
        operation = partial(
            prepare_sampling_circuit, job.application.program,
            parameters=dict(job.application.parameters), target=context.compilation_target,
            optimization_level=self.optimization_level, seed_transpiler=self.seed,
            initial_layout=self._layout(context),
        )
        prepare = self._task(job, plan_version=plan, task_type=PYTHON_CPU, operation=operation,
                             stage=STAGE_PREPARE, continuation_id=cid,
                             expected_outputs={"sampling_circuit": "sampling_circuit"},
                             calibration_snapshot_ids=context.snapshot_ids,
                             resources=cpu_resources(self.options["process_isolation"]))
        continuation = self._continuation(
            job, continuation_id=cid, plan_version=plan, stage=STAGE_PREPARE,
            handler=partial(self._on_prepared, job, cid, plan, context),
            required_task_ids=(prepare.task_id,),
        )
        job.register(tasks=(prepare,), continuations=(continuation,))

    def _layout(self, context: TechniqueContext) -> list[int] | None:
        """Return the decided layout, else the option's."""
        if context.initial_layout is not None:
            return list(context.initial_layout)
        return self.options["initial_layout"]

    def _on_prepared(self, job: JobContext, cid: str, plan: int, context: TechniqueContext,
                     inputs: ContinuationInputs) -> None:
        """Stage the QPU sampling task and the terminal continuation."""
        (artifact,), = inputs.values()
        circuit = artifact.data
        # The preparation added the measurement register last.
        register = circuit.cregs[-1].name
        program = job.application.program
        layout = (circuit.layout.final_index_layout() if circuit.layout is not None
                  else list(range(program.num_qubits)))
        sample_cid = new_id()
        options = {} if self.seed is None else {"seed_simulator": self.seed}
        task = self._task(
            job, plan_version=plan, task_type=QISKIT_SAMPLER,
            operation=QPUOperation(circuit=circuit, shots=self.shots, options=options),
            stage=STAGE_SAMPLE, continuation_id=sample_cid, backend_id=context.backend.backend_id,
            expected_outputs={register.name: "counts" for register in circuit.cregs},
            input_refs={"circuit": artifact.artifact_id},
            layout={"final_index_layout": layout[:program.num_qubits], "measurement_register": register},
            calibration_snapshot_ids=context.snapshot_ids,
        )
        terminal = self._continuation(
            job, continuation_id=sample_cid, plan_version=plan, stage=STAGE_COLLECT,
            handler=partial(self._on_sampled, job, sample_cid, plan, task.task_id, register,
                            program.num_qubits),
            required_task_ids=(task.task_id,), expected_outputs={"counts": "sampling_counts"},
        )
        job.stage_continuation(cid, tasks=(task,), continuations=(terminal,))

    def _on_sampled(self, job: JobContext, cid: str, plan: int, task_id: str, register: str,
                    num_bits: int, inputs: ContinuationInputs) -> None:
        """Check the sampled counts and submit them as the candidate result."""
        source = next(a for a in inputs[task_id] if a.output_name == register)
        counts = source.data
        total = sum(counts.values())
        if total != self.shots:
            raise ValueError(f"counts sum to {total}, expected {self.shots} shots")
        if any(len(key) != num_bits or set(key) - {"0", "1"} for key in counts):
            raise ValueError(f"count keys must be {num_bits}-bit bitstrings")
        final = Artifact(
            kind=ArtifactKind.SAMPLING_COUNTS, output_name="counts", data=dict(counts), job_id=job.job_id,
            plan_version=plan, producer_continuation_id=cid, dependency_ids=(source.artifact_id,),
            backend_id=source.backend_id, layout=source.layout, configuration=self.configuration,
            calibration_snapshot_ids=source.calibration_snapshot_ids,
            metadata={"shots": total, "num_bits": num_bits, "mitigation": None,
                      "bit_order": "rightmost character is logical qubit 0"},
        )
        job.stage_continuation(cid, artifacts=(final,), candidate_artifact_id=final.artifact_id)

    # -- Observable estimation --

    def _start_estimation(self, job: JobContext, context: TechniqueContext) -> None:
        """Register the CPU task building the measured circuits, and its continuation."""
        plan_version = job.plan_version
        app = job.application
        mplan = measurement_plan(app.observables)
        cid = new_id()
        operation = partial(
            prepare_measured_circuits, app.program, mplan, parameters=dict(app.parameters),
            target=context.compilation_target, optimization_level=self.optimization_level,
            seed_transpiler=self.seed, initial_layout=self._layout(context), twirling=self.options["twirling"])
        prepare = self._task(job, plan_version=plan_version, task_type=PYTHON_CPU, operation=operation,
                             stage=STAGE_PREPARE_MEASUREMENTS, continuation_id=cid,
                             expected_outputs={"prepared": "measurement_circuits"},
                             calibration_snapshot_ids=context.snapshot_ids,
                             resources=cpu_resources(self.options["process_isolation"]))
        continuation = self._continuation(
            job, continuation_id=cid, plan_version=plan_version, stage=STAGE_PREPARE_MEASUREMENTS,
            handler=partial(self._on_measurement_prepared, job, cid, plan_version, context),
            required_task_ids=(prepare.task_id,))
        job.register(tasks=(prepare,), continuations=(continuation,))

    def _on_measurement_prepared(self, job: JobContext, cid: str, plan: int, context: TechniqueContext,
                                 inputs: ContinuationInputs) -> None:
        """Stage one QPU task per measured circuit and the estimation fan-in."""
        (prepared,), = inputs.values()
        circuits = prepared.data.circuits
        shots = split_shots(self.shots, len(circuits)) if len(circuits) > 1 else [self.shots]
        estimate_cid = new_id()
        tasks = self._measurement_tasks(
            job, plan_version=plan, prepared=prepared, shots=shots, backend_id=context.backend.backend_id,
            continuation_id=estimate_cid, stage=STAGE_MEASURE, seed=self.seed,
            snapshot_ids=context.snapshot_ids)
        indices = {task.task_id: (r, b) for task, r, b in tasks}
        estimation = self._continuation(
            job, continuation_id=estimate_cid, plan_version=plan, stage=STAGE_ESTIMATE,
            handler=partial(self._on_measured, job, estimate_cid, plan, prepared, indices),
            required_task_ids=tuple(indices), expected_outputs={"estimate": "expectation_values"},
            requires_common_snapshot=True)
        job.stage_continuation(cid, tasks=tuple(task for task, _, _ in tasks), continuations=(estimation,))

    def _on_measured(self, job: JobContext, cid: str, plan: int, prepared: Artifact,
                     indices: Mapping[str, tuple[int, int]], inputs: ContinuationInputs) -> None:
        """Estimate the observables from every basis and submit the estimate."""
        data = prepared.data
        counts = self._counts_matrix(inputs, indices, len(data.circuits), data.plan.num_bases)
        result = estimate(job.application.observables, data.plan, counts)
        sources = [a for tid in indices for a in inputs[tid]]
        snapshots = tuple(dict.fromkeys(s for a in sources for s in a.calibration_snapshot_ids))
        final = Artifact(
            kind=ArtifactKind.EXPECTATION_VALUES, output_name="estimate", job_id=job.job_id, plan_version=plan,
            data=estimate_artifact_data(job.application, result.values, result.std_errors, shots=result.shots,
                                        num_bases=data.plan.num_bases, num_randomizations=len(data.circuits),
                                        uncovered_one_norm=list(result.uncovered_one_norm)),
            producer_continuation_id=cid, dependency_ids=tuple(a.artifact_id for a in sources),
            backend_id=sources[0].backend_id, layout=data.description, configuration=self.configuration,
            calibration_snapshot_ids=snapshots, metadata={"mitigation": None, "measurement_plan": data.plan.describe()})
        job.stage_continuation(cid, artifacts=(final,), candidate_artifact_id=final.artifact_id)
