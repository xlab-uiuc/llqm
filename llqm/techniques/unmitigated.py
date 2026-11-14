"""Unmitigated computational-basis sampling of the submitted circuit.

This technique executes the supplied program as written, with no error
mitigation, mirroring, or replacement of its computation. Its phases are:

1. ``start`` registers a CPU task that prepares a sampling copy of the
   program for the bound backend, and the continuation for its result.
2. ``_on_prepared`` creates one QPU task that samples the prepared circuit
   on the bound backend, and the terminal continuation for its counts.
3. ``_on_sampled`` checks the counts and submits them as the job's
   candidate final artifact.

The prepared copy is compiled for the backend's target and measures every
qubit into a new classical register, named ``meas`` unless the program
already uses that name: logical qubit i lands in bit i, the (i+1)-th
character from the right of each count key. The submitted Application
program is never modified.
"""

from collections.abc import Mapping
from functools import partial
from typing import Any

from llqm.backends.base import PYTHON_CPU, QISKIT_SAMPLER, BackendCapability, BackendDescription
from llqm.common.types import JSONObject, JSONValue
from llqm.common.validation import validate_nonnegative_integer, validate_positive_integer
from llqm.core.application import Application
from llqm.core.artifact import Artifact
from llqm.core.continuation import ContinuationInputs
from llqm.core.job import JobContext
from llqm.core.task import QPUOperation
from llqm.techniques.base import Technique, TechniqueContext, new_id

__all__ = ["UnmitigatedSampling", "prepare_sampling_circuit", "measurement_register_name",
           "MEASUREMENT_REGISTER"]

MEASUREMENT_REGISTER = "meas"
STAGE_PREPARE = "prepare_sampling_circuit"
STAGE_SAMPLE = "sample"
STAGE_COLLECT = "collect_counts"


def measurement_register_name(circuit: Any) -> str:
    """Return ``meas``, or ``meas_<n>`` with the smallest free n if the circuit uses it."""
    taken = {register.name for register in (*circuit.qregs, *circuit.cregs)}
    name, n = MEASUREMENT_REGISTER, 0
    while name in taken:
        n += 1
        name = f"{MEASUREMENT_REGISTER}_{n}"
    return name


def prepare_sampling_circuit(program: Any, *, parameters: Mapping[str, Any], target: Any,
                             optimization_level: int, seed_transpiler: int | None) -> dict[str, Any]:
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
                            seed_transpiler=seed_transpiler)
    layout = (circuit.layout.final_index_layout() if circuit.layout is not None
              else list(range(program.num_qubits)))
    register = ClassicalRegister(program.num_qubits, measurement_register_name(circuit))
    circuit.add_register(register)
    circuit.measure(layout, register)
    return {"sampling_circuit": circuit}


class UnmitigatedSampling(Technique):
    """Sample the program once, unmitigated, with a fixed number of shots.

    Options: ``shots`` (positive, default 1024); ``seed`` (nonnegative or
    None), used for both transpilation and simulator sampling, and only
    accepted by backends advertising seeded sampling; and
    ``optimization_level`` (0 to 3, default 0, translation only).
    """

    name = "unmitigated"
    implementation = "llqm.unmitigated_sampling"

    def __init__(self, options: Mapping[str, JSONValue] | None = None) -> None:
        """Validate options; unknown option names are rejected."""
        options = dict(options or {})
        unknown = set(options) - {"shots", "seed", "optimization_level"}
        if unknown:
            raise ValueError(f"unknown {self.name} options: {sorted(unknown)}")
        self.shots = options.get("shots", 1024)
        self.seed = options.get("seed")
        self.optimization_level = options.get("optimization_level", 0)
        validate_positive_integer(self.shots, "shots")
        if self.seed is not None:
            validate_nonnegative_integer(self.seed, "seed")
        validate_nonnegative_integer(self.optimization_level, "optimization_level")
        if self.optimization_level > 3:
            raise ValueError("optimization_level must lie in [0, 3]")

    @property
    def configuration(self) -> JSONObject:
        """Return the options recorded as provenance."""
        return {"shots": self.shots, "seed": self.seed, "optimization_level": self.optimization_level,
                "mitigation": None}

    def planned_shots(self) -> int:
        """Return the single sampling task's shots."""
        return self.shots

    def admission_problems(self, application: Application, backend: BackendDescription) -> tuple[str, ...]:
        """Accept only unitary programs this backend can sample."""
        from qiskit.circuit import ControlFlowOp, QuantumCircuit

        program = application.program
        if not isinstance(program, QuantumCircuit):
            return ("program must be a Qiskit QuantumCircuit",)
        problems = []
        if QISKIT_SAMPLER not in backend.task_types:
            problems.append(f"backend {backend.backend_id} does not run {QISKIT_SAMPLER.interface} tasks")
        if application.observables:
            problems.append("observable estimation is not supported; submit a sampling workload")
        if program.num_qubits == 0:
            problems.append("program has no qubits")
        elif backend.num_qubits is not None and program.num_qubits > backend.num_qubits:
            problems.append(f"program needs {program.num_qubits} qubits; backend "
                            f"{backend.backend_id} has {backend.num_qubits}")
        if program.num_clbits or any(
                inst.operation.name in ("measure", "reset") or isinstance(inst.operation, ControlFlowOp)
                for inst in program.data):
            problems.append("program must be unitary without classical bits; LLQM adds "
                            "computational-basis measurements for sampling")
        names = {p.name for p in program.parameters}
        if names != set(application.parameters):
            problems.append(f"parameter values must match the program's parameters: expected "
                            f"{sorted(names)}, got {sorted(application.parameters)}")
        if self.seed is not None and not backend.has_capability(BackendCapability.SEEDED):
            problems.append(f"backend {backend.backend_id} does not support seeded sampling")
        return tuple(problems)

    def start(self, job: JobContext, context: TechniqueContext) -> None:
        """Register the preparation task and the continuation that consumes it."""
        plan = job.plan_version
        cid = new_id()
        operation = partial(
            prepare_sampling_circuit, job.application.program,
            parameters=dict(job.application.parameters), target=context.compilation_target,
            optimization_level=self.optimization_level, seed_transpiler=self.seed,
        )
        prepare = self._task(job, plan_version=plan, task_type=PYTHON_CPU, operation=operation,
                             stage=STAGE_PREPARE, continuation_id=cid,
                             expected_outputs={"sampling_circuit": "sampling_circuit"})
        continuation = self._continuation(
            job, continuation_id=cid, plan_version=plan, stage=STAGE_PREPARE,
            handler=partial(self._on_prepared, job, cid, plan, context.backend.backend_id),
            required_task_ids=(prepare.task_id,),
        )
        job.register(tasks=(prepare,), continuations=(continuation,))

    def _on_prepared(self, job: JobContext, cid: str, plan: int, backend_id: str,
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
            stage=STAGE_SAMPLE, continuation_id=sample_cid, backend_id=backend_id,
            expected_outputs={register.name: "counts" for register in circuit.cregs},
            input_refs={"circuit": artifact.artifact_id},
            layout={"final_index_layout": layout, "measurement_register": register},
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
            kind="sampling_counts", output_name="counts", data=dict(counts), job_id=job.job_id,
            plan_version=plan, producer_continuation_id=cid, dependency_ids=(source.artifact_id,),
            backend_id=source.backend_id, layout=source.layout, configuration=self.configuration,
            calibration_snapshot_ids=source.calibration_snapshot_ids,
            metadata={"shots": total, "num_bits": num_bits, "mitigation": None,
                      "bit_order": "rightmost character is logical qubit 0"},
        )
        job.stage_continuation(cid, artifacts=(final,), candidate_artifact_id=final.artifact_id)
