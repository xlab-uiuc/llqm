"""The technique interface; phases remain internal to each technique.

A technique owns its pipeline. Starting it registers the first tasks and
continuations with the job; each continuation handler then runs a later
phase, which stages further work or the final result with
``JobContext.stage_continuation``. The Preprocessor selects and starts a
technique, the Post-processor invokes handlers, and neither interprets
phases. One instance serves one job, so options are bound per request.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar
from uuid import uuid4

from llqm.backends.base import BackendDescription
from llqm.common.types import JSONObject
from llqm.core.application import Application
from llqm.core.artifact import Artifact
from llqm.core.continuation import Continuation, ContinuationHandler, ContinuationInputs
from llqm.core.job import JobContext
from llqm.core.task import QPUOperation, ResourceRequirements, Task, TaskType

__all__ = ["Technique", "TechniqueContext", "ArtifactView", "new_id"]


def new_id() -> str:
    """Allocate a task or continuation ID before its record exists.

    Handlers are bound to their continuation ID, so the ID is chosen before
    the Continuation is constructed.
    """
    return str(uuid4())


@dataclass(frozen=True, slots=True, eq=False)
class ArtifactView:
    """One part of an artifact's payload, presented as an input with that artifact's ID.

    Used when an artifact holds several prepared-circuit sets (for example,
    one per PEC sample or PNA tier); tasks built from a part still name the
    whole artifact as their input.
    """

    artifact: Artifact
    data: Any

    @property
    def artifact_id(self) -> str:
        return self.artifact.artifact_id


@dataclass(frozen=True, slots=True, kw_only=True)
class TechniqueContext:
    """Decisions the Preprocessor hands to a technique when starting it.

    ``backend`` is the quantum backend selected for the job; QPU tasks bind
    to its ID. ``compilation_target`` is the SDK object that backend's
    adapter compiles circuits for, or None; it is kept by reference.
    ``calibration_snapshot_id`` names the backend calibration registered
    with the job that the technique plans against, or None when the backend
    reports no calibration. ``initial_layout`` is a layout chosen by a
    decision task, which takes precedence over a technique option.
    """

    backend: BackendDescription
    compilation_target: Any = field(default=None, repr=False)
    calibration_snapshot_id: str | None = None
    initial_layout: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backend, BackendDescription):
            raise TypeError("backend must be a BackendDescription")
        if self.initial_layout is not None:
            object.__setattr__(self, "initial_layout", tuple(self.initial_layout))

    @property
    def snapshot_ids(self) -> tuple[str, ...]:
        """Return the planned calibration snapshot IDs for new tasks."""
        return () if self.calibration_snapshot_id is None else (self.calibration_snapshot_id,)


class Technique(ABC):
    """A pipeline that turns an application into tasks, continuations, and a result.

    ``name`` is the registry key users select; ``implementation``
    distinguishes implementations of the same technique for profiling.
    ``configuration`` is the JSON description recorded on every task and
    continuation the technique creates.
    """

    name: ClassVar[str]
    implementation: ClassVar[str]

    @property
    @abstractmethod
    def configuration(self) -> JSONObject:
        """Return the technique options as JSON for provenance."""

    def planned_shots(self, application: Application) -> int | None:
        """Return an upper bound on the shots the pipeline will request, or None.

        Admission compares this with the shot budget; an unknown total
        cannot be admitted under a shot budget.
        """
        return None

    def admission_problems(self, application: Application, backend: BackendDescription) -> tuple[str, ...]:
        """Return reasons this technique cannot run the application on ``backend``."""
        return ()

    @abstractmethod
    def start(self, job: JobContext, context: TechniqueContext) -> None:
        """Run the first phase: register initial tasks and continuations with ``job``."""

    def recover(self, job: JobContext, continuation_id: str, reason: str) -> bool:
        """Handle a blocked continuation; return True if replacement work was registered.

        The default selects no recovery, so the Preprocessor ends the job.
        """
        return False

    def _task(self, job: JobContext, *, plan_version: int, task_type: TaskType, operation: Any,
              stage: str, continuation_id: str, expected_outputs: dict[str, str], **fields: Any) -> Task:
        """Construct a task carrying this job's identity and technique provenance.

        ``configuration`` defaults to the technique's; a phase may record a
        more specific one (for example, a ZNE scale factor).
        """
        fields.setdefault("configuration", self.configuration)
        return Task(
            job_id=job.job_id, application_id=job.application.application_id,
            plan_version=plan_version, task_type=task_type, operation=operation, stage=stage,
            continuation_id=continuation_id, expected_outputs=expected_outputs,
            technique=self.name, implementation=self.implementation, **fields,
        )

    def _measurement_tasks(self, job: JobContext, *, plan_version: int, prepared: Artifact,
                           shots: Sequence[int], backend_id: str, continuation_id: str, stage: str,
                           seed: int | None, seed_keys: Sequence[int] = (),
                           snapshot_ids: Sequence[str] = (), layout: JSONObject | None = None,
                           configuration: JSONObject | None = None,
                           task_ids: Mapping[tuple[int, int], str] | None = None) -> list[tuple[Task, int, int]]:
        """Return a QPU sampling task for each measured circuit of a prepared artifact.

        ``prepared.data`` is an ``estimation.PreparedCircuits``; randomization
        r is sampled with ``shots[r]`` shots in every basis. Each task is
        returned with its (randomization, basis) indices and records them,
        with the basis label, in its layout description. Simulator seeds are
        derived from ``seed``, ``seed_keys``, and the indices. ``task_ids``
        supplies preallocated IDs (for reserved tasks) by (randomization, basis).
        """
        from llqm.backends.base import QISKIT_SAMPLER
        from llqm.techniques.estimation import derive_seed

        circuits = prepared.data.circuits
        if len(shots) != len(circuits):
            raise ValueError("shots must give one count per randomization")
        tasks = []
        for r, row in enumerate(circuits):
            for b, circuit in enumerate(row):
                task_seed = derive_seed(seed, *seed_keys, r, b)
                options = {} if task_seed is None else {"seed_simulator": task_seed}
                description = {**(layout or {}), "final_layout": list(prepared.data.layout),
                               "basis": prepared.data.plan.bases[b], "randomization": r, "basis_index": b}
                extra = {} if configuration is None else {"configuration": configuration}
                if task_ids is not None:
                    extra["task_id"] = task_ids[(r, b)]
                task = self._task(
                    job, plan_version=plan_version, task_type=QISKIT_SAMPLER,
                    operation=QPUOperation(circuit=circuit, shots=shots[r], options=options), stage=stage,
                    continuation_id=continuation_id, backend_id=backend_id,
                    expected_outputs={reg.name: "counts" for reg in circuit.cregs},
                    input_refs={"prepared": prepared.artifact_id}, layout=description,
                    calibration_snapshot_ids=tuple(snapshot_ids), **extra)
                tasks.append((task, r, b))
        return tasks

    @staticmethod
    def _counts_matrix(inputs: ContinuationInputs, indices: Mapping[str, tuple[int, int]],
                       num_randomizations: int, num_bases: int) -> list[list[dict[str, int]]]:
        """Arrange the counts of measurement tasks as ``[randomization][basis]``.

        Each measurement task reports one register, so its single counts
        artifact is used.
        """
        matrix = [[None] * num_bases for _ in range(num_randomizations)]
        for task_id, (r, b) in indices.items():
            (artifact,) = (a for a in inputs[task_id] if a.kind == "counts")
            matrix[r][b] = artifact.data
        if any(c is None for row in matrix for c in row):
            raise ValueError("missing measurement counts")
        return matrix

    def _continuation(self, job: JobContext, *, continuation_id: str, plan_version: int,
                      handler: ContinuationHandler, required_task_ids: tuple[str, ...], stage: str,
                      expected_outputs: dict[str, str] | None = None,
                      requires_common_snapshot: bool = False,
                      supersedes_continuation_id: str | None = None) -> Continuation:
        """Construct a continuation carrying this job's identity and technique provenance.

        ``supersedes_continuation_id`` names the continuation a recovery
        replacement takes over; register such a replacement with
        ``JobContext.supersede``.
        """
        return Continuation(
            continuation_id=continuation_id, job_id=job.job_id, plan_version=plan_version,
            handler=handler, required_task_ids=required_task_ids,
            requires_common_snapshot=requires_common_snapshot, stage=stage,
            expected_outputs=expected_outputs or {}, technique=self.name,
            implementation=self.implementation, supersedes_continuation_id=supersedes_continuation_id,
        )


COMMON_OPTIONS = ("shots", "seed", "optimization_level", "initial_layout", "twirling", "process_isolation")


def cpu_resources(isolated: bool) -> ResourceRequirements:
    """Return requirements routing CPU tasks to process isolation when requested."""
    from llqm.backends.process import PROCESS_ISOLATED

    return ResourceRequirements(capabilities=(PROCESS_ISOLATED,) if isolated else ())


def parse_common_options(technique: str, options: Mapping[str, Any], allowed: Sequence[str]) -> dict[str, Any]:
    """Validate options shared by the circuit-executing techniques.

    ``shots`` is positive (default 1024): shots per measured circuit, split
    across twirled randomizations when twirling is enabled. ``seed`` is a
    nonnegative integer or None and seeds transpilation, twirling, and
    simulator sampling. ``optimization_level`` lies in [0, 3] (default 0).
    ``initial_layout`` lists one distinct physical qubit per program qubit.
    ``twirling`` is None or ``{"num_twirls", "strategy", "seed"}``.
    ``process_isolation`` routes CPU tasks to a ``process.isolated``
    backend, where their CPU time is attributable (default False). Option
    names outside ``allowed`` are rejected. Return the options with defaults.
    """
    from llqm.common.validation import validate_nonnegative_integer, validate_positive_integer
    from llqm.techniques.twirling import TWIRLING_STRATEGIES

    unknown = set(options) - set(allowed)
    if unknown:
        raise ValueError(f"unknown {technique} options: {sorted(unknown)}")
    parsed = dict(options)
    parsed.setdefault("shots", 1024)
    parsed.setdefault("seed", None)
    parsed.setdefault("optimization_level", 0)
    parsed.setdefault("initial_layout", None)
    parsed.setdefault("twirling", None)
    parsed.setdefault("process_isolation", False)
    if not isinstance(parsed["process_isolation"], bool):
        raise TypeError("process_isolation must be a bool")
    validate_positive_integer(parsed["shots"], "shots")
    if parsed["seed"] is not None:
        validate_nonnegative_integer(parsed["seed"], "seed")
    validate_nonnegative_integer(parsed["optimization_level"], "optimization_level")
    if parsed["optimization_level"] > 3:
        raise ValueError("optimization_level must lie in [0, 3]")
    layout = parsed["initial_layout"]
    if layout is not None:
        if not isinstance(layout, (list, tuple)) or not layout:
            raise TypeError("initial_layout must be a nonempty list of physical qubits")
        for qubit in layout:
            validate_nonnegative_integer(qubit, "initial_layout entry")
        if len(set(layout)) != len(layout):
            raise ValueError("initial_layout must not repeat a physical qubit")
        parsed["initial_layout"] = list(layout)
    twirling = parsed["twirling"]
    if twirling is not None:
        if not isinstance(twirling, Mapping):
            raise TypeError("twirling must be a mapping")
        extra = set(twirling) - {"num_twirls", "strategy", "seed"}
        if extra:
            raise ValueError(f"unknown twirling options: {sorted(extra)}")
        validate_positive_integer(twirling.get("num_twirls"), "twirling.num_twirls")
        if twirling.get("strategy", "active") not in TWIRLING_STRATEGIES:
            raise ValueError(f"twirling.strategy must be one of {TWIRLING_STRATEGIES}")
        if twirling.get("seed") is not None:
            validate_nonnegative_integer(twirling["seed"], "twirling.seed")
        parsed["twirling"] = {"num_twirls": twirling["num_twirls"],
                              "strategy": twirling.get("strategy", "active"),
                              "seed": twirling.get("seed", parsed["seed"])}
        if parsed["shots"] < twirling["num_twirls"]:
            raise ValueError("shots must be at least twirling.num_twirls")
    return parsed


def circuit_problems(application: Application, backend: BackendDescription, *, layout: Sequence[int] | None,
                     seeded: bool, needs_observables: bool) -> list[str]:
    """Return admission problems shared by the circuit-executing techniques."""
    from qiskit.circuit import ControlFlowOp, QuantumCircuit

    from llqm.backends.base import QISKIT_SAMPLER, BackendCapability

    program = application.program
    if not isinstance(program, QuantumCircuit):
        return ["program must be a Qiskit QuantumCircuit"]
    problems = []
    if QISKIT_SAMPLER not in backend.task_types:
        problems.append(f"backend {backend.backend_id} does not run {QISKIT_SAMPLER.interface} tasks")
    if needs_observables and not application.observables:
        problems.append("this technique estimates observables; submit at least one observable")
    if program.num_qubits == 0:
        problems.append("program has no qubits")
    elif backend.num_qubits is not None and program.num_qubits > backend.num_qubits:
        problems.append(f"program needs {program.num_qubits} qubits; backend "
                        f"{backend.backend_id} has {backend.num_qubits}")
    if program.num_clbits or any(
            inst.operation.name in ("measure", "reset") or isinstance(inst.operation, ControlFlowOp)
            for inst in program.data):
        problems.append("program must be unitary without classical bits; LLQM adds the measurements")
    names = {p.name for p in program.parameters}
    if names != set(application.parameters):
        problems.append(f"parameter values must match the program's parameters: expected "
                        f"{sorted(names)}, got {sorted(application.parameters)}")
    if seeded and not backend.has_capability(BackendCapability.SEEDED):
        problems.append(f"backend {backend.backend_id} does not support seeded sampling")
    if layout is not None:
        if len(layout) != program.num_qubits:
            problems.append(f"initial_layout lists {len(layout)} qubits; the program has {program.num_qubits}")
        elif backend.num_qubits is not None and max(layout) >= backend.num_qubits:
            problems.append(f"initial_layout uses qubit {max(layout)}; backend has {backend.num_qubits}")
    for op in application.observables:
        paulis = getattr(op, "paulis", None)
        if paulis is not None and not (paulis.x.any() or paulis.z.any()):
            problems.append("an observable has only identity terms; its value is its coefficient and needs "
                            "no execution")
            break
    for op in application.observables:
        coeffs = getattr(op, "coeffs", None)
        if coeffs is None or any(abs(complex(c).imag) > 1e-12 for c in coeffs):
            problems.append("observables must be Hermitian SparsePauliOps with real coefficients")
            break
    return problems
