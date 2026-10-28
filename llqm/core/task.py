"""Declarative units of CPU, GPU, and QPU work with execution provenance.

Pipeline phases construct tasks only after their inputs are available.
JobContext verifies references and registers ready work; the Planner selects
resources, and the Executor dispatches through a compatible backend adapter.
No operation or continuation is executed by these records.
"""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from llqm.common.types import JSONObject, ResourceType
from llqm.common.validation import (
    validate_aware_datetime,
    validate_identifier_mapping,
    validate_identifier_sequence,
    validate_json_object,
    validate_nonempty_string,
    validate_nonnegative_integer,
    validate_nonnegative_real,
    validate_positive_integer,
    validate_sequence,
)

__all__ = ["TaskType", "ResourceRequirements", "QPUOperation", "Task"]


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskType:
    """Resource class plus the interface contract needed to execute an operation.

    Examples are CPU/``python``, GPU/``python`` (a Python GPU wrapper),
    GPU/``cuda``, and QPU/``qiskit.sampler``. Interface keys are extensible;
    adapters advertise support for the pair, not just the resource class.
    ``python`` means a callable invoked with resolved inputs as keyword
    arguments; use a closure or functools.partial for bound constants.
    Other interfaces define their own payload and input-binding contracts.
    A QPU task always uses QPUOperation, even when simulated on a CPU or GPU.
    """

    resource: ResourceType
    interface: str

    def __post_init__(self) -> None:
        if not isinstance(self.resource, ResourceType):
            raise TypeError("task_type.resource must be a ResourceType")
        validate_nonempty_string(self.interface, "task_type.interface")
        if self.resource is ResourceType.QPU and self.interface == "python":
            raise ValueError("QPU tasks require a quantum execution interface")


@dataclass(frozen=True, slots=True, kw_only=True)
class ResourceRequirements:
    """Per-task provisioning requests, separate from job budgets and usage.

    None means unspecified. CPU cores, when specified, must be positive;
    GPU count and host/device memory in bytes may be explicitly zero.
    ``estimated_duration_s`` is a prediction of execution wall time, excluding
    queue wait, not an observation or a timeout. ``capabilities`` names required
    adapter/device capabilities; matching them belongs to the backend layer.
    """

    cpu_cores: int | None = None
    gpu_count: int | None = None
    memory_bytes: int | None = None
    gpu_memory_bytes: int | None = None
    estimated_duration_s: float | None = None
    capabilities: Sequence[str] = ()

    def __post_init__(self) -> None:
        if self.cpu_cores is not None:
            validate_positive_integer(self.cpu_cores, "resources.cpu_cores")
        for name in ("gpu_count", "memory_bytes", "gpu_memory_bytes"):
            value = getattr(self, name)
            if value is not None:
                validate_nonnegative_integer(value, f"resources.{name}")
        if self.estimated_duration_s is not None:
            validate_nonnegative_real(self.estimated_duration_s, "resources.estimated_duration_s")
        validate_identifier_sequence(self.capabilities, "resources.capabilities")
        object.__setattr__(self, "capabilities", tuple(self.capabilities))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class QPUOperation:
    """One prepared circuit execution, interpreted by the task's QPU interface.

    Every QPU task is submitted to its backend as its own provider job; the
    Executor never packs several tasks into one submission, so provider-
    reported usage and timing belong to exactly one task.

    ``shots`` is a positive requested count; adapters report actual usage in
    TaskResult. ``observables`` is empty for sampling and contains the requested
    observables for estimation. The circuit is already parameter-bound.
    Adapters validate SDK compatibility and provider-specific options.

    The backend binding lives only on Task.backend_id. Circuit, observables,
    and option values are opaque and kept by reference. The observable sequence
    and options dictionary are shallow-copied, and are read-only by convention.
    Options may contain SDK values and need not be JSON; profiling descriptions
    belong in Task.configuration. The explicit shots field is authoritative;
    adapters must reject conflicting shot settings inside provider options.
    """

    circuit: Any = field(repr=False)
    shots: int
    observables: Sequence[Any] = field(default_factory=tuple, repr=False)
    options: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.circuit is None:
            raise ValueError("circuit must not be None")
        validate_positive_integer(self.shots, "shots")
        validate_sequence(self.observables, "observables")
        if any(value is None for value in self.observables):
            raise ValueError("observables must not contain None")
        if not isinstance(self.options, dict):
            raise TypeError("options must be a dictionary")
        for key in self.options:
            validate_nonempty_string(key, "option name")
        object.__setattr__(self, "observables", tuple(self.observables))
        object.__setattr__(self, "options", dict(self.options))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Task:
    """A ready unit of work and the provenance needed to interpret its outputs.

    ``operation`` is a callable for the ``python`` interface, a QPUOperation
    for QPU work, or an opaque adapter-specific payload (such as a CUDA launch
    description). Constructors never invoke, copy, or truth-test operations.

    ``expected_outputs`` is required, nonempty, and set by the task's creator:
    it maps each output name the task will report to the artifact kind the
    Post-processor creates from it. The Post-processor wraps each declared
    output of a successful result into one Artifact of that kind, with this
    task as producer, and does not interpret outputs itself.

    ``input_refs`` maps input names to existing artifact IDs. Python adapters
    resolve these to artifact.data and call operation(**resolved_inputs).
    Other adapters interpret the names according to their interface contract.
    Include provenance inputs even when a prepared payload already contains
    their data. Tasks never wait on other tasks: upstream producers are
    reached through the input artifacts' provenance. JobContext checks
    availability, ownership, and plan validity before registering work; a
    record alone cannot establish readiness.

    ``continuation_id`` is required and identifies the downstream handler
    registered in the job; every result has somewhere to go, including the
    final step that produces the terminal result. The continuation's required
    task set, fan-in state, and whether it computes inline or invokes a phase
    creating more tasks are owned outside Task. Independent tasks may share a
    continuation ID. If a refresh carries a task, completed or still
    executing, into a superseding continuation, this field still names the
    continuation the task was registered with.

    ``backend_id`` is a binding to an execution backend, never a preference.
    It is mandatory for QPU work; None lets the Planner place classical work.
    A classical task's quantum calibration context is referenced separately
    through snapshot IDs and upstream artifacts; it is not its dispatch target.
    The eventual result records actual placement and observed resource usage.

    Application, stage, technique, implementation, configuration, layout, and
    calibration IDs are profiling provenance. Stage is an opaque label, not
    an orchestration state. Technique/implementation may be unspecified for
    initial decisions. ``calibration_snapshot_ids`` are the snapshots the task
    was planned against; calibration can change while work waits in a
    provider queue, so the snapshot in effect at execution is observed and
    recorded in TaskResult. Common-snapshot requirements of continuations are
    checked against that observed snapshot.

    Artifacts created from this task's result take input artifact IDs,
    producer identity, plan version, layout, and configuration from this
    record, but actual placement and calibration from the TaskResult:
    ``backend_id`` is the backend the task ran on, and
    ``calibration_snapshot_ids`` are this task's planned snapshots plus the
    execution snapshot when it is known.

    Fields are shallow-frozen, sequences become tuples, and JSON dictionaries
    are deep-copied. Operation payloads and resource records stay by reference;
    their contents and the copied dictionaries are read-only by convention.
    Refresh/retry executions must have distinct task IDs for result correlation.
    """

    job_id: str
    application_id: str
    plan_version: int
    task_type: TaskType
    operation: Any = field(repr=False)
    stage: str
    continuation_id: str
    expected_outputs: dict[str, str]
    task_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    input_refs: dict[str, str] = field(default_factory=dict)
    resources: ResourceRequirements = field(default_factory=ResourceRequirements)
    backend_id: str | None = None
    technique: str | None = None
    implementation: str | None = None
    configuration: JSONObject = field(default_factory=dict)
    layout: JSONObject = field(default_factory=dict)
    calibration_snapshot_ids: Sequence[str] = ()
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("task_id", "job_id", "application_id", "stage", "continuation_id"):
            validate_nonempty_string(getattr(self, name), name)
        validate_nonnegative_integer(self.plan_version, "plan_version")
        validate_aware_datetime(self.created_at, "created_at")
        if not isinstance(self.task_type, TaskType):
            raise TypeError("task_type must be a TaskType")
        if not isinstance(self.resources, ResourceRequirements):
            raise TypeError("resources must be ResourceRequirements")
        for name in ("backend_id", "technique", "implementation"):
            value = getattr(self, name)
            if value is not None:
                validate_nonempty_string(value, name)

        if self.task_type.resource is ResourceType.QPU:
            if not isinstance(self.operation, QPUOperation):
                raise TypeError("QPU operation must be a QPUOperation")
            if self.backend_id is None:
                raise ValueError("QPU tasks require a bound backend_id")
        elif isinstance(self.operation, QPUOperation):
            raise TypeError("QPUOperation requires a QPU task_type")
        elif self.task_type.interface == "python":
            if not callable(self.operation):
                raise TypeError("python operation must be callable")
        elif self.operation is None:
            raise ValueError("operation must not be None")
        if self.task_type.resource is ResourceType.GPU and self.resources.gpu_count == 0:
            raise ValueError("GPU tasks cannot request zero GPUs")

        validate_identifier_mapping(self.input_refs, "input_refs")
        object.__setattr__(self, "input_refs", dict(self.input_refs))
        validate_identifier_mapping(self.expected_outputs, "expected_outputs")
        if not self.expected_outputs:
            raise ValueError("expected_outputs must declare at least one output")
        object.__setattr__(self, "expected_outputs", dict(self.expected_outputs))
        validate_identifier_sequence(self.calibration_snapshot_ids, "calibration_snapshot_ids")
        object.__setattr__(
            self, "calibration_snapshot_ids", tuple(self.calibration_snapshot_ids)
        )
        for name in ("configuration", "layout", "metadata"):
            value = getattr(self, name)
            validate_json_object(value, name)
            object.__setattr__(self, name, deepcopy(value))
