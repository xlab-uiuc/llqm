"""Backend descriptions: identity, supported task types, and capabilities.

A description is the read-only view of a configured backend that selection
and planning consult. It never holds a live SDK handle; adapters own those
and expose SDK-specific objects (such as a transpilation target) through
their own methods.
"""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self

from llqm.common.types import JSONObject, ResourceType
from llqm.common.validation import (
    validate_identifier_sequence,
    validate_json_object,
    validate_nonempty_string,
    validate_positive_integer,
    validate_sequence,
)
from llqm.core.artifact import CalibrationSnapshot
from llqm.core.task import Task, TaskType

if TYPE_CHECKING:
    from llqm.backends.adapter import BackendAdapter

__all__ = ["BackendCapability", "BackendDescription", "PYTHON_CPU", "QISKIT_SAMPLER"]

# Interfaces shared by several adapters; each adapter documents its contract.
PYTHON_CPU = TaskType(resource=ResourceType.CPU, interface="python")
QISKIT_SAMPLER = TaskType(resource=ResourceType.QPU, interface="qiskit.sampler")


class BackendCapability:
    """Capability names shared by adapters, admission, and placement.

    Capabilities are plain strings so adapters can advertise new ones; these
    constants name those the current orchestration checks. ``SIMULATOR``
    marks quantum execution on classical hardware. ``REPORTS_QUANTUM_TIME``
    means the adapter reports physical QPU time, so a quantum time budget
    can be enforced. ``SEEDED`` means a provided seed reproduces sampling.
    ``CALIBRATED`` means the backend reports calibration snapshots, so
    planned and execution calibration can be compared.
    """

    SIMULATOR = "simulator"
    NOISELESS = "noiseless"
    CALIBRATED = "calibration.snapshots"
    SEEDED = "seeded"
    REPORTS_QUANTUM_TIME = "usage.quantum_time"


@dataclass(frozen=True, slots=True, kw_only=True)
class BackendDescription:
    """Identity and capabilities of one configured execution backend.

    ``backend_id`` is the identifier tasks bind to and results report as
    placement. ``task_types`` lists the resource/interface pairs the adapter
    executes; a backend handling both classical and quantum work lists both.
    ``num_qubits`` is the largest circuit the backend accepts, or None for
    classical backends. ``capabilities`` are matched against a task's
    ``resources.capabilities`` during placement. ``metadata`` holds JSON
    properties for profiling and reports.
    """

    backend_id: str
    provider: str
    task_types: Sequence[TaskType]
    num_qubits: int | None = None
    capabilities: Sequence[str] = ()
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_nonempty_string(self.backend_id, "backend_id")
        validate_nonempty_string(self.provider, "provider")
        validate_sequence(self.task_types, "task_types")
        if not self.task_types:
            raise ValueError("task_types must list at least one supported task type")
        if any(not isinstance(task_type, TaskType) for task_type in self.task_types):
            raise TypeError("task_types must contain TaskType records")
        object.__setattr__(self, "task_types", tuple(dict.fromkeys(self.task_types)))
        if self.num_qubits is not None:
            validate_positive_integer(self.num_qubits, "num_qubits")
        validate_identifier_sequence(self.capabilities, "capabilities")
        object.__setattr__(self, "capabilities", tuple(self.capabilities))
        validate_json_object(self.metadata, "metadata")
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    @property
    def is_quantum(self) -> bool:
        """Return whether the backend executes QPU tasks."""
        return any(t.resource is ResourceType.QPU for t in self.task_types)

    def has_capability(self, name: str) -> bool:
        """Return whether the backend advertises capability ``name``."""
        return name in self.capabilities

    def supports(self, task: Task) -> bool:
        """Return whether a task's type and required capabilities are supported.

        A task bound to another backend is never supported, so a QPU task
        stays on its bound backend.
        """
        if task.backend_id is not None and task.backend_id != self.backend_id:
            return False
        return (task.task_type in self.task_types
                and set(task.resources.capabilities) <= set(self.capabilities))


@dataclass(frozen=True, slots=True)
class BackendView:
    """
    ALl the info a policy needs to know about a backend.

    Policies run inside CPU tasks, which a process-isolated backend executes
    in another process. 
    This may require pickling, and sending the full registry over can be complicated,
    so we provide a lightweight view of the backend. 
    """

    description: BackendDescription

    # Compilation target is the SDK-specific object that the adapter uses to compile a program for this backend.
    compilation_target: Any = field(repr=False)

    # Snapshot of the backend's calibration at the time of planning.
    calibration: CalibrationSnapshot | None = field(repr=False)

    @property
    def backend_id(self) -> str:
        return self.description.backend_id

    @classmethod
    def of(cls, adapter: "BackendAdapter") -> Self:
        """Capture ``adapter``'s current description, target, and calibration."""
        return cls(adapter.description, adapter.compilation_target(), adapter.calibration_snapshot())
