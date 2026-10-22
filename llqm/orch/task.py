"""
A task is a single unit work work that needs to be executed on a backend.
It is derived from a larger workload, which provides a high-level description of the problem to be solved,
as well as the constraints that must be satisfied during execution.

Each task is associated with a result that is used to fuse the task's output
into a larger result for the workload.
Tasks are executed by an orchestrator, which is responsible for managing the execution of workloads
across a number of different classical and quantum backends.
"""

import queue
from dataclasses import dataclass
from typing import Any

from qiskit.circuit import QuantumCircuit

from llqm.utils.workload import Workload

@dataclass
class BaseTask:
    """A single unit of work that needs to be executed on a backend.

    A task is derived from a larger workload, which provides a high-level description of the problem to be solved,
    as well as the constraints that must be satisfied during execution.
    Each task will have a reference back to the workload it is derived from,
    so that the orchestrator can identify the requirements for execution.

    TODO: Need to define what results look like for each task type
    """

    workload: Workload
    result: Any  # Result of the task execution


class QuantumTask(BaseTask):
    """A single unit of quantum work that needs to be executed on a backend.

    Quantum tasks MUST be executed on a quantum backend,
    and they will provide a quantum circuit to be executed.
    """

    circuit: QuantumCircuit


class ClassicalTask(BaseTask):
    """A single unit of classical work that needs to be executed on a backend.

    Classical tasks MUST be executed on a classical backend,
    TODO: It is not clear how to represent classical tasks
    """


class GPUTask(BaseTask):
    """A single unit of GPU work that needs to be executed on a backend.

    GPU tasks MUST be executed on a GPU backend,
    TODO: It is not clear how to represent GPU tasks
    """


class TaskQueue:
    """
    A collection of tasks grouped by type to be executed by the orchestrator.

    There will be a single task queue per orchestrator that will have tasks
    placed into it by the task decomposition phase of pre-processing.

    TODO: We use simple FIFO queues as of now, should come up with something more complex
    """

    def __init__(self):
        self.quantum_tasks: queue.SimpleQueue[QuantumTask] = queue.SimpleQueue()
        self.classical_tasks: queue.SimpleQueue[ClassicalTask] = queue.SimpleQueue()
        self.gpu_tasks: queue.SimpleQueue[GPUTask] = queue.SimpleQueue()
