"""
Components for workflow orchestrators.

Workflow orchestrators are responsible for managing the execution of quantum workloads
across a number of different classical and quantum backends.
Each orchestrator is provided a with a number of backends that is must manage,
as well as a queue of different workload types to execute.

Workloads enter the orchestrator's queue with a set of requirements, which the orchestrator must satisfy.
"""

from abc import ABC, abstractmethod

from llqm.backends.base import BackendProvider
from llqm.orch.task import TaskQueue

class BaseOrchestrator(ABC):

    def __init__(self, task_queue: TaskQueue):
        self._task_queue = task_queue  # Task queue to be utilized

    def queue(self) -> TaskQueue:
        """Return the task queue that this orchestrator manages."""
        return self._task_queue

    @abstractmethod
    def backends(self) -> list[BackendProvider]:
        """Return the list of backends that this orchestrator manages."""

    @abstractmethod
    def orchestrate(self):
        """Orchestrate the execution of workloads across the available backends.
        
        This is the main entry point for the orchestrator,
        and it is responsible for pulling task items from the incoming queue and executing them on the appropriate backends.
        How it goes about this is up to the specific orchestrator implementation, but it must satisfy the requirements of each task:

        1, Each task must be executed on the specified backend
        2. Each task must be executed with the specified QEM technique, provider, and configuration (if any)
        3. Each task must be executed with the specified qubit layout (if any)
        4. Each task must be executed within the specified time limit (if any)

        Each task is derived from a larger workload, which defines the constraints above.
        Tasks will have a reference back to the workload they are derived from,
        so that the orchestrator can identify the requirements.
        """
