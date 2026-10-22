"""
Base class for task decomposition.

Given a workload, the task decomposition phase of pre-processing is responsible for breaking it down into a set of tasks that can be executed on the available backends.
"""

from abc import ABC, abstractmethod

from llqm.utils.workload import Workload
from llqm.orch.base import BaseOrchestrator


class BaseTaskDecomposer(ABC):
    """
    Decomposes a workload into a collection of tasks.

    At this point, we know the backend, QEM technique, and qubit layout that will be used to execute the workload.
    The task decomposition phase is responsible for breaking the workload down into a set of tasks that can be executed on the available backends.
    Once these tasks have been created, they will be placed into the orchestrator's task queue for execution.
    """

    @abstractmethod
    def decompose(self, workload: Workload, orch: BaseOrchestrator):
        """Decomposes the given workload into a set of tasks that can be executed on the available backends.

        Parameters
        ----------
        workload : Workload
            The quantum workload to be executed.
        orch : BaseOrchestrator
            The orchestrator that will execute the workload.
        """