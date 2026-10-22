"""
Selects a qubit layout/backend for the given workload.

Given workload information and the set of all possible backends,
we need to choose the the best backend and layout to maximize the fidelity of the workload.

We allow for custom layout modules to be created and utilized,
meaning we place no restrictions on how the layout is chosen, as long as it is compatible with the interface.
"""

from abc import ABC, abstractmethod

from llqm.utils.workload import Workload
from llqm.orch.base import BaseOrchestrator


class BaseQubitLayoutSelector(ABC):

    @abstractmethod
    def select(self, workload: Workload, orch: BaseOrchestrator):
        """Selects the best backend and qubit layout for the given workload.

        Once a selection is made, the workload parameters
        (backend, layout) are updated in place.
        The layout should be applied directly to the workload's circuit,
        which can be done during backend transpilation.

        Parameters
        ----------
        workload : Workload
            The quantum workload to be executed.
        orch : BaseOrchestrator
            The orchestrator that will execute the workload.
        """
