"""
Selects a QEM method for the given workload.

Given the full understanding of the workload and the backend,
we select the best QEM method that will maximize the fidelity of the workload.

We allow for custom selection modules to be created and utilized,
meaning we place no restrictions on how the selection is made, as long as it is compatible with the interface.
In addition to selecting the method, we must also select the configuration for each method
"""

from abc import ABC, abstractmethod

from llqm.utils.workload import Workload
from llqm.backends.base import BackendProvider

class BaseQEMSelector(ABC):

    @abstractmethod
    def select(self, workload: Workload, backend: BackendProvider):
        """Selects the best QEM method for the given workload and backend.

        Once a selection is made, the workload parameters
        (qem_technique, qem_provider, qem_config) are updated in place.

        Parameters
        ----------
        workload : Workload
            The quantum workload to be executed.
        backend : BackendProvider
            The backend on which the workload will be executed.
        """
