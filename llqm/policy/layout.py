"""
Policies for selecting layout.
"""

from abc import ABC, abstractmethod

from llqm.backends.registry import BackendRegistry
from llqm.core.application import Application
from llqm.core.layout import Layouts


class BaseLayoutSelector(ABC):
    """
    Select a layout for a an application on a backend.

    Choosing a layout is the process of mapping the logical circuit
    qubits to physical QPU qubits.
    This is a critical step, as it can have a significant impact on the performance of the circuit!
    We place no restrictions on how this layout is chosen, as it is up to the user to implement their own layout selection policy.
    
    These policies may use the layout selection hints provided in the application to help guide
    the selection process.
    If no hints are provided, the policy is expected to still preform correctly and select a layout.

    It is expected that users subclass this and implement the select() method to provide their own layout selection logic.
    """

    @abstractmethod
    def select(self, app: Application, registry: BackendRegistry, backend: str) -> Layouts:
        """
        Chooses a layout for the given application for execution on a backend.

        This function will utilize any method it chooses to determine the proper qubit layout.

        Args:
            app (Application): Application being ran
            registry (BackendRegistry): Registry of backends
            backend (str): ID of backend to run on

        Raises:
            NotImplementedError: Needs to be implemented by subclass

        Returns:
            Layouts: Layout information
        """
        raise NotImplementedError("subclasses must implement select()")
