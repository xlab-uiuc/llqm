"""
Policy for selecting promising backends from the registry.    
"""

from abc import ABC, abstractmethod

from llqm.backends.registry import BackendRegistry


class BaseBackendSelector(ABC):
    """
    Select a subset of backends from the registry for a job.\
    
    It is expected that users subclass this and implement the select() method to provide their own backend selection logic.
    How these backends are chosen is completely up to the user. 
    """

    @abstractmethod
    def select(self, backs: BackendRegistry) -> list[str]:
        """Return backend IDs to consider for ``job``."""
        raise NotImplementedError("subclasses must implement select()")


class SelectAllBackends(BaseBackendSelector):
    """
    A backend selector that selects all backends in the registry.
    """

    def select(self, backs: BackendRegistry) -> list[str]:
        """Return all backend IDs in the registry."""
        return list(backs._adapters.keys())
