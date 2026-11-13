"""Ownership and discovery of configured backend adapters."""

from collections.abc import Iterable

from llqm.backends.adapter import BackendAdapter
from llqm.core.task import Task

__all__ = ["BackendRegistry"]


class BackendRegistry:
    """Configured adapter instances, keyed by backend ID.

    The registry supplies adapters for selection and placement and shuts
    them down together. Registration happens before the runtime starts.
    """

    def __init__(self, adapters: Iterable[BackendAdapter] = ()) -> None:
        """Register each adapter; backend IDs must be unique."""
        self._adapters: dict[str, BackendAdapter] = {}
        for adapter in adapters:
            self.add(adapter)

    def add(self, adapter: BackendAdapter) -> None:
        """Register an adapter under its backend ID."""
        if not isinstance(adapter, BackendAdapter):
            raise TypeError("adapter must be a BackendAdapter")
        if adapter.backend_id in self._adapters:
            raise ValueError(f"backend already registered: {adapter.backend_id}")
        self._adapters[adapter.backend_id] = adapter

    def get(self, backend_id: str) -> BackendAdapter:
        """Return the adapter for ``backend_id`` or raise KeyError."""
        try:
            return self._adapters[backend_id]
        except KeyError:
            raise KeyError(f"unknown backend: {backend_id}") from None

    def __contains__(self, backend_id: object) -> bool:
        return backend_id in self._adapters

    @property
    def adapters(self) -> tuple[BackendAdapter, ...]:
        """Return adapters in registration order."""
        return tuple(self._adapters.values())

    def compatible(self, task: Task) -> tuple[BackendAdapter, ...]:
        """Return adapters that can execute ``task``, in registration order.

        A task bound to a backend can only be placed on that backend.
        """
        return tuple(a for a in self._adapters.values() if a.description.supports(task))

    def shutdown(self, *, wait: bool = True, cancel_pending: bool = False) -> None:
        """Shut every adapter down."""
        for adapter in self._adapters.values():
            adapter.shutdown(wait=wait, cancel_pending=cancel_pending)
