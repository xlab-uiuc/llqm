"""The registry that maps user inputs to their frontend adapters.

A Qiskit ``QuantumCircuit`` goes to the Qiskit frontend; OpenQASM text and
``.qasm`` file paths go to the OpenQASM frontend. An explicit ``format``
overrides detection. Inputs that match no frontend are rejected.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from llqm.core.application import Application
from llqm.frontends.base import FrontendAdapter
from llqm.frontends.openqasm import OpenQASMFrontend
from llqm.frontends.qiskit import QiskitFrontend

__all__ = ["FrontendRegistry"]


class FrontendRegistry:
    """Frontend adapters keyed by input format name (``qiskit``, ``openqasm``)."""

    def __init__(self, frontends: Mapping[str, FrontendAdapter] | None = None) -> None:
        """Register ``frontends``, or the built-in Qiskit and OpenQASM adapters."""
        if frontends is None:
            frontends = {"qiskit": QiskitFrontend(), "openqasm": OpenQASMFrontend()}
        self._frontends = dict(frontends)

    @property
    def formats(self) -> tuple[str, ...]:
        """Return the registered format names."""
        return tuple(self._frontends)

    def detect(self, source: Any) -> str:
        """Return the format name for ``source`` or raise ValueError."""
        try:
            from qiskit.circuit import QuantumCircuit
        except ImportError:  # pragma: no cover - qiskit is a core dependency
            QuantumCircuit = ()
        if QuantumCircuit and isinstance(source, QuantumCircuit):
            return "qiskit"
        if isinstance(source, (str, Path)):
            return "openqasm"
        raise ValueError(f"no frontend accepts inputs of type {type(source).__name__}")

    def convert(self, source: Any, *, format: str | None = None, **annotations: Any) -> Application:
        """Convert ``source`` with the frontend for ``format`` (detected when None)."""
        name = format or self.detect(source)
        if name not in self._frontends:
            raise ValueError(f"unknown input format: {name}")
        return self._frontends[name].convert(source, **annotations)
