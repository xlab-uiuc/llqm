"""The frontend adapter interface that turns user inputs into Applications.

A frontend converts one SDK-specific input into an Application whose
program is in LLQM's internal representation (a Qiskit QuantumCircuit), and
records the submitted format in ``source_format``. Frontends do not
classify, select techniques, or alter the computation; hints and
constraints pass through unchanged.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from llqm.common.types import JSONObject
from llqm.core.application import Application, Constraints, Hints

__all__ = ["FrontendAdapter"]


class FrontendAdapter(ABC):
    """Convert one input type into an Application."""

    @abstractmethod
    def convert(self, source: Any, *, name: str | None = None, hints: Hints | None = None,
                constraints: Constraints | None = None, observables: Sequence[Any] = (),
                parameters: dict[str, Any] | None = None,
                metadata: JSONObject | None = None) -> Application:
        """Return an Application for ``source`` with the supplied annotations.

        Raise ValueError when the input cannot be represented faithfully,
        rather than approximating it.
        """
