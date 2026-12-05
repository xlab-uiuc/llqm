"""
Structures representing qubit layouts
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True, kw_only=True)
class Layout:
    """
    Represents a qubit layout.

    This layout maps logical qubits to physical ones,
    which can be provided to a transpiler.

    The physical and logical qubits MUST exist,
    and there MUST be a valid topology in the selected qubits
    for the program to be mapped onto.

    TODO: Edge mapping?
    Compiled program?
    """

    # Maps logical qubits to physical ones
    # The index of the list is the logical qubit number
    layout: list[int]

    # Transpiler optimization level used to generate this layout
    optimization_level: int

    # Transpiler seed used to generate this layout, None if unseeded
    seed_transpiler: int | None

    # Determine if this layout is valid
    # This does NOT mean the layout is optimal, just that it is valid for the given program and backend
    accepted: bool

    # Scores the selector computed for this layout (for example ``log_esp``),
    # which a placement policy may use to compare layouts across backends.
    # The keys are defined by the layout selector
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, kw_only=True)
class Layouts:
    """
    Result of layout selection,
    contains all candidate layouts and the final choice.

    ``choice`` None means one of two things, told apart by the candidates:

    - No candidates: the selector imposed no layout (as ``TranspilerLayout``
      does), so the technique compiles without an initial layout and the
      transpiler chooses one. This backend can run the application.
    - Candidates but no choice: none of them was acceptable, so this backend
      cannot run the application. If the placement policy picks it anyway,
      the job ends as INFEASIBLE.
    """

    # All the candidate layouts we considered
    candidate_layouts: list[Layout]

    # ID of the backend we were working with
    backend_id: str

    # ID of the calibration snapshot we used to select the layout, None if the backend reports none
    calibration_snapshot_id: str | None

    # The hash of the circuit we were selecting a layout for
    circuit_fingerprint: str

    # Index of the chosen layout in the candidate_layouts list
    choice: int | None = None

    @property
    def selected(self) -> Layout | None:
        """Return the chosen layout, or None when there is no choice."""
        return None if self.choice is None else self.candidate_layouts[self.choice]

    @property
    def usable(self) -> bool:
        """Return whether this backend can run the program: a layout was chosen, or none was required."""
        return self.choice is not None or not self.candidate_layouts
