"""
Policies for selecting layout.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from llqm.backends.base import BackendView
from llqm.common.types import JSONObject
from llqm.common.validation import validate_nonnegative_integer, validate_nonnegative_real, validate_positive_integer
from llqm.core.application import Application
from llqm.core.layout import Layout, Layouts

__all__ = ["BaseLayoutSelector", "TranspilerLayout", "EspLayout"]


class BaseLayoutSelector(ABC):
    """
    Select a layout for a an application on a backend.

    Choosing a layout is the process of mapping the logical circuit
    qubits to physical QPU qubits.
    This is a critical step, as it can have a significant impact on the performance of the circuit!
    We place no restrictions on how this layout is chosen, as it is up to the user to implement their own layout selection policy.

    The Preprocessor calls ``select()`` once per viable backend, in a CPU task. 
    Tasks may run concurrently on several threads, or in another
    process, so the policy must be picklable and must not rely on mutating
    shared state.

    It is expected that users subclass this and implement the select() method to provide their own layout selection logic.
    """

    @abstractmethod
    def select(self, app: Application, backend: BackendView) -> Layouts:
        """
        Chooses a layout for the given application for execution on a backend.

        This function will utilize any method it chooses to determine the proper qubit layout.

        Args:
            app (Application): Application being ran
            backend (BackendView): The backend to run on, with its target and calibration

        Raises:
            NotImplementedError: Needs to be implemented by subclass

        Returns:
            Layouts: Layout information, with ``backend_id`` set to this backend's
        """
        raise NotImplementedError("subclasses must implement select()")

    def admission_problems(self, app: Application, backend: BackendView) -> tuple[str, ...]:
        """
        Return every reason this policy cannot select a layout for ``app`` on ``backend``.

        Called during admission, before any task is created, so a request the
        policy cannot serve on a backend is rejected early with a clear reason.
        A backend with problems is dropped from layout selection.
        The default accepts everything.
        """
        return ()

    @property
    def configuration(self) -> JSONObject:
        """Describe this policy and its settings as JSON, recorded on each layout task for profiling."""
        return {"policy": type(self).__name__}


class TranspilerLayout(BaseLayoutSelector):
    """
    Impose no layout: the transpiler chooses one when the technique compiles.

    The result has no candidate layouts, which tells the technique to compile
    without an initial layout. This costs nothing and needs no calibration, so
    it works on every backend, and is the default policy.
    """

    def select(self, app: Application, backend: BackendView) -> Layouts:
        from llqm.profiler.models import circuit_fingerprint

        snapshot = backend.calibration
        return Layouts(candidate_layouts=[], backend_id=backend.backend_id,
                       circuit_fingerprint=circuit_fingerprint(app.program),
                       calibration_snapshot_id=None if snapshot is None else snapshot.snapshot_id)


class EspLayout(BaseLayoutSelector):
    """
    Choose a layout by estimated success probability (ESP) from the backend's calibration.

    Wraps ``techniques.layout.select_layout``: candidate placements on
    low-error qubit patches are compiled and ranked by routed log ESP.
    ``strategy`` is one of:

    - ``esp_best``: the best acceptable placement, or the transpiler's own
      layout if that scores higher;
    - ``esp_worst``: the least favourable acceptable placement (for experiments);
    - ``transpiler``: the transpiler's own layout at ``optimization_level``,
      fixed and scored, as a baseline to compare the others with.

    ``max_coupling_error`` drops couplings above that error from the patches,
    ``max_candidates`` bounds the patches compiled, and ``max_log10_gamma``
    accepts only placements whose calibration-derived noise model overhead is
    within it. Every candidate's metrics (``log_esp`` and others) are kept on
    its Layout. Backends without calibration data are not admitted.
    """

    LAYOUT_STRATEGIES = ("esp_best", "esp_worst", "transpiler")

    def __init__(self, strategy: str = "esp_best", *, optimization_level: int = 3, seed_transpiler: int | None = 0,
                 max_coupling_error: float = 0.1, max_candidates: int | None = 8,
                 max_log10_gamma: float | None = None) -> None:
        if strategy not in self.LAYOUT_STRATEGIES:
            raise ValueError(f"unknown layout strategy {strategy!r}; expected one of {self.LAYOUT_STRATEGIES}")
        validate_nonnegative_integer(optimization_level, "optimization_level")
        if optimization_level > 3:
            raise ValueError("optimization_level must be between 0 and 3")
        if seed_transpiler is not None:
            validate_nonnegative_integer(seed_transpiler, "seed_transpiler")
        validate_nonnegative_real(max_coupling_error, "max_coupling_error")
        if max_candidates is not None:
            validate_positive_integer(max_candidates, "max_candidates")
        if max_log10_gamma is not None:
            validate_nonnegative_real(max_log10_gamma, "max_log10_gamma")
        self.strategy = strategy
        self.settings = {"optimization_level": optimization_level, "seed_transpiler": seed_transpiler,
                         "max_coupling_error": max_coupling_error, "max_candidates": max_candidates,
                         "max_log10_gamma": max_log10_gamma}

    @property
    def configuration(self) -> JSONObject:
        return {"policy": type(self).__name__, "strategy": self.strategy, **self.settings}

    def admission_problems(self, app: Application, backend: BackendView) -> tuple[str, ...]:
        if backend.compilation_target is None or backend.calibration is None:
            return (f"layout selection needs calibration data; backend {backend.backend_id} reports none",)
        return ()

    def select(self, app: Application, backend: BackendView) -> Layouts:
        from llqm.techniques.layout import select_layout

        result = TranspilerLayout().select(app, backend)
        program = app.program
        if program.parameters:
            program = program.assign_parameters({p: app.parameters[p.name] for p in program.parameters})
        decision = select_layout(program, target=backend.compilation_target, strategy=self.strategy,
                                 **self.settings)["decision"]

        # The transpiler's own layout is a candidate as well: esp_best may prefer it.
        for entry in (decision["transpiler"], *decision["candidates"]):
            if entry["layout"] is not None:
                result.candidate_layouts.append(self._layout(entry, self.settings))
                if entry is decision["selected"]:
                    result.choice = len(result.candidate_layouts) - 1
        return result

    def _layout(self, entry: Mapping[str, Any], settings: Mapping[str, Any]) -> Layout:
        """Convert one ``select_layout`` candidate into a Layout, keeping its scores as metrics."""
        metrics = {k: v for k, v in entry.items() if k not in ("layout", "accepted")}
        return Layout(layout=list(entry["layout"]), optimization_level=settings["optimization_level"],
                    seed_transpiler=settings["seed_transpiler"], accepted=entry["accepted"], metrics=metrics)
