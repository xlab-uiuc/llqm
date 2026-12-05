"""
Policies for choosing where a job runs, given the layouts available for each backend.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from llqm.core.application import Application
from llqm.core.layout import Layouts
from llqm.policy.layout import BackendView

__all__ = ["BasePlacementSelector", "BestPlacement"]


class BasePlacementSelector(ABC):
    """
    Choose the backend and layout pair a job executes on.

    After the layout policy has produced a Layouts for every viable
    backend, this policy runs in a CPU task and decides which pair to use.

    Returning a candidate that is not usable (it has candidate layouts but
    no choice) ends the job as INFEASIBLE: no acceptable layout exists.

    It is expected that users subclass this and implement the select() method to provide their own placement logic.
    """

    @abstractmethod
    def select(self, app: Application, candidates: Sequence[Layouts],
               backends: Mapping[str, BackendView]) -> Layouts:
        """
        Choose one of candidates.

        Like layout selection, this runs in a CPU task, possibly in another
        process, so the policy must be picklable.

        Args:
            app (Application): Application being ran
            candidates (Sequence[Layouts]): List of generated layouts
            backends (Mapping[str, BackendView]): Backend ID mapped to view

        Returns:
            Layouts: One of candidates
        """
        raise NotImplementedError("subclasses must implement select()")


class BestPlacement(BasePlacementSelector):
    """
    Prefer a usable candidate whose chosen layout has the highest ``log_esp``.

    Candidates without that metric (including backends where no layout was
    imposed) rank below scored ones. 
    If no scores are present, then the first usable candidate is chosen.
    When none is usable the first candidate is returned, which makes the job infeasible.
    """

    def select(self, app: Application, candidates: Sequence[Layouts],
               backends: Mapping[str, BackendView]) -> Layouts:
        usable = [c for c in candidates if c.usable]
        if not usable:
            return candidates[0]

        def score(candidate: Layouts) -> float:
            value = None if candidate.selected is None else candidate.selected.metrics.get("log_esp")
            return -math.inf if value is None else value

        return max(usable, key=score)  # max keeps the first of equal scores
