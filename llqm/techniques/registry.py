"""The registry of available technique implementations used for selection."""

from collections.abc import Callable, Mapping

from llqm.common.types import JSONValue
from llqm.techniques.base import Technique
from llqm.techniques.unmitigated import UnmitigatedSampling

__all__ = ["TechniqueRegistry"]

type TechniqueFactory = Callable[[Mapping[str, JSONValue]], Technique]


class TechniqueRegistry:
    """Technique factories keyed by the name users select.

    The default registry contains the unmitigated sampling technique.
    Factories take the per-job options and return a new Technique instance.
    """

    def __init__(self, factories: Mapping[str, TechniqueFactory] | None = None) -> None:
        """Register ``factories``, or the built-in techniques when omitted."""
        if factories is None:
            factories = {UnmitigatedSampling.name: UnmitigatedSampling}
        self._factories = dict(factories)

    @property
    def names(self) -> tuple[str, ...]:
        """Return the registered technique names."""
        return tuple(self._factories)

    def __contains__(self, name: object) -> bool:
        return name in self._factories

    def create(self, name: str, options: Mapping[str, JSONValue] | None = None) -> Technique:
        """Return a new technique instance configured with ``options``."""
        if name not in self._factories:
            raise ValueError(f"unknown technique: {name}")
        return self._factories[name](dict(options or {}))
