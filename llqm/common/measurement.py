"""A number tagged with how it was determined: observed, estimated, or unavailable.

Used for usage and timing records (execution time, queue wait, shots, ...) so
the profiler never mistakes a guess or a missing value for a real observation.
"""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Self


class MeasurementStatus(StrEnum):
    OBSERVED = "observed"       # measured during execution
    ESTIMATED = "estimated"     # predicted or derived, not measured
    UNAVAILABLE = "unavailable" # could not be obtained


@dataclass(frozen=True, slots=True, kw_only=True)
class Measurement:
    """A value with its evidence status. Unavailable means None, not 0 or NaN.

    Units and allowed ranges belong to the field that holds the measurement.
    """

    value: int | float | None = None
    status: MeasurementStatus = MeasurementStatus.UNAVAILABLE

    def __post_init__(self) -> None:
        if (self.value is None) != (self.status is MeasurementStatus.UNAVAILABLE):
            raise ValueError("a measurement has a value exactly when it is observed or estimated")
        if isinstance(self.value, float) and not isfinite(self.value):
            raise ValueError("measurement value must be finite")

    @classmethod
    def observed(cls, value: int | float) -> Self:
        return cls(value=value, status=MeasurementStatus.OBSERVED)

    @classmethod
    def estimated(cls, value: int | float) -> Self:
        return cls(value=value, status=MeasurementStatus.ESTIMATED)

    @classmethod
    def unavailable(cls) -> Self:
        return cls()
