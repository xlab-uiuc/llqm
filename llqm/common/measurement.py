"""Numeric evidence shared by profiling, accounting, and execution records."""

from dataclasses import dataclass
from enum import StrEnum

from llqm.common.validation import validate_finite_real

__all__ = ["Measurement", "MeasurementStatus"]


class MeasurementStatus(StrEnum):
    """Whether a value was measured, estimated, or could not be obtained."""

    OBSERVED = "observed"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True, kw_only=True)
class Measurement:
    """A finite numeric value with explicit evidence status.

    Unavailable values are None, never an invented zero or NaN. Observed and
    estimated values must be supplied explicitly. Units and range constraints
    belong to the field using this record; generic measurements may be negative.
    """

    value: int | float | None = None
    status: MeasurementStatus = MeasurementStatus.UNAVAILABLE

    def __post_init__(self) -> None:
        if not isinstance(self.status, MeasurementStatus):
            raise TypeError("measurement.status must be a MeasurementStatus")
        if self.status is MeasurementStatus.UNAVAILABLE:
            if self.value is not None:
                raise ValueError("unavailable measurement must have value None")
        elif self.value is None:
            raise ValueError("observed or estimated measurement requires a value")
        else:
            validate_finite_real(self.value, "measurement.value")
