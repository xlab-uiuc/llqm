"""Measurement evidence status and value rules."""

import pytest

from llqm.common.measurement import Measurement, MeasurementStatus


def test_constructors_set_value_and_status():
    assert Measurement.observed(0) == Measurement(value=0, status=MeasurementStatus.OBSERVED)
    assert Measurement.estimated(-0.5).status is MeasurementStatus.ESTIMATED  # negatives are allowed
    assert Measurement.unavailable() == Measurement()

def test_unavailable_is_not_an_observed_zero():
    unknown = Measurement.unavailable()
    assert unknown.value is None
    assert unknown != Measurement.observed(0)

@pytest.mark.parametrize(
    "kwargs",
    [
        {"value": 0},  # a value without evidence status
        {"status": MeasurementStatus.OBSERVED},  # evidence without a value
        {"status": MeasurementStatus.ESTIMATED, "value": float("nan")},
    ],
)
def test_inconsistent_or_nonfinite_measurements_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Measurement(**kwargs)
