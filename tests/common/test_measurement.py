"""Evidence status and numeric validity independent of resource accounting."""

from dataclasses import FrozenInstanceError

import pytest

from llqm.common.measurement import Measurement, MeasurementStatus


def test_unavailable_is_not_zero():
    # Missing evidence is explicit and distinguishable from an observed zero.
    unknown = Measurement()
    zero = Measurement(value=0, status=MeasurementStatus.OBSERVED)
    assert unknown.value is None
    assert unknown.status is MeasurementStatus.UNAVAILABLE
    assert unknown != zero


def test_generic_measurements_permit_negative_values():
    # Generic metrics retain evidence labels and permit negative values;
    # domain records apply their own units and nonnegative constraints.
    measurement = Measurement(value=-0.5, status=MeasurementStatus.ESTIMATED)
    assert measurement.value == -0.5
    assert measurement.status is MeasurementStatus.ESTIMATED


@pytest.mark.parametrize("kwargs, error", [
    ({"status": "observed", "value": 1}, TypeError),
    ({"value": 0}, ValueError),
    ({"status": MeasurementStatus.OBSERVED}, ValueError),
    ({"status": MeasurementStatus.ESTIMATED}, ValueError),
    ({"status": MeasurementStatus.OBSERVED, "value": "1"}, TypeError),
    ({"status": MeasurementStatus.ESTIMATED, "value": float("nan")}, ValueError),
])
def test_measurements_reject_inconsistent_or_invalid_evidence(kwargs, error):
    # Known values require evidence status, unavailable values require None,
    # and nonfinite/coerced numbers cannot enter accounting as valid evidence.
    with pytest.raises(error):
        Measurement(**kwargs)


def test_measurement_cannot_be_relabelled_in_place():
    # Shared measurements cannot silently change from estimated to observed.
    measurement = Measurement(value=1, status=MeasurementStatus.ESTIMATED)
    with pytest.raises(FrozenInstanceError):
        measurement.status = MeasurementStatus.OBSERVED
