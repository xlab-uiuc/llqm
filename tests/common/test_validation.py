"""Shared validators, tested independently of the records that use them."""

import json
from collections import OrderedDict
from datetime import UTC, datetime, timedelta, timezone, tzinfo

import numpy as np
import pytest

from llqm.common.validation import (
    validate_aware_datetime,
    validate_finite_real,
    validate_identifier_mapping,
    validate_identifier_sequence,
    validate_json_object,
    validate_nonempty_string,
    validate_nonnegative_integer,
    validate_nonnegative_real,
    validate_positive_integer,
    validate_probability,
    validate_sequence,
)


@pytest.mark.parametrize(
    "validator, value",
    [
        (validate_nonempty_string, " name "),
        (validate_finite_real, -3.5),
        (validate_finite_real, 10**400),  # ints are always finite
        (validate_finite_real, np.float64(0.5)),
        (validate_nonnegative_real, 0),
        (validate_nonnegative_integer, 0),
        (validate_positive_integer, 1),
        (validate_probability, 0),
        (validate_probability, 1),
        (validate_sequence, ()),
        (validate_identifier_sequence, ["zne", "pec"]),
        (validate_identifier_mapping, {"left": "a-1", "right": "a-1"}),
    ],
)
def test_valid_values_and_boundaries_are_accepted(validator, value):
    validator(value, "field")


@pytest.mark.parametrize(
    "validator, value, error",
    [
        (validate_nonempty_string, None, TypeError),
        (validate_nonempty_string, " \t\n", ValueError),
        (validate_finite_real, float("nan"), ValueError),
        (validate_finite_real, np.float32("inf"), ValueError),
        (validate_finite_real, True, TypeError),  # bool is not a number here
        (validate_finite_real, "1", TypeError),  # no silent coercion
        (validate_nonnegative_real, -0.1, ValueError),
        (validate_probability, 1.01, ValueError),
        (validate_nonnegative_integer, -1, ValueError),
        (validate_nonnegative_integer, 1.5, TypeError),
        (validate_positive_integer, 0, ValueError),
        (validate_positive_integer, True, TypeError),
        (validate_sequence, "ab", TypeError),  # a string is not a list of items
        (validate_identifier_sequence, ["zne", "zne"], ValueError),
        (validate_identifier_sequence, ["zne", ""], ValueError),
        (validate_identifier_mapping, {"a": None}, TypeError),
    ],
)
def test_invalid_values_raise_with_the_field_name(validator, value, error):
    with pytest.raises(error, match="field"):
        validator(value, "field")


@pytest.mark.parametrize("zone", [UTC, timezone(timedelta(hours=5, minutes=30))])
def test_aware_datetime_accepts_any_offset(zone):
    validate_aware_datetime(datetime(2020, 1, 1, tzinfo=zone), "timestamp")


class _NoOffset(tzinfo):
    def utcoffset(self, dt):
        return None


@pytest.mark.parametrize(
    "value, error",
    [
        ("2020-01-01T00:00:00Z", TypeError),  # strings are not parsed
        (datetime(2020, 1, 1), ValueError),  # naive
        (datetime(2020, 1, 1, tzinfo=_NoOffset()), ValueError),  # tzinfo without an offset
    ],
)
def test_aware_datetime_rejects_naive_or_wrong_types(value, error):
    with pytest.raises(error, match="timestamp"):
        validate_aware_datetime(value, "timestamp")


def test_json_object_accepts_json_data_unchanged():
    shared = [1, {"enabled": True}]  # the same value in two places is not a cycle
    metadata = {"a": shared, "b": shared, "none": None, "value": 1.25, "ordered": OrderedDict(x=1)}
    validate_json_object(metadata, "metadata")
    assert metadata["a"] is shared
    json.dumps(metadata, allow_nan=False)


@pytest.mark.parametrize(
    "value, error, path",
    [
        ([], TypeError, "metadata"),
        ({1: "key is not a string"}, TypeError, "metadata"),
        ({"value": (1, 2)}, TypeError, "metadata.value"),  # tuples would silently become lists
        ({"value": object()}, TypeError, "metadata.value"),
        ({"nested": [{"value": float("nan")}]}, ValueError, r"metadata.nested\[0\].value"),
    ],
)
def test_json_object_rejects_non_json_data_naming_the_path(value, error, path):
    with pytest.raises(error, match=path):
        validate_json_object(value, "metadata")


def test_json_object_fails_on_circular_data():
    circular = {}
    circular["self"] = circular
    with pytest.raises(RecursionError):
        validate_json_object(circular, "metadata")
