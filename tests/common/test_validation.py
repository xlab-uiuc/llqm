"""Shared validators tested independently of LLQM application objects."""

import json
from copy import deepcopy

import pytest

from llqm.common.types import JSONObject, JSONValue
from llqm.common.validation import (
    validate_finite_real,
    validate_identifier_sequence,
    validate_json_object,
    validate_nonempty_string,
    validate_nonnegative_integer,
    validate_nonnegative_real,
    validate_probability,
    validate_sequence,
)


@pytest.mark.parametrize("validator, value", [
    (validate_nonempty_string, " name "),
    (validate_sequence, []),
    (validate_sequence, ()),
    (validate_identifier_sequence, ()),
    (validate_identifier_sequence, ["zne", "pec"]),
    (validate_finite_real, -3.5),
    (validate_nonnegative_real, 0),
    (validate_nonnegative_integer, 0),
    (validate_probability, 0),
    (validate_probability, 1),
])
def test_valid_values_and_boundaries_are_accepted(validator, value):
    validator(value, "field")


@pytest.mark.parametrize("value, error", [
    (None, TypeError), (3, TypeError), ("", ValueError), (" \t\n", ValueError),
])
def test_nonempty_string_rejects_invalid_values(value, error):
    with pytest.raises(error, match="field"):
        validate_nonempty_string(value, "field")


@pytest.mark.parametrize("value", ["ab", b"ab", bytearray(b"ab"), {"a": 1}, {"a"}, None])
def test_sequence_rejects_strings_and_non_sequences(value):
    with pytest.raises(TypeError, match="field"):
        validate_sequence(value, "field")


@pytest.mark.parametrize("value, error", [
    ("zne", TypeError), (["zne", ""], ValueError), (["zne", 1], TypeError),
    (["zne", "zne"], ValueError),
])
def test_identifier_sequence_rejects_invalid_entries_and_duplicates(value, error):
    with pytest.raises(error, match="field"):
        validate_identifier_sequence(value, "field")


@pytest.mark.parametrize("value, error", [
    (float("nan"), ValueError), (float("inf"), ValueError),
    (True, TypeError), ("1", TypeError), (1j, TypeError),
])
def test_finite_real_rejects_nonfinite_or_nonnumeric_values(value, error):
    with pytest.raises(error, match="field"):
        validate_finite_real(value, "field")


@pytest.mark.parametrize("validator, value", [
    (validate_nonnegative_real, -0.1),
    (validate_probability, -0.1),
    (validate_probability, 1.01),
])
def test_bounded_reals_reject_out_of_range_values(validator, value):
    with pytest.raises(ValueError, match="field"):
        validator(value, "field")


@pytest.mark.parametrize("value, error", [
    (-1, ValueError), (1.5, TypeError), (True, TypeError),
])
def test_nonnegative_integer_rejects_invalid_values(value, error):
    with pytest.raises(error, match="field"):
        validate_nonnegative_integer(value, "field")


@pytest.mark.parametrize("value, error", [
    ([], TypeError), ({1: "lossy key"}, TypeError), ({"value": (1, 2)}, TypeError),
    ({"value": object()}, TypeError), ({"value": 1j}, TypeError),
    ({"nested": [{"value": float("nan")}]}, ValueError),
])
def test_json_object_rejects_non_json_data(value, error):
    with pytest.raises(error, match="metadata"):
        validate_json_object(value, "metadata")


def test_json_object_rejects_circular_data():
    circular = {}
    circular["self"] = circular
    with pytest.raises(ValueError, match="circular"):
        validate_json_object(circular, "metadata")


def test_json_object_accepts_shared_nested_values_without_modifying_them():
    shared: JSONValue = [1, {"enabled": True}]
    metadata: JSONObject = {"a": shared, "b": shared, "none": None, "value": 1.25}
    original = deepcopy(metadata)

    validate_json_object(metadata, "metadata")

    assert metadata == original
    assert metadata["a"] is metadata["b"] is shared
    assert json.loads(json.dumps(metadata, allow_nan=False)) == metadata
