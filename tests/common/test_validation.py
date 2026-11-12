"""Shared validators tested independently of LLQM application objects."""

import json
from collections import OrderedDict, defaultdict
from copy import deepcopy
from datetime import UTC, datetime, timedelta, timezone, tzinfo

import pytest

from llqm.common.types import JSONObject, JSONValue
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


@pytest.mark.parametrize("zone", [UTC, timezone(timedelta(hours=5, minutes=30))])
def test_aware_datetime_accepts_utc_and_other_offsets(zone):
    # Any explicit UTC offset allows chronological comparisons; callers do not
    # have to normalize their timestamps to UTC before validation.
    validate_aware_datetime(datetime(2020, 1, 1, tzinfo=zone), "timestamp")


@pytest.mark.parametrize("value, error", [
    ("2020-01-01T00:00:00Z", TypeError), (None, TypeError),
    (datetime(2020, 1, 1), ValueError),
])
def test_aware_datetime_rejects_missing_offsets_and_wrong_types(value, error):
    # Strings are not silently parsed and naive datetimes cannot be used as
    # globally comparable calibration or artifact timestamps.
    with pytest.raises(error, match="timestamp"):
        validate_aware_datetime(value, "timestamp")


def test_aware_datetime_rejects_timezone_without_offset():
    # A tzinfo object alone does not guarantee awareness: custom timezones
    # returning no UTC offset still leave a datetime ambiguous.
    class UnknownOffset(tzinfo):
        def utcoffset(self, dt):
            return None

    with pytest.raises(ValueError, match="timestamp"):
        validate_aware_datetime(datetime(2020, 1, 1, tzinfo=UnknownOffset()), "timestamp")


@pytest.mark.parametrize("validator, value", [
    (validate_nonempty_string, " name "),
    (validate_sequence, []),
    (validate_sequence, ()),
    (validate_identifier_sequence, ()),
    (validate_identifier_sequence, ["zne", "pec"]),
    (validate_identifier_mapping, {}),
    (validate_identifier_mapping, {"left": "a-1", "right": "a-1"}),
    (validate_finite_real, -3.5),
    (validate_nonnegative_real, 0),
    (validate_nonnegative_integer, 0),
    (validate_positive_integer, 1),
    (validate_probability, 0),
    (validate_probability, 1),
])
def test_valid_values_and_boundaries_are_accepted(validator, value):
    # Exercise valid inputs and inclusive boundaries, including empty sequences,
    # zero budgets, and the endpoints of the probability interval.
    validator(value, "field")


@pytest.mark.parametrize("value, error", [
    (None, TypeError), (3, TypeError), ("", ValueError), (" \t\n", ValueError),
])
def test_nonempty_string_rejects_invalid_values(value, error):
    # Distinguish incompatible types from empty or whitespace-only strings,
    # and preserve the caller's field name in the diagnostic.
    with pytest.raises(error, match="field"):
        validate_nonempty_string(value, "field")


@pytest.mark.parametrize("value", [
    "ab", b"ab", bytearray(b"ab"), memoryview(b"ab"), {"a": 1}, {"a"}, None,
])
def test_sequence_rejects_strings_and_non_sequences(value):
    # Text, byte strings, mappings, sets, and None must not be interpreted as
    # ordered collections of payloads or registry identifiers.
    with pytest.raises(TypeError, match="field"):
        validate_sequence(value, "field")


@pytest.mark.parametrize("value, error", [
    ("zne", TypeError), (["zne", ""], ValueError), (["zne", 1], TypeError),
    (["zne", "zne"], ValueError),
])
def test_identifier_sequence_rejects_invalid_entries_and_duplicates(value, error):
    # Registry preference lists require a proper sequence of unique, nonempty
    # string identifiers; invalid entries must fail before use by consumers.
    with pytest.raises(error, match="field"):
        validate_identifier_sequence(value, "field")


@pytest.mark.parametrize("value, error", [
    ([("a", "b")], TypeError), ({1: "b"}, TypeError), ({"": "b"}, ValueError),
    ({"a": None}, TypeError), ({"a": " "}, ValueError),
])
def test_identifier_mapping_rejects_non_string_or_empty_entries(value, error):
    # Name-to-identifier maps (input references, expected outputs) need
    # nonempty string keys and values; values may repeat.
    with pytest.raises(error, match="field"):
        validate_identifier_mapping(value, "field")


@pytest.mark.parametrize("value, error", [
    (float("nan"), ValueError), (float("inf"), ValueError),
    (True, TypeError), ("1", TypeError), (1j, TypeError),
])
def test_finite_real_rejects_nonfinite_or_nonnumeric_values(value, error):
    # Numeric fields must reject NaN/infinity, booleans, numeric strings, and
    # complex values rather than silently coercing them into real numbers.
    with pytest.raises(error, match="field"):
        validate_finite_real(value, "field")


@pytest.mark.parametrize("validator, value", [
    (validate_nonnegative_real, -0.1),
    (validate_probability, -0.1),
    (validate_probability, 1.01),
])
def test_bounded_reals_reject_out_of_range_values(validator, value):
    # Nonnegative fields reject negatives, and probability fields additionally
    # enforce an upper bound of one.
    with pytest.raises(ValueError, match="field"):
        validator(value, "field")


@pytest.mark.parametrize("value, error", [
    (-1, ValueError), (1.5, TypeError), (True, TypeError),
])
def test_nonnegative_integer_rejects_invalid_values(value, error):
    # Counts cannot be negative or fractional, and True must not be accepted
    # as an integer count simply because bool is an int subclass.
    with pytest.raises(error, match="field"):
        validate_nonnegative_integer(value, "field")


@pytest.mark.parametrize("value, error", [
    (0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError),
])
def test_positive_integer_rejects_zero_and_invalid_counts(value, error):
    # Executable shot counts and CPU allocations require a positive integer;
    # zero, fractions, and booleans must not silently become valid requests.
    with pytest.raises(error, match="field"):
        validate_positive_integer(value, "field")


@pytest.mark.parametrize("value, error", [
    ([], TypeError), ({1: "lossy key"}, TypeError), ({"value": (1, 2)}, TypeError),
    ({"value": object()}, TypeError), ({"value": 1j}, TypeError),
    ({"nested": [{"value": float("nan")}]}, ValueError),
])
def test_json_object_rejects_non_json_data(value, error):
    # Require an object with string keys and JSON-compatible nested values;
    # reject values that would need lossy coercion or nonstandard JSON numbers.
    with pytest.raises(error, match="metadata"):
        validate_json_object(value, "metadata")


def test_json_object_rejects_circular_data():
    # A self-referencing dictionary cannot be serialized as JSON and must raise
    # a clear validation error rather than recurse indefinitely.
    circular = {}
    circular["self"] = circular
    with pytest.raises(ValueError, match="circular"):
        validate_json_object(circular, "metadata")


def test_json_object_accepts_shared_nested_values_without_modifying_them():
    # Reusing a nested value in two branches is valid JSON, not a cycle.
    # Validation must leave both the data and its existing aliases untouched.
    shared: JSONValue = [1, {"enabled": True}]
    metadata: JSONObject = {"a": shared, "b": shared, "none": None, "value": 1.25}
    original = deepcopy(metadata)

    validate_json_object(metadata, "metadata")

    assert metadata == original
    assert metadata["a"] is metadata["b"] is shared
    assert json.loads(json.dumps(metadata, allow_nan=False)) == metadata


class CustomDict(dict):
    pass


class CustomList(list):
    pass


@pytest.mark.parametrize("container", [OrderedDict, lambda: defaultdict(int), CustomDict, CustomList])
@pytest.mark.parametrize("location", ["root", "nested", "inside_list"])
def test_json_object_rejects_container_subclasses(container, location):
    # The plain-container contract applies at every level, even to subclasses
    # whose current contents would serialize successfully as JSON.
    value = container()
    if location == "nested":
        value = {"a": value}
    elif location == "inside_list":
        value = {"a": [value]}
    with pytest.raises(TypeError, match="plain .*subclasses are not supported") as error:
        validate_json_object(value, "metadata")
    path = {"root": "metadata", "nested": "metadata.a", "inside_list": "metadata.a[0]"}[location]
    assert str(error.value).startswith(path + " ")


def test_json_object_accepts_explicitly_converted_containers():
    # Callers can preserve their data and insertion order by explicitly
    # converting each container to its plain built-in representation.
    original = OrderedDict([("counts", defaultdict(int, {"00": 3})), ("labels", CustomList(["sample"]))])
    metadata = dict(original)
    metadata["counts"] = dict(original["counts"])
    metadata["labels"] = list(original["labels"])

    validate_json_object(metadata, "metadata")

    assert list(metadata) == ["counts", "labels"]
    assert json.loads(json.dumps(metadata)) == {"counts": {"00": 3}, "labels": ["sample"]}
    assert isinstance(original["counts"], defaultdict)


def test_json_object_limits_nesting_depth_with_a_value_error():
    # Records deep-copy their JSON, so very deep nesting must fail cleanly.
    from llqm.common.validation import MAX_JSON_DEPTH
    nested = current = {}
    for _ in range(MAX_JSON_DEPTH + 5):
        current["x"] = {}
        current = current["x"]
    with pytest.raises(ValueError, match="nests deeper"):
        validate_json_object(nested, "metadata")


def test_large_integers_are_finite():
    validate_finite_real(10**400, "field")
