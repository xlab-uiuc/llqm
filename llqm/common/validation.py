"""Checks for values entering LLQM from outside: user input, config files, backends.

Each helper raises TypeError for a wrong type or ValueError for a bad value,
naming the field via ``name``. Values are never converted or modified.
"""

from collections.abc import Sequence
from datetime import datetime
from math import isfinite
from numbers import Integral, Real
from typing import Any


def validate_nonempty_string(value: Any, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty or whitespace")


def validate_finite_real(value: Any, name: str) -> None:
    """Accept ints and finite floats (including numpy scalars), not bools."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not isinstance(value, Integral) and not isfinite(value):
        raise ValueError(f"{name} must be finite")


def validate_nonnegative_real(value: Any, name: str) -> None:
    validate_finite_real(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


def validate_probability(value: Any, name: str) -> None:
    validate_finite_real(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")


def validate_nonnegative_integer(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


def validate_positive_integer(value: Any, name: str) -> None:
    validate_nonnegative_integer(value, name)
    if value == 0:
        raise ValueError(f"{name} must be positive")


def validate_json_object(value: Any, name: str) -> None:
    """Require a dict that can be written to JSON as is.

    Allowed: dicts with string keys, lists, str, int, finite float, bool, None.
    Circular or extremely deep data fails with RecursionError.
    """
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dict")
    _check_json_value(value, name)


def _check_json_value(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, int)):  # int includes bool
        return
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"{path} must be finite")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_value(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings")
            _check_json_value(item, f"{path}.{key}")
    else:
        raise TypeError(f"{path} must contain only JSON values, got {type(value).__name__}")


# TODO
# The helpers below check records that LLQM builds itself. Under the
# validate-at-boundaries rule they go away once their callers in core/ and
# backends/ are reworked.
def validate_aware_datetime(value: Any, name: str) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


def validate_sequence(value: Any, name: str) -> None:
    """Require a list-like sequence; strings and bytes do not count."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be a sequence")


def validate_identifier_sequence(value: Any, name: str) -> None:
    """Require unique non-empty strings, such as registry keys."""
    validate_sequence(value, name)
    for item in value:
        validate_nonempty_string(item, f"{name} entry")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must not contain duplicates")


def validate_identifier_mapping(value: Any, name: str) -> None:
    """Require a dict from non-empty strings to non-empty strings."""
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dictionary")
    for key, item in value.items():
        validate_nonempty_string(key, f"{name} key")
        validate_nonempty_string(item, f"{name} value")
