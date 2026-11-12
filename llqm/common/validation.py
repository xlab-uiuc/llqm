"""Reusable validation for identifiers, numeric limits, and JSON metadata.

These helpers validate without coercing or modifying their inputs. They raise
TypeError for incompatible types and ValueError for invalid values; ``name``
identifies the field in error messages. Domain-specific schemas stay with the
objects that own them.
"""

from collections.abc import Sequence
from datetime import datetime
from math import isfinite
from numbers import Integral, Real
from typing import Any

MAX_JSON_DEPTH = 100

__all__ = [
    "validate_nonempty_string",
    "validate_sequence",
    "validate_identifier_sequence",
    "validate_identifier_mapping",
    "validate_finite_real",
    "validate_nonnegative_real",
    "validate_nonnegative_integer",
    "validate_positive_integer",
    "validate_probability",
    "validate_json_object",
    "validate_aware_datetime",
]


def validate_aware_datetime(value: Any, name: str) -> None:
    """Require a datetime with a UTC offset so timestamps are comparable."""
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


def validate_nonempty_string(value: Any, name: str) -> None:
    """Require a string containing at least one non-whitespace character."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty or whitespace")


def validate_sequence(value: Any, name: str) -> None:
    """Require a sequence, excluding strings and bytes-like objects."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be a sequence")


def validate_identifier_sequence(value: Any, name: str) -> None:
    """Require a sequence of unique non-empty strings, such as registry keys."""
    validate_sequence(value, name)
    for item in value:
        validate_nonempty_string(item, f"{name} entry")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must not contain duplicates")


def validate_identifier_mapping(value: Any, name: str) -> None:
    """Require a dictionary from non-empty string keys to non-empty strings."""
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dictionary")
    for key, item in value.items():
        validate_nonempty_string(key, f"{name} key")
        validate_nonempty_string(item, f"{name} value")


def validate_finite_real(value: Any, name: str) -> None:
    """Require a finite real number, excluding booleans.

    Integers are always finite, however large; only floating-point values
    are checked for NaN and infinity.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if isinstance(value, Integral):
        return
    try:
        finite = isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be finite")


def validate_nonnegative_real(value: Any, name: str) -> None:
    """Require a finite real number greater than or equal to zero."""
    validate_finite_real(value, name)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


def validate_nonnegative_integer(value: Any, name: str) -> None:
    """Require a nonnegative integer, excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")


def validate_positive_integer(value: Any, name: str) -> None:
    """Require an integer greater than zero, excluding booleans."""
    validate_nonnegative_integer(value, name)
    if value == 0:
        raise ValueError(f"{name} must be positive")


def validate_probability(value: Any, name: str) -> None:
    """Require a finite real number in the inclusive interval [0, 1]."""
    validate_finite_real(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")


def validate_json_object(value: Any, name: str) -> None:
    """Reject lossy JSON coercions, non-finite numbers, and circular data.

    Containers must be plain ``dict`` or ``list`` at every level. This keeps
    metadata as JSON data without retaining subclass behavior when records
    copy it. Convert containers such as ``OrderedDict`` or ``defaultdict``
    explicitly before passing them in, including any nested containers.
    Validation does not convert or freeze values; stored metadata remains
    read-only by convention.

    Nesting deeper than ``MAX_JSON_DEPTH`` is rejected with ValueError, since
    records deep-copy their JSON after validating it.
    """
    if type(value) is not dict:
        raise TypeError(f"{name} must be a JSON object (plain dict; subclasses are not supported)")

    # Iterative depth-first walk; ``active`` holds containers on the current
    # path, so shared (non-circular) values are allowed.
    active: set[int] = set()
    stack: list[tuple[Any, str, int, bool]] = [(value, name, 0, False)]
    while stack:
        item, path, depth, leaving = stack.pop()
        if leaving:
            active.discard(id(item))
            continue
        if item is None or type(item) in (str, bool, int):
            continue
        if type(item) is float:
            if not isfinite(item):
                raise ValueError(f"{path} must be finite")
            continue
        if type(item) not in (dict, list):
            if isinstance(item, (dict, list)):
                raise TypeError(f"{path} must use a plain dict or list; subclasses are not supported")
            raise TypeError(f"{path} must contain only JSON values")
        if depth > MAX_JSON_DEPTH:
            raise ValueError(f"{name} nests deeper than {MAX_JSON_DEPTH} levels")
        if id(item) in active:
            raise ValueError(f"{path} contains circular JSON data")
        active.add(id(item))
        stack.append((item, path, depth, True))
        if type(item) is dict:
            children = []
            for key, child in item.items():
                if not isinstance(key, str):
                    raise TypeError(f"{path} keys must be strings")
                children.append((child, f"{path}.{key}", depth + 1, False))
        else:
            children = [(child, f"{path}[{index}]", depth + 1, False) for index, child in enumerate(item)]
        stack.extend(reversed(children))
