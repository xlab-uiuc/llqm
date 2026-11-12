"""Shared data types independent of LLQM's domain objects."""

from enum import StrEnum


class ResourceType(StrEnum):
    """Primary compute resource used for routing and capability matching."""

    CPU = "cpu"
    GPU = "gpu"
    QPU = "qpu"


# JSON validators require plain built-in containers, including nested values.
type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
type JSONObject = dict[str, JSONValue]

__all__ = ["JSONObject", "JSONValue", "ResourceType"]
