"""Small shared types used across LLQM modules."""

from enum import StrEnum


class ResourceType(StrEnum):
    """The main hardware a task needs; decides which task queue it joins."""

    CPU = "cpu"
    GPU = "gpu"
    QPU = "qpu"

# JSON-compatible data, e.g. metadata that is written to result files.
type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
type JSONObject = dict[str, JSONValue]
