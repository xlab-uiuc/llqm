"""Shared data types independent of LLQM's domain objects."""

type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]
type JSONObject = dict[str, JSONValue]

__all__ = ["JSONObject", "JSONValue"]
