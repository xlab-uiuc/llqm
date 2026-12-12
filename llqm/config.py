"""Runtime configuration and the builder of configured backends.

Runtime settings (backends, worker limits, polling, logging, where profiling
observations are written) are kept apart from application constraints and
technique options, which arrive with each request. A configuration is plain
JSON (or TOML) data:

.. code-block:: json

    {"backends": [
        {"id": "local", "kind": "local", "max_concurrency": 4},
        {"id": "aer", "kind": "aer"},
        {"id": "fez_sim", "kind": "aer", "device": "fake_fez"}],
     "poll_interval_s": 0.05, "recovery_timeout_s": 60,
     "observations_path": "observations.jsonl", "log_level": "WARNING"}

Backend kinds are ``local`` (in-process CPU), ``process`` (process-isolated
CPU tasks with per-task usage), ``aer`` (noiseless, fake-device, or explicit
noise model), and ``ibm`` (IBM Quantum hardware). Credentials are never part
of a configuration: an ``ibm`` backend names an environment variable
(``token_env``) or a key file (``token_file`` and optional ``token_name``)
that is read when the backend is built, and the token is not stored.
Classification is disabled; enabling it is rejected because no classifier
is implemented.
"""

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from llqm.common.types import JSONObject, JSONValue
from llqm.common.validation import (
    validate_json_object,
    validate_nonempty_string,
    validate_nonnegative_real,
)

__all__ = ["BackendSpec", "RuntimeConfig", "load_config", "build_backends", "BackendKind"]


class BackendKind(StrEnum):
    """The main kinds of backends LLQM can use.

    TODO: Too specific!
    These need to be more general, for example instead of
    ``aer`` and ``ibm`` we could have ``simulator`` and ``hardware``.
    It should not be necessary to know the vendor of the backend, only that it is real hardware.
    """

    LOCAL = "local"       # in-process CPU tasks
    PROCESS = "process"   # process-isolated CPU tasks with per-task usage
    AER = "aer"           # noiseless, fake-device, or explicit noise model
    IBM = "ibm"           # IBM Quantum hardware


@dataclass(frozen=True, slots=True, kw_only=True)
class BackendSpec:
    """One configured backend: its ID, kind, and kind-specific options."""

    backend_id: str
    kind: BackendKind
    options: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_nonempty_string(self.backend_id, "backend id")
        if self.kind not in BackendKind:
            raise ValueError(f"unknown backend kind {self.kind!r}; expected one of {list(BackendKind)}")
        validate_json_object(self.options, "backend options")
        if {"token", "apikey", "api_key"} & set(self.options):
            raise ValueError("credentials must not appear in configuration; use token_env or token_file")
        object.__setattr__(self, "options", deepcopy(self.options))


def _default_backends() -> tuple[BackendSpec, ...]:
    return (BackendSpec(backend_id="local", kind=BackendKind.LOCAL), BackendSpec(backend_id="aer", kind=BackendKind.AER))


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeConfig:
    """Settings for one LLQM runtime.

    ``observations_path`` is a JSON-lines file the Profiler appends its
    observations to, or None to keep them in memory only.
    """

    backends: Sequence[BackendSpec] = field(default_factory=_default_backends)
    poll_interval_s: float = 0.05
    recovery_timeout_s: float = 60
    observations_path: str | None = None
    log_level: str = "WARNING"
    classification: bool = False

    # Preferred backend IDs to utilize, will only choose backends in this list
    # if empty, then all backends are considered
    preferred_backend: Sequence[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        backends = tuple(self.backends)
        if any(not isinstance(b, BackendSpec) for b in backends):
            raise TypeError("backends must be BackendSpec records")
        ids = [b.backend_id for b in backends]
        if len(set(ids)) != len(ids):
            raise ValueError("backend IDs must be unique")
        object.__setattr__(self, "backends", backends)
        validate_nonnegative_real(self.poll_interval_s, "poll_interval_s")
        validate_nonnegative_real(self.recovery_timeout_s, "recovery_timeout_s")
        if self.classification:
            raise ValueError("classification is not implemented; techniques and backends are selected explicitly")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RuntimeConfig":
        """Build a configuration from parsed JSON or TOML data."""
        data = dict(data)
        unknown = set(data) - {"backends", "poll_interval_s", "recovery_timeout_s", "observations_path",
                               "log_level", "classification"}
        if unknown:
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
        specs = []
        for entry in data.pop("backends", None) or [dict(id=b.backend_id, kind=b.kind) for b in _default_backends()]:
            options: dict[str, Any] = dict(entry)
            specs.append(BackendSpec(backend_id=options.pop("id"), kind=BackendKind(options.pop("kind")), options=options))
        return cls(backends=tuple(specs), **data)

    def to_dict(self) -> JSONObject:
        """Return the configuration as JSON data (it never contains credentials)."""
        return {"backends": [{"id": b.backend_id, "kind": b.kind, **b.options} for b in self.backends],
                "poll_interval_s": self.poll_interval_s, "recovery_timeout_s": self.recovery_timeout_s,
                "observations_path": self.observations_path, "log_level": self.log_level,
                "classification": self.classification}


def load_config(path: str | Path) -> RuntimeConfig:
    """Load a JSON (``.json``) or TOML (``.toml``) runtime configuration file."""
    path = Path(path)
    if path.suffix == ".toml":
        import tomllib

        data = tomllib.loads(path.read_text())
    else:
        data = json.loads(path.read_text())
    return RuntimeConfig.from_dict(data)


def read_token(options: Mapping[str, Any]) -> str:
    """Return an IBM token from ``token_env`` or ``token_file``; never logged or stored.

    A key file holds either a top-level ``apikey`` or ``_all_keys`` entries
    ``{"name", "apikey"}`` selected by ``token_name``.
    """
    import os

    if "token_env" in options:
        token = os.environ.get(options["token_env"])
        if not token:
            raise ValueError(f"environment variable {options['token_env']} is not set")
        return token
    if "token_file" in options:
        data = json.loads(Path(options["token_file"]).read_text())
        name = options.get("token_name")
        if name is None:
            if "apikey" not in data:
                raise ValueError("token file has no top-level apikey; set token_name")
            return data["apikey"]
        for entry in data.get("_all_keys", []):
            if entry.get("name") == name:
                return entry["apikey"]
        raise ValueError(f"token file has no key named {name!r}")
    raise ValueError("an ibm backend needs token_env or token_file")


def build_backends(config: RuntimeConfig) -> tuple[Any, ...]:
    """Construct the configured adapters in configuration order."""
    adapters = []
    for spec in config.backends:
        options: dict[str, JSONValue] = dict(spec.options)
        if spec.kind == BackendKind.LOCAL:
            from llqm.backends.local import LocalAdapter

            adapters.append(LocalAdapter(backend_id=spec.backend_id, **options))
        elif spec.kind == BackendKind.PROCESS:
            from llqm.backends.process import ProcessAdapter

            adapters.append(ProcessAdapter(backend_id=spec.backend_id, **options))
        elif spec.kind == BackendKind.AER:
            from llqm.backends.ibm.aer import AerAdapter

            adapters.append(AerAdapter(backend_id=spec.backend_id, **options))
        else:
            from llqm.backends.ibm.ibm import IBMAdapter

            token = read_token(options)
            for key in ("token_env", "token_file", "token_name"):
                options.pop(key, None)
            adapters.append(IBMAdapter.from_service_options(backend_id=spec.backend_id, token=token, **options))
    return tuple(adapters)
