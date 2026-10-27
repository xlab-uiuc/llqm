"""The submitted application and annotations used to plan its execution.

This module deliberately does not import a quantum SDK. Frontend adapters own
program/observable conversion and domain-specific validation; the classifier
adds knowledge about the submitted workload. Backend choices, generated tasks,
consumed resources, and execution attempts belong to the eventual JobContext.

The payload and optional benchmark references build on ``GeneratedProblem`` in
qem_profiler. Constraints follow the LLQM paper's Overview: a fidelity floor,
quantum and classical compute budgets, a memory ceiling, and a total shot cap.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from llqm.common.types import JSONObject
from llqm.common.validation import (
    validate_finite_real,
    validate_json_object,
    validate_nonempty_string,
    validate_nonnegative_integer,
    validate_nonnegative_real,
    validate_probability,
)

__all__ = ["Application"]


@dataclass(kw_only=True, slots=True, eq=False)
class Application:
    """A generic workload submitted to LLQM, independent of execution state.

    ``program`` is an opaque, non-None payload, such as a circuit object or
    OpenQASM source. ``program_format`` optionally identifies its representation
    to adapters (for example, ``"qiskit"`` or ``"openqasm3"``). No conversion or
    circuit inspection takes place here.

    ``observables`` contains zero or more opaque observable payloads. An empty
    tuple supports sampling workloads. Wrap a single observable in a tuple,
    including when that observable is itself a dictionary of Pauli coefficients.
    ``parameters`` maps parameter names to adapter-defined values; these values
    and the program/observables need not be JSON serializable.

    ``application_type`` preserves the user-supplied family identifier. A
    classifier can annotate ``classification`` with an inferred
    ``application_type``, an optional ``confidence`` in [0, 1], and additional
    JSON information such as features and ranked technique/backend candidates.
    Candidate identifiers and their schemas are owned by the classifier and
    registries, not hard-coded here. ``effective_application_type`` prefers the
    supplied type without discarding the classifier's independent assessment.

    ``fidelity_target`` is a requested minimum in [0, 1], not measured fidelity.
    Resource budgets are per-execution ceilings for JobContext to account for:
    quantum time in seconds, combined CPU/GPU compute time in seconds, peak
    memory in bytes, and total shots across the execution. They are not per-task
    allocations or a repetition count. None means unspecified; zero is a valid
    explicit limit. No default budget or fidelity guarantee is assumed.

    Optional ideal expectation values correspond positionally to observables;
    an empty tuple means none are supplied, and individual entries may be None.
    Ideal values may be zero or negative. ``ideal_bitstring`` is an optional
    known output for benchmark sampling. Neither is inferred or computed here.

    Construction validates this record and copies JSON annotations, the
    parameter mapping, and the observable/reference containers. Opaque payloads
    and parameter values are retained by reference. Treat those payloads as
    read-only after submission: transformations should produce artifacts or a
    new Application with appropriate benchmark references and annotations.

    The record remains mutable for enrichment. Use ``set_classification`` for
    validated classifier updates and ``validate`` after other direct edits,
    before admission. JobContext will own execution-time constraint enforcement.
    Full program serialization and resource enforcement are outside this class.

    Example::

        application = Application(
            program=circuit,
            program_format="qiskit",
            observables=(hamiltonian,),
            parameters={"theta": 0.25},
            application_type="vqe",
            fidelity_target=0.8,
            shot_budget=100_000,
            metadata={"experiment": "layout-comparison"},
        )
        application.set_classification({
            "application_type": "vqe",
            "confidence": 0.9,
            "ranked_techniques": ["zne", "pec"],
        })
    """

    program: Any = field(repr=False)
    application_id: str = field(default_factory=lambda: str(uuid4()))
    name: str | None = None
    program_format: str | None = None
    observables: Sequence[Any] = field(default_factory=tuple, repr=False)
    parameters: dict[str, Any] = field(default_factory=dict, repr=False)
    application_type: str | None = None

    fidelity_target: float | None = None
    quantum_time_budget_s: float | None = None
    classical_time_budget_s: float | None = None
    memory_budget_bytes: int | None = None
    shot_budget: int | None = None

    ideal_expectation_values: Sequence[float | None] = field(default_factory=tuple)
    ideal_bitstring: str | None = None

    classification: JSONObject = field(default_factory=dict)
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()
        # Copy containers without trying to clone SDK payloads or callables.
        self.observables = tuple(self.observables)
        self.parameters = dict(self.parameters)
        self.ideal_expectation_values = tuple(self.ideal_expectation_values)
        self.classification = deepcopy(self.classification)
        self.metadata = deepcopy(self.metadata)

    @property
    def effective_application_type(self) -> str | None:
        """Return the supplied family, or the classifier's family if absent."""
        if self.application_type is not None:
            return self.application_type
        inferred = self.classification.get("application_type")
        return inferred if isinstance(inferred, str) else None

    def set_classification(self, classification: JSONObject) -> None:
        """Replace classifier annotations without overwriting supplied inputs.

        Replacement avoids retaining stale rankings from an earlier assessment.
        Invalid updates leave the existing annotations untouched.
        """
        _validate_classification(classification)
        self.classification = deepcopy(classification)

    def validate(self) -> None:
        """Check record-level invariants without interpreting quantum payloads.

        Raises TypeError for incompatible types and ValueError for invalid
        values. Adapters must validate circuit/observable compatibility and
        parameter bindings; this method does not make a workload executable.
        """
        if self.program is None:
            raise ValueError("program must not be None")
        validate_nonempty_string(self.application_id, "application_id")
        for name in ("name", "program_format", "application_type"):
            value = getattr(self, name)
            if value is not None:
                validate_nonempty_string(value, name)

        if not isinstance(self.observables, Sequence) or isinstance(
            self.observables, (str, bytes, bytearray)
        ):
            raise TypeError("observables must be a sequence of observable payloads")
        if any(observable is None for observable in self.observables):
            raise ValueError("observables must not contain None; use () for sampling")
        if not isinstance(self.parameters, dict):
            raise TypeError("parameters must be a dictionary keyed by parameter name")
        for key in self.parameters:
            validate_nonempty_string(key, "parameter name")

        if self.fidelity_target is not None:
            validate_probability(self.fidelity_target, "fidelity_target")
        for name in ("quantum_time_budget_s", "classical_time_budget_s"):
            value = getattr(self, name)
            if value is not None:
                validate_nonnegative_real(value, name)
        for name in ("memory_budget_bytes", "shot_budget"):
            value = getattr(self, name)
            if value is not None:
                validate_nonnegative_integer(value, name)

        if not isinstance(self.ideal_expectation_values, Sequence) or isinstance(
            self.ideal_expectation_values, (str, bytes, bytearray)
        ):
            raise TypeError("ideal_expectation_values must be a sequence of reference values")
        if self.ideal_expectation_values:
            if len(self.ideal_expectation_values) != len(self.observables):
                raise ValueError("ideal_expectation_values must match observables in length")
            for value in self.ideal_expectation_values:
                if value is not None:
                    validate_finite_real(value, "ideal expectation value")
        if self.ideal_bitstring is not None:
            validate_nonempty_string(self.ideal_bitstring, "ideal_bitstring")
            if set(self.ideal_bitstring) - {"0", "1"}:
                raise ValueError("ideal_bitstring must contain only '0' and '1'")

        _validate_classification(self.classification)
        validate_json_object(self.metadata, "metadata")


def _validate_classification(value: JSONObject) -> None:
    validate_json_object(value, "classification")
    family = value.get("application_type")
    if family is not None:
        validate_nonempty_string(family, "classification.application_type")
    confidence = value.get("confidence")
    if confidence is not None:
        validate_probability(confidence, "classification.confidence")
