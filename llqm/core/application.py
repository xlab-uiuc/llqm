"""The submitted application and annotations used to plan its execution.

A frontend adapter converts the user's input into an Application, so
``program`` and ``observables`` are already in LLQM's internal representation
(Qiskit as of now). This module does not import a quantum SDK at
runtime. The classifier adds its assessment as a ``Classification``. Backend
choices, generated tasks, consumed resources, and execution attempts belong to
the JobContext.

Hints and constraints follow the LLQM Specification: optional hints steer
method selection, and the hard constraints are a fidelity floor, quantum and
classical compute budgets, a memory ceiling, and a total shot cap.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from llqm.common.types import JSONObject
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

if TYPE_CHECKING:
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp

__all__ = ["Application", "Classification", "Constraints", "Hints"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Hints:
    """Optional user choices that steer or force the pipeline's decisions.

    ``application_type`` names an application family. ``techniques``,
    ``layouts``, and ``backends`` list preferred algorithm registry entries
    for QEM techniques, layout (qubit mapping) methods, and quantum backends,
    most preferred first. A supplied hint takes precedence over the
    classifier's ranking for the same decision.
    """

    application_type: str | None = None
    techniques: Sequence[str] = ()
    layouts: Sequence[str] = ()
    backends: Sequence[str] = ()

    def __post_init__(self) -> None:
        if self.application_type is not None:
            validate_nonempty_string(self.application_type, "hints.application_type")
        for name in ("techniques", "layouts", "backends"):
            value = getattr(self, name)
            validate_identifier_sequence(value, f"hints.{name}")
            object.__setattr__(self, name, tuple(value))


@dataclass(frozen=True, slots=True, kw_only=True)
class Constraints:
    """Hard per-job limits supplied by the user.

    ``fidelity_target`` is the requested minimum in [0, 1], not a measured
    fidelity. Budgets are ceilings for the whole execution: quantum time in
    seconds, combined CPU/GPU compute time in seconds, peak memory in bytes,
    and total shots. None means unspecified; zero is a valid explicit limit.
    """

    fidelity_target: float | None = None
    quantum_time_budget_s: float | None = None
    classical_time_budget_s: float | None = None
    memory_budget_bytes: int | None = None
    shot_budget: int | None = None

    def __post_init__(self) -> None:
        if self.fidelity_target is not None:
            validate_probability(self.fidelity_target, "constraints.fidelity_target")
        for name in ("quantum_time_budget_s", "classical_time_budget_s"):
            value = getattr(self, name)
            if value is not None:
                validate_nonnegative_real(value, f"constraints.{name}")
        for name in ("memory_budget_bytes", "shot_budget"):
            value = getattr(self, name)
            if value is not None:
                validate_nonnegative_integer(value, f"constraints.{name}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Classification:
    """The classifier's assessment of an application.

    Rankings list registry keys for candidate techniques, layout (qubit
    mapping) methods, and quantum backends, best first. ``confidence`` lies in
    [0, 1] and ``method`` identifies the classification method that produced
    this assessment. ``features`` holds program features extracted from the
    circuit structure.
    """

    application_type: str | None = None
    confidence: float | None = None
    method: str | None = None
    features: JSONObject = field(default_factory=dict)
    ranked_techniques: Sequence[str] = ()
    ranked_layouts: Sequence[str] = ()
    ranked_backends: Sequence[str] = ()
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("application_type", "method"):
            value = getattr(self, name)
            if value is not None:
                validate_nonempty_string(value, f"classification.{name}")
        if self.confidence is not None:
            validate_probability(self.confidence, "classification.confidence")
        for name in ("ranked_techniques", "ranked_layouts", "ranked_backends"):
            value = getattr(self, name)
            validate_identifier_sequence(value, f"classification.{name}")
            object.__setattr__(self, name, tuple(value))
        for name in ("features", "metadata"):
            value = getattr(self, name)
            validate_json_object(value, f"classification.{name}")
            object.__setattr__(self, name, deepcopy(value))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Application:
    """A generic workload submitted to LLQM, independent of execution state.

    ``program`` is the converted circuit and ``source_format`` records what
    the user submitted (for example, ``"qiskit"`` or ``"openqasm3"``).
    ``observables`` may be empty for sampling workloads. ``parameters`` maps
    parameter names to values for binding.

    Optional ideal expectation values correspond positionally to observables
    and individual entries may be None; ``ideal_bitstring`` is a known output
    for sampling. These references are used by the Fidelity Checker and are
    never inferred here.

    Fields cannot be reassigned. The classifier's output is attached with
    ``with_classification``, which returns a new instance with the same
    ``application_id``; the classifier can be disabled if not required.
    Construction validates the record and copies its containers. Freezing is
    shallow: dictionary contents, the attached Classification's dictionaries,
    SDK payloads, and parameter values are read-only by convention and are not
    revalidated after construction.
    """

    program: QuantumCircuit = field(repr=False)
    source_format: str
    application_id: str = field(default_factory=lambda: str(uuid4()))
    name: str | None = None
    observables: Sequence[SparsePauliOp] = field(default_factory=tuple, repr=False)
    parameters: dict[str, Any] = field(default_factory=dict, repr=False)

    hints: Hints = field(default_factory=Hints)
    constraints: Constraints = field(default_factory=Constraints)

    ideal_expectation_values: Sequence[float | None] = ()
    ideal_bitstring: str | None = None

    classification: Classification | None = None
    metadata: JSONObject = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._validate()
        # Copy containers without trying to clone SDK payloads or callables.
        object.__setattr__(self, "observables", tuple(self.observables))
        object.__setattr__(self, "parameters", dict(self.parameters))
        object.__setattr__(
            self, "ideal_expectation_values", tuple(self.ideal_expectation_values)
        )
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    @property
    def effective_application_type(self) -> str | None:
        """Return the hinted family, or the classifier's family if absent."""
        if self.hints.application_type is not None:
            return self.hints.application_type
        if self.classification is not None:
            return self.classification.application_type
        return None

    def with_classification(self, classification: Classification) -> Application:
        """Return a copy of this application carrying ``classification``."""
        return replace(self, classification=classification)

    def _validate(self) -> None:
        """Check record-level invariants without interpreting quantum payloads.

        Adapters validate circuit/observable compatibility and parameter
        bindings; this does not make a workload executable.
        """
        if self.program is None:
            raise ValueError("program must not be None")
        validate_nonempty_string(self.source_format, "source_format")
        validate_nonempty_string(self.application_id, "application_id")
        if self.name is not None:
            validate_nonempty_string(self.name, "name")

        validate_sequence(self.observables, "observables")
        if any(observable is None for observable in self.observables):
            raise ValueError("observables must not contain None; use () for sampling")
        if not isinstance(self.parameters, dict):
            raise TypeError("parameters must be a dictionary keyed by parameter name")
        for key in self.parameters:
            validate_nonempty_string(key, "parameter name")

        if not isinstance(self.hints, Hints):
            raise TypeError("hints must be a Hints instance")
        if not isinstance(self.constraints, Constraints):
            raise TypeError("constraints must be a Constraints instance")

        validate_sequence(self.ideal_expectation_values, "ideal_expectation_values")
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

        if self.classification is not None and not isinstance(
            self.classification, Classification
        ):
            raise TypeError("classification must be a Classification instance")
        validate_json_object(self.metadata, "metadata")


@abstractmethod
class BaseClassifier(ABC):
    """
    Base class for all classifiers.

    Classifiers should at least implement the classify method,
    which will take an Application and return a Classification.
    """

    @abstractmethod
    def classify(self, application: Application) -> Classification:
        """Return a classification for the given application."""
        raise NotImplementedError
