"""Application contracts used by frontend adapters and the classifier."""

import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from llqm.core import Application, Classification, Constraints, Hints


def make_application(**kwargs) -> Application:
    return Application(**{"program": object(), "source_format": "qiskit", **kwargs})


def test_minimal_application_has_no_invented_hints_constraints_or_reference():
    # A minimal submission leaves optional decisions and benchmark references
    # unspecified rather than inventing constraints or classification results.
    app = make_application()

    assert app.observables == ()
    assert app.hints == Hints()
    assert app.constraints == Constraints()
    assert app.ideal_expectation_values == ()
    assert app.ideal_bitstring is None
    assert app.classification is None
    assert app.effective_application_type is None


def test_source_format_is_required():
    # Every application must retain the format of the original user input,
    # even after an adapter has converted its program to the internal format.
    with pytest.raises(TypeError, match="source_format"):
        Application(program=object())


def test_opaque_payloads_are_neither_inspected_nor_copied():
    # Constructing and enriching a record must preserve SDK payload identity;
    # the sentinels fail if either operation deep-copies or truth-tests a payload.
    class Payload:
        def __bool__(self):
            raise AssertionError("Payload truth value must not be inspected")

        def __deepcopy__(self, memo):
            raise AssertionError("Opaque payload must not be copied")

    program, observable, parameter = Payload(), Payload(), Payload()
    app = make_application(
        program=program, observables=(observable,), parameters={"theta": parameter}
    ).with_classification(Classification())

    assert app.program is program
    assert app.observables[0] is observable
    assert app.parameters["theta"] is parameter


def test_constructors_detach_caller_containers():
    # Mutating caller-owned containers after construction must not change the
    # application's inputs, hints, metadata, or attached classification data.
    observables, parameters = [object()], {"theta": 0.5}
    metadata = {"experiment": {"tags": ["baseline"]}}
    backends, ranked, features = ["ibm_fez"], ["zne"], {"gates": 10}
    app = make_application(
        observables=observables, parameters=parameters, metadata=metadata,
        hints=Hints(backends=backends),
    ).with_classification(Classification(ranked_techniques=ranked, features=features))

    observables.clear()
    parameters["theta"] = 3
    metadata["experiment"]["tags"].append("modified")
    backends.append("ibm_torino")
    ranked.append("pec")
    features["gates"] = 20

    assert len(app.observables) == 1
    assert app.parameters == {"theta": 0.5}
    assert app.metadata == {"experiment": {"tags": ["baseline"]}}
    assert app.hints.backends == ("ibm_fez",)
    assert app.classification.ranked_techniques == ("zne",)
    assert app.classification.features == {"gates": 10}


def test_applications_receive_distinct_ids():
    # Jobs, tasks, and the Profiler refer to an application only by its ID.
    assert make_application().application_id != make_application().application_id


@pytest.mark.parametrize("record, field", [
    (make_application(), "constraints"),
    (Hints(), "techniques"),
    (Constraints(), "shot_budget"),
    (Classification(), "confidence"),
])
def test_records_are_frozen(record, field):
    # Frozen dataclasses reject field reassignment. This checks the outer
    # record only, not whether dictionaries stored inside it are immutable.
    with pytest.raises(FrozenInstanceError):
        setattr(record, field, None)


def test_with_classification_returns_a_new_record_and_leaves_the_original():
    # Classification produces a distinct record while preserving application
    # identity and supplied details; the original remains unclassified.
    app = make_application(name="vqe-h2")
    classification = Classification(application_type="vqe", confidence=0.9)

    classified = app.with_classification(classification)

    assert classified is not app
    assert app.classification is None
    assert classified.classification is classification
    assert classified.application_id == app.application_id
    assert classified.name == app.name


@pytest.mark.parametrize("hinted, inferred, expected", [
    ("chemistry.vqe", "generic", "chemistry.vqe"),
    (None, "ising", "ising"),
    (None, None, None),
])
def test_hinted_family_takes_precedence_over_classifier(hinted, inferred, expected):
    # An explicit family hint wins over inference; without a hint, use the
    # inferred family or retain an unknown type when neither is supplied.
    app = make_application(hints=Hints(application_type=hinted)).with_classification(
        Classification(application_type=inferred)
    )
    assert app.effective_application_type == expected


def test_zero_limits_and_nonpositive_reference_values_are_preserved():
    # Zero budgets and zero/negative expectation values are meaningful inputs,
    # whereas None marks an unknown reference; none should be replaced by defaults.
    constraints = Constraints(
        fidelity_target=0.0, quantum_time_budget_s=0, classical_time_budget_s=0,
        memory_budget_bytes=0, shot_budget=0,
    )
    app = make_application(
        observables=(object(), object(), object()), constraints=constraints,
        ideal_expectation_values=[0.0, -3.5, None], ideal_bitstring="00",
    )
    assert app.constraints.fidelity_target == app.constraints.shot_budget == 0
    assert app.ideal_expectation_values == (0.0, -3.5, None)
    assert app.ideal_bitstring == "00"


@pytest.mark.parametrize("field, value, error", [
    ("fidelity_target", 1.01, ValueError),
    ("quantum_time_budget_s", -0.1, ValueError),
    ("classical_time_budget_s", float("inf"), ValueError),
    ("memory_budget_bytes", -1, ValueError),
    ("shot_budget", 1.5, TypeError),
])
def test_constraints_validate_each_limit(field, value, error):
    # Exercise each constraint field to verify that it applies the appropriate
    # shared range/type validator and identifies the invalid limit in its error.
    with pytest.raises(error, match=f"constraints.{field}"):
        Constraints(**{field: value})


@pytest.mark.parametrize("kwargs, error, field", [
    ({"application_type": " "}, ValueError, "application_type"),
    ({"techniques": "zne"}, TypeError, "techniques"),
    ({"layouts": ["sabre", "sabre"]}, ValueError, "layouts"),
    ({"backends": [""]}, ValueError, "backends"),
])
def test_hints_validate_family_and_preference_lists(kwargs, error, field):
    # Family hints and ordered preference lists must contain usable registry
    # identifiers, without duplicate entries or a string masquerading as a list.
    with pytest.raises(error, match=f"hints.{field}"):
        Hints(**kwargs)


@pytest.mark.parametrize("kwargs, error, field", [
    ({"application_type": 3}, TypeError, "application_type"),
    ({"confidence": -0.1}, ValueError, "confidence"),
    ({"confidence": True}, TypeError, "confidence"),
    ({"method": ""}, ValueError, "method"),
    ({"ranked_techniques": ["zne", "zne"]}, ValueError, "ranked_techniques"),
    ({"features": {"invalid": object()}}, TypeError, "features"),
    ({"metadata": {"invalid": float("nan")}}, ValueError, "metadata"),
])
def test_classification_validates_its_fields(kwargs, error, field):
    # Classifier output must satisfy its schema: valid identifiers, confidence,
    # unique rankings, and JSON-compatible features and metadata.
    with pytest.raises(error, match=f"classification.{field}"):
        Classification(**kwargs)


@pytest.mark.parametrize("kwargs, error", [
    ({"program": None}, ValueError),
    ({"source_format": " "}, ValueError),
    ({"application_id": ""}, ValueError),
    ({"parameters": {1: 0.5}}, TypeError),
    ({"observables": "ZZ"}, TypeError),
    ({"observables": (None,)}, ValueError),
    ({"observables": (object(),), "ideal_expectation_values": (1, 2)}, ValueError),
    ({"observables": (object(),), "ideal_expectation_values": (float("inf"),)}, ValueError),
    ({"ideal_bitstring": "0x0"}, ValueError),
    ({"hints": {"application_type": "vqe"}}, TypeError),
    ({"constraints": {"shot_budget": 10}}, TypeError),
    ({"classification": {"application_type": "vqe"}}, TypeError),
    ({"metadata": {"invalid": object()}}, TypeError),
])
def test_invalid_application_records_are_rejected(kwargs, error):
    # Reject malformed application records, including mismatched references and
    # dictionaries supplied in place of the typed hints/constraints/assessment.
    with pytest.raises(error):
        make_application(**kwargs)


def test_core_import_does_not_require_a_quantum_sdk_or_site_packages():
    # A fresh interpreter without site-packages must import every core record;
    # SDK conversion and SDK-specific validation belong to frontend/backend adapters.
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [sys.executable, "-I", "-S", "-c",
         "import sys; sys.path.insert(0, sys.argv[1]); "
         "from llqm.core import Application; "
         "Application(program='opaque program', source_format='openqasm3'); "
         "assert not any(name.split('.')[0] in "
         "('qiskit', 'cirq', 'mitiq', 'cupy', 'cuda', 'qem_profiler') "
         "for name in sys.modules)", str(root)],
        check=True, capture_output=True, text=True,
    )


def test_with_classification_requires_a_classification():
    # Passing None must not silently remove an existing classification.
    with pytest.raises(TypeError, match="Classification"):
        make_application().with_classification(None)
