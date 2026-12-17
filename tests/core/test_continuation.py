"""Continuation declarations, fan-in sets, and refresh supersession."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta

import pytest

from llqm.core import Continuation


def make_continuation(**kwargs) -> Continuation:
    return Continuation(**{
        "job_id": "job-1", "plan_version": 0, "handler": lambda inputs: None,
        "required_task_ids": ["task-1"], "requires_common_snapshot": False,
        "stage": "estimation", **kwargs,
    })


def test_continuation_records_work_without_running_handler():
    # Construction does not fetch outputs, establish readiness, or invoke the
    # downstream callback; a fresh continuation supersedes nothing.
    calls = []
    handler = lambda inputs: calls.append(inputs)  # noqa: E731
    continuation = make_continuation(handler=handler)

    assert continuation.handler is handler
    assert calls == []
    assert continuation.supersedes_continuation_id is None
    assert continuation.technique is continuation.implementation is None
    assert continuation.expected_outputs == {}
    assert continuation.created_at.utcoffset() == timedelta(0)


def test_requires_common_snapshot_must_be_declared():
    # Whether inputs must share one calibration state decides how much work a
    # drift refresh recomputes, so the technique must state it explicitly.
    with pytest.raises(TypeError, match="requires_common_snapshot"):
        Continuation(
            job_id="job-1", plan_version=0, handler=lambda inputs: None,
            required_task_ids=["task-1"], stage="estimation",
        )


@pytest.mark.parametrize("common, required", [
    (True, ["a-2", "b-2", "c-2"]),   # e.g. ZNE: every member is recomputed
    (False, ["a-1", "b-1", "c-2"]),  # still-valid members are carried over
])
def test_refresh_creates_a_superseding_continuation(common, required):
    # A refresh never edits the old record; the new one links back to it. Which
    # members it may carry over is checked by JobContext, not by this record.
    original = make_continuation(
        required_task_ids=["a-1", "b-1", "c-1"], requires_common_snapshot=common,
    )
    refreshed = make_continuation(
        required_task_ids=required, requires_common_snapshot=common, plan_version=1,
        supersedes_continuation_id=original.continuation_id,
    )

    assert refreshed.continuation_id != original.continuation_id
    assert refreshed.supersedes_continuation_id == original.continuation_id
    assert original.required_task_ids == ("a-1", "b-1", "c-1")
    assert refreshed.required_task_ids == tuple(required)


def test_input_containers_are_detached():
    # Edits to caller-owned lists or nested metadata must not change the
    # continuation's declared fan-in set or recorded context.
    required = ["task-1", "task-2"]
    metadata = {"algorithm": {"tags": ["pec"]}}
    expected = {"estimate": "expectation_values"}
    continuation = make_continuation(
        required_task_ids=required, expected_outputs=expected, metadata=metadata,
    )
    required.clear()
    expected.clear()
    metadata["algorithm"]["tags"].clear()

    assert continuation.required_task_ids == ("task-1", "task-2")
    assert continuation.expected_outputs == {"estimate": "expectation_values"}
    assert continuation.metadata == {"algorithm": {"tags": ["pec"]}}


def test_handler_is_not_copied_truth_tested_compared_or_called():
    # Callback objects may carry opaque technique state; storing and comparing
    # continuation records must not manipulate or execute that state.
    class Handler:
        def __bool__(self):
            raise AssertionError("Handler truth-tested")

        def __deepcopy__(self, memo):
            raise AssertionError("Handler copied")

        def __eq__(self, other):
            raise AssertionError("Handler compared")

        def __call__(self, inputs):
            raise AssertionError("Handler called")

    handler = Handler()
    first, second = (make_continuation(handler=handler) for _ in range(2))
    assert first.handler is second.handler is handler
    assert first != second
    assert first.continuation_id != second.continuation_id


@pytest.mark.parametrize("field", ["handler", "required_task_ids", "requires_common_snapshot"])
def test_fields_cannot_be_reassigned(field):
    # Shallow freezing protects the handler binding and declared work set;
    # runtime completion and invocation state must be held by JobContext.
    continuation = make_continuation()
    with pytest.raises(FrozenInstanceError):
        setattr(continuation, field, None)


@pytest.mark.parametrize("kwargs, error, field", [
    ({"continuation_id": " "}, ValueError, "continuation_id"),
    ({"job_id": None}, TypeError, "job_id"),
    ({"stage": ""}, ValueError, "stage"),
    ({"technique": " "}, ValueError, "technique"),
    ({"implementation": 1}, TypeError, "implementation"),
    ({"plan_version": -1}, ValueError, "plan_version"),
    ({"created_at": datetime(2020, 1, 1)}, ValueError, "created_at"),
    ({"handler": object()}, TypeError, "handler"),
    ({"requires_common_snapshot": 1}, TypeError, "requires_common_snapshot"),
    ({"required_task_ids": []}, ValueError, "required_task_ids"),
    ({"required_task_ids": "task-1"}, TypeError, "required_task_ids"),
    ({"required_task_ids": ["t", "t"]}, ValueError, "required_task_ids"),
    ({"supersedes_continuation_id": ""}, ValueError, "supersedes_continuation_id"),
    ({"expected_outputs": {"estimate": None}}, TypeError, "expected_outputs"),
    ({"continuation_id": "c", "supersedes_continuation_id": "c"},
     ValueError, "supersedes_continuation_id"),
    ({"metadata": {"invalid": object()}}, TypeError, "metadata"),
])
def test_invalid_declarations_are_rejected(kwargs, error, field):
    # Reject malformed identities, fan-in sets, callbacks, and metadata locally;
    # checking task existence and job/plan associations requires JobContext.
    with pytest.raises(error, match=field):
        make_continuation(**kwargs)
