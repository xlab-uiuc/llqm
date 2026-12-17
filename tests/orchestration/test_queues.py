"""Task queues as views of JobContext readiness, and the shared result queue."""

import pytest

from llqm.common.measurement import MeasurementStatus
from llqm.common.types import ResourceType
from llqm.core import (
    Application,
    Continuation,
    JobContext,
    QPUOperation,
    Task,
    TaskResult,
    TaskResultStatus,
    TaskType,
)
from llqm.orchestration.result_queue import ResultQueue
from llqm.orchestration.task_queue import TaskQueues


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def job_with_tasks():
    context = JobContext(Application(program=object(), source_format="qiskit"))
    cpu = Task(task_id="cpu", job_id=context.job_id, application_id=context.application.application_id,
               plan_version=0, task_type=TaskType(resource=ResourceType.CPU, interface="python"),
               operation=lambda: {"out": 1}, stage="prep", continuation_id="c", expected_outputs={"out": "x"})
    qpu = Task(task_id="qpu", job_id=context.job_id, application_id=context.application.application_id,
               plan_version=0, task_type=TaskType(resource=ResourceType.QPU, interface="qiskit.sampler"),
               operation=QPUOperation(circuit=object(), shots=10), stage="sample", continuation_id="c",
               expected_outputs={"meas": "counts"}, backend_id="aer")
    continuation = Continuation(continuation_id="c", job_id=context.job_id, plan_version=0,
                                handler=lambda inputs: None, required_task_ids=("cpu", "qpu"),
                                requires_common_snapshot=False, stage="collect")
    context.register(tasks=(cpu, qpu), continuations=(continuation,))
    return context


def test_readiness_comes_only_from_the_job():
    # The queues hold no tasks of their own: dispatching through JobContext
    # removes a task from every view, and an ended job contributes nothing.
    queues = TaskQueues()
    context = job_with_tasks()
    queues.add_job(context)
    assert [r.task.task_id for r in queues.ready(ResourceType.QPU)] == ["qpu"]
    assert {r.task.task_id for r in queues.ready()} == {"cpu", "qpu"}
    context.dispatch("cpu")
    assert [r.task.task_id for r in queues.ready()] == ["qpu"]
    context.terminate(context.status.FAILED, reason="stop")
    assert queues.ready() == ()


def test_queue_wait_is_observed_only_from_notification():
    # notify() right after registration starts an observed wait; a task first
    # noticed while polling has no observed start, so its wait is unavailable.
    clock = Clock()
    queues = TaskQueues(clock=clock)
    notified, polled = job_with_tasks(), job_with_tasks()
    queues.add_job(notified)
    queues.notify(notified)
    queues.add_job(polled)
    clock.now = 2.5
    entries = {(r.job.job_id, r.task.task_id): r for r in queues.ready()}
    first = entries[(notified.job_id, "cpu")]
    assert first.observed and queues.dispatched(first).value == 2.5
    assert queues.dispatched(entries[(polled.job_id, "cpu")]).status is MeasurementStatus.UNAVAILABLE
    assert queues.wait(0) is True and queues.wait(0) is False


def test_result_queue_closes_for_shutdown_but_keeps_queued_results():
    context = job_with_tasks()
    queue = ResultQueue()
    result = TaskResult(task_id="cpu", job_id=context.job_id, plan_version=0,
                        status=TaskResultStatus.FAILED, error="boom")
    queue.put(context, result)
    queue.close()
    with pytest.raises(RuntimeError, match="closed"):
        queue.put(context, result)
    assert queue.get(0).result is result and queue.get(0) is None
    other = JobContext(Application(program=object(), source_format="qiskit"))
    with pytest.raises(ValueError, match="another job"):
        ResultQueue().put(other, result)


def test_advance_requests_share_the_queue_until_it_closes():
    # A request carries no result, so the Post-processor knows to try waiting
    # continuations; after shutdown closes the queue there is nothing to advance.
    context = job_with_tasks()
    queue = ResultQueue()
    queue.request_advance(context, 1.5)
    entry = queue.get(0)
    assert (entry.job, entry.result, entry.ready_at) == (context, None, 1.5)
    queue.close()
    queue.request_advance(context, 2.0)
    assert queue.empty()
