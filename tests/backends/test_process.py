"""Process-isolated CPU tasks report attributable CPU time and peak memory."""

from functools import partial
import subprocess
import sys

from llqm.backends.base import PYTHON_CPU
from llqm.backends.process import PROCESS_ISOLATED, ProcessAdapter
from llqm.common.measurement import MeasurementStatus
from llqm.core import ResourceRequirements, Task


def burn(seconds):
    import time

    end = time.process_time() + seconds
    total = 0
    while time.process_time() < end:
        total += 1
    return {"out": total}


def allocate(megabytes):
    block = bytearray(megabytes * 1024 * 1024)
    return {"out": len(block)}


def spawn_child():
    subprocess.run([sys.executable, "-c", "sum(range(10**6))"], check=True)
    return {"out": 1}


def task(operation, capabilities=(PROCESS_ISOLATED,)):
    return Task(job_id="j", application_id="a", plan_version=0, task_type=PYTHON_CPU, operation=operation,
                stage="s", continuation_id="c", expected_outputs={"out": "x"},
                resources=ResourceRequirements(capabilities=capabilities))


def test_cpu_time_and_peak_memory_are_observed_per_task():
    adapter = ProcessAdapter(max_workers=2)
    try:
        assert adapter.description.supports(task(partial(burn, 0.2)))
        report = adapter.submit(task(partial(burn, 0.3)), {}).result(timeout=60)
        assert report.usage.cpu_time_s.status is MeasurementStatus.OBSERVED
        assert 0.25 <= report.usage.cpu_time_s.value < 2
        small = adapter.submit(task(partial(allocate, 1)), {}).result(timeout=60).usage.peak_memory_bytes
        large = adapter.submit(task(partial(allocate, 200)), {}).result(timeout=60).usage.peak_memory_bytes
        assert small.status is large.status is MeasurementStatus.OBSERVED
        assert large.value - small.value > 150 * 1024 * 1024
        # Child processes are charged CPU time but make the worker's peak memory incomplete.
        child = adapter.submit(task(spawn_child), {}).result(timeout=60)
        assert child.usage.peak_memory_bytes.status is MeasurementStatus.UNAVAILABLE
        assert child.metadata["children_cpu_time_s"] > 0
    finally:
        adapter.shutdown()


def test_unpicklable_operations_are_rejected_at_submission():
    adapter = ProcessAdapter(max_workers=1)
    try:
        try:
            adapter.submit(task(lambda: {"out": 1}), {})
        except TypeError as exc:
            assert "picklable" in str(exc)
        else:
            raise AssertionError("expected a TypeError")
    finally:
        adapter.shutdown()


def die():
    import os

    os._exit(1)


def test_a_crashed_worker_does_not_break_later_tasks():
    from concurrent.futures.process import BrokenProcessPool

    import pytest

    adapter = ProcessAdapter(max_workers=1)
    try:
        with pytest.raises(BrokenProcessPool):
            adapter.submit(task(die), {}).result(timeout=60)
        assert adapter.submit(task(partial(allocate, 1)), {}).result(timeout=60).outputs["out"] == 1024 * 1024
    finally:
        adapter.shutdown()
