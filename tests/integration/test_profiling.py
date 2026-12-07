"""Profiling observations from real runs: correlation, failures, and export."""

import json

import pytest
from qiskit import QuantumCircuit

from llqm.backends.adapter import PooledAdapter
from llqm.backends.base import QISKIT_SAMPLER, BackendDescription
from llqm.backends.ibm.aer import AerAdapter
from llqm.backends.local import LocalAdapter
from llqm.backends.process import ProcessAdapter
from llqm.core import Hints, JobStatus
from llqm.frontends.qiskit import QiskitFrontend
from llqm.master import LLQMMaster
from llqm.profiler.profile import Profiler

pytestmark = pytest.mark.aer


class BrokenQPU(PooledAdapter):
    """A sampler backend whose executions always fail."""

    def __init__(self):
        super().__init__(max_concurrency=1, thread_name_prefix="broken")
        self._description = BackendDescription(backend_id="broken", provider="test", task_types=(QISKIT_SAMPLER,),
                                               num_qubits=5)

    @property
    def description(self):
        return self._description

    def _execute(self, task, inputs):
        raise RuntimeError("device offline")


def application(backend):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return QiskitFrontend().convert(qc, observables=["ZZ", "XX"], name="bell",
                                    hints=Hints(techniques=("unmitigated",), backends=(backend,)))


def test_observations_correlate_with_tasks_runs_and_outcome(tmp_path):
    path = tmp_path / "observations.jsonl"
    profiler = Profiler(path)
    with LLQMMaster(backends=[ProcessAdapter(max_workers=1), AerAdapter()], profiler=profiler) as master:
        job = master.run(application("aer"), technique_options={"shots": 500, "seed": 1}, timeout=120)
    assert job.status is JobStatus.COMPLETED
    tasks = profiler.observations(job_id=job.job_id, kind="task")
    runs = profiler.observations(job_id=job.job_id, kind="continuation")
    (outcome,) = profiler.observations(job_id=job.job_id, kind="outcome")
    assert {o["subject_id"] for o in tasks} == set(job.tasks)
    assert {o["report_id"] for o in runs} == set(job.continuation_runs)
    assert outcome["status"] == "completed" and outcome["application_name"] == "bell"
    for observation in tasks:
        task = job.tasks[observation["subject_id"]]
        # The layout, placement and QEM decisions precede the technique, so they name none.
        technique = None if task.stage in ("layout_selection", "placement_selection", "qem_selection") else "unmitigated"
        assert observation["stage"] == task.stage and observation["technique"] == technique
        assert observation["configuration"] == task.configuration
        if observation["task_type"] == "qpu/qiskit.sampler":
            assert observation["requested_shots"] == 500 and observation["circuit"]["num_qubits"] >= 2
            assert observation["usage"]["shots"] == {"value": 500, "status": "observed"}
            assert observation["usage"]["quantum_time_s"]["status"] == "unavailable"
        else:
            # The preparation ran in an isolated process, so its CPU time is attributable.
            assert observation["backend_id"] == "local-process"
            assert observation["usage"]["cpu_time_s"]["status"] == "observed"
    # The JSON-lines file holds the same records, each a valid JSON object.
    stored = Profiler.load(path)
    assert [o["observation_id"] for o in stored] == [o["observation_id"] for o in profiler.observations()]


def test_failed_execution_is_observed_without_double_counting():
    profiler = Profiler()
    with LLQMMaster(backends=[LocalAdapter(), BrokenQPU()], profiler=profiler) as master:
        job = master.run(application("broken"), technique_options={"shots": 100}, timeout=120)
    assert job.status is JobStatus.FAILED and "device offline" in job.outcome.reason
    failed = [o for o in profiler.observations(job_id=job.job_id, kind="task") if o["status"] == "failed"]
    assert len(failed) == len([r for r in job.results.values() if r.status == "failed"]) >= 1
    assert all(o["error"] and o["usage"]["shots"]["status"] == "unavailable" for o in failed)
    # Recording a duplicate report does not add a second observation.
    result = next(iter(job.results.values()))
    before = len(profiler.observations())
    profiler.record_task(job, job.tasks[result.task_id], result, job.accept_result(result))
    assert len(profiler.observations()) == before
    json.dumps(profiler.observations())
