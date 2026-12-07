"""PEC: unbiasedness on a known noise model, overhead rejection, streaming, and failures."""

from dataclasses import replace
from threading import Event

import pytest
from qiskit import QuantumCircuit

from llqm.applications.workloads import mirror_application
from llqm.backends.ibm.aer import AerAdapter
from llqm.backends.local import LocalAdapter
from llqm.core import Constraints, Hints, JobContext, JobStatus, TaskState
from llqm.frontends.qiskit import QiskitFrontend
from llqm.master import LLQMMaster
from llqm.techniques import pec as pec_module
from llqm.techniques.noise import build_pauli_lindblad_model
from llqm.techniques.pec import PEC, num_samples_for_gamma

pytestmark = pytest.mark.aer
FALLBACK_2Q = 0.04


def program():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.6, 1)
    qc.cx(0, 1)
    return qc


def application(**constraints):
    base = QiskitFrontend().convert(program(), hints=Hints(techniques=("pec",), backends=("truth",)))
    return replace(mirror_application(base), constraints=Constraints(**constraints))


@pytest.fixture
def truth():
    # A fresh adapter per test: shutting a runtime down also shuts its adapters down.
    # The simulator applies exactly the gate-local part of the model PEC inverts.
    compiled = application().program
    model = build_pauli_lindblad_model(None, compiled, fallback_2q_error=FALLBACK_2Q)
    return AerAdapter(backend_id="truth", noise_model=model.to_aer_noise_model(), noise_label="pl ground truth")


def run(adapter, app=None, **options):
    with LLQMMaster(backends=[LocalAdapter(max_concurrency=8), adapter]) as master:
        return master.run(app or application(), timeout=300, technique_options={
            "shots": 4000, "seed": 5, "max_num_samples": 300, "fallback_2q_error": FALLBACK_2Q, **options})


def test_sample_count_rule():
    assert num_samples_for_gamma(1.2, 0.1, 1000) == (144, pytest.approx(144))
    assert num_samples_for_gamma(30.0, 0.03, 100)[0] == 100
    assert num_samples_for_gamma(float("inf"), 0.03, 50) == (50, float("inf"))
    with pytest.raises(ValueError):
        PEC({"precision": 0})


def test_pec_is_unbiased_on_the_ground_truth_noise(truth):
    job = run(truth, samples_per_task=30)
    assert job.status is JobStatus.COMPLETED, job.outcome.reason
    data = job.artifacts[job.outcome.candidate_artifact_id].data
    assert data["num_samples"] == 300 and data["num_samples_capped"]
    assert data["raw_values"][0] < 0.97  # The noise is visible without mitigation.
    assert abs(data["values"][0] - 1.0) < 4 * data["std_errors"][0]
    assert abs(data["values"][0] - 1.0) < abs(data["raw_values"][0] - 1.0) + 2 * data["std_errors"][0]
    # Every sampled circuit and the baseline were executed and counted.
    assert data["shots"] == 4000 * (300 + 1)
    assert sum(r.usage.shots.value for r in job.results.values() if r.usage.shots.value) == data["shots"]


def test_infeasible_overhead_is_rejected_before_sampling(truth):
    job = run(truth, max_log10_gamma=0.0001)
    assert job.status is JobStatus.INFEASIBLE and "exceeds max_log10_gamma" in job.outcome.reason
    assert not [t for t in job.tasks.values() if t.stage in ("pec_sampling", "pec_execute")]


@pytest.mark.parametrize("baseline_first", [True, False])
def test_pipelined_sampling_streams_into_execution(truth, monkeypatch, baseline_first):
    # Baseline and sampling results can arrive in either order. A completed
    # sample must create its QPU task while the other sampling tasks stay queued.
    release_sample = Event()
    sample_circuits = pec_module.sample_pec_circuits

    def held_sample(*args, **kwargs):
        assert release_sample.wait(60), "sampling was not released"
        return sample_circuits(*args, **kwargs)

    monkeypatch.setattr(pec_module, "sample_pec_circuits", held_sample)
    master = LLQMMaster(backends=[LocalAdapter(max_concurrency=1), truth])
    job = JobContext(application())
    master.publish_viable_backends(job)
    try:
        assert master.preprocessor.start(job, technique_options={"shots": 100, "seed": 1, "max_num_samples": 4,
                                                                 "fallback_2q_error": FALLBACK_2Q})
        for _ in ("layout_selection", "placement_selection", "qem_selection"):  # The decisions run one CPU task each first.
            assert master.planner.dispatch_ready() == 1
            assert master.postprocessor.process_next(60)
        # Finish the noise model, which creates the sampling tasks and baseline.
        assert master.planner.dispatch_ready() >= 1
        assert master.postprocessor.process_next(60)
        sampling = [t for t in job.tasks.values() if t.stage == "pec_sampling"]
        assert len(sampling) == 4

        # Hold the CPU slot until dispatch finishes so a fast sampler cannot
        # let that same dispatch pass start more than one sampling task.
        assert master.planner.dispatch_ready() == 2
        release_sample.set()
        entries = [master.result_queue.get(60) for _ in range(2)]
        assert all(entry is not None and entry.result is not None for entry in entries)
        entries.sort(key=lambda entry: job.tasks[entry.result.task_id].stage == "pec_sampling",
                     reverse=not baseline_first)
        for entry in entries:
            master.postprocessor.process(entry.job, entry.result)
            if job.tasks[entry.result.task_id].stage == "pec_sampling":
                executed = [t for t in job.tasks.values()
                            if t.stage == "pec_execute" and t.layout["role"] == "sample"]
                assert len(executed) == 1
                assert sum(job.task_states[t.task_id] is TaskState.QUEUED for t in sampling) == 3
    finally:
        release_sample.set()
        master.shutdown()


def test_a_failed_sampling_task_blocks_estimation(truth, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("sampler crashed")

    monkeypatch.setattr(pec_module, "sample_pec_circuits", broken)
    job = run(truth, max_num_samples=6)
    assert job.status is JobStatus.FAILED and "sampler crashed" in job.outcome.reason
    assert not [a for a in job.artifacts.values() if a.kind == "expectation_values"]
