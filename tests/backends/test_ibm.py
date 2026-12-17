"""IBM adapter and provider-managed techniques against mocked Runtime primitives (no credentials)."""

import threading
from datetime import datetime

import pytest
from ibm_responses import NEVER_SETTLED, NO_USAGE, PENDING_THEN_SETTLED
from qiskit import QuantumCircuit
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from llqm.backends.ibm.aer import fake_device
from llqm.backends.ibm.ibm import IBMAdapter
from llqm.backends.local import LocalAdapter
from llqm.common.measurement import MeasurementStatus
from llqm.core import Constraints, Hints, JobStatus
from llqm.frontends.qiskit import QiskitFrontend
from llqm.master import LLQMMaster
from llqm.techniques.provider import estimator_options


class MockBackend:
    """A hardware backend stand-in with a fake device's target and properties."""

    def __init__(self, device="fake_manila"):
        self._device = fake_device(device)
        self.name, self.num_qubits, self.target = "ibm_mock", self._device.num_qubits, self._device.target
        self.history_queries = []

    def properties(self, datetime=None):
        if datetime is not None:
            self.history_queries.append(datetime)
        return self._device.properties()


class MockJob:
    def __init__(self, result, metrics, gate=None, fail=None):
        self._result, self._metrics, self._gate, self._fail = result, list(metrics), gate, fail
        self.cancelled = False

    def job_id(self):
        return "mock-job"

    def result(self):
        if self._gate is not None:
            self._gate.wait(30)
        if self.cancelled:
            raise RuntimeError("job was cancelled")
        if self._fail:
            raise RuntimeError(self._fail)
        return self._result

    def metrics(self):
        return self._metrics.pop(0) if len(self._metrics) > 1 else self._metrics[0]

    def cancel(self):
        self.cancelled = True
        if self._gate is not None:
            self._gate.set()

    def status(self):
        return "CANCELLED" if self.cancelled else "DONE"


def primitives(metrics=PENDING_THEN_SETTLED, gate=None, fail=None, record=None):
    class Sampler:
        def __init__(self, mode, options):
            self.options = options
            if record is not None:
                record.append(("sampler", options))

        def run(self, pubs, shots):
            return MockJob(AerSampler(seed=3).run(pubs, shots=shots).result(), metrics, gate, fail)

    class Estimator:
        def __init__(self, mode, options):
            if record is not None:
                record.append(("estimator", options))
            self.shots = options["default_shots"]

        def run(self, pubs):
            result = AerEstimator(options={"default_precision": 1 / self.shots ** 0.5}).run(pubs).result()
            return MockJob(result, metrics, gate, fail)

    return {"sampler": Sampler, "estimator": Estimator, "noise_learner": None}


def adapter(**kwargs):
    kwargs.setdefault("primitives", primitives())
    return IBMAdapter(backend_id="hw", backend=kwargs.pop("backend", MockBackend()), usage_poll_s=0,
                      sleeper=lambda s: None, **kwargs)


def app(technique="unmitigated", **constraints):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return QiskitFrontend().convert(qc, observables=["ZZ"], hints=Hints(techniques=(technique,), backends=("hw",)),
                                    constraints=Constraints(**constraints))


def test_sampling_reports_provider_evidence_and_execution_snapshot():
    backend = MockBackend()
    with LLQMMaster(backends=[LocalAdapter(), adapter(backend=backend)]) as master:
        job = master.run(app(), technique_options={"shots": 500}, timeout=60)
    assert job.status is JobStatus.COMPLETED
    (result,) = [r for r in job.results.values() if r.backend_id == "hw"]
    assert result.usage.quantum_time_s.value == 3 and result.usage.quantum_time_s.status is MeasurementStatus.OBSERVED
    assert result.usage.shots.value == 500
    assert result.timing.backend_queue_wait_s.value == 30 and result.timing.execution_time_s.value == 3.5
    assert result.metadata["provider_job_id"] == "mock-job"
    # The execution snapshot comes from a history query at the job's start, matching the planned one.
    assert backend.history_queries and isinstance(backend.history_queries[0], datetime)
    (task,) = [t for t in job.tasks.values() if t.backend_id == "hw"]
    assert result.execution_calibration_snapshot_id in task.calibration_snapshot_ids


@pytest.mark.parametrize("metrics, status, value", [(NEVER_SETTLED, MeasurementStatus.ESTIMATED, 4),
                                                    (NO_USAGE, MeasurementStatus.UNAVAILABLE, None)])
def test_unsettled_usage_is_never_reported_as_observed(metrics, status, value):
    with LLQMMaster(backends=[LocalAdapter(), adapter(primitives=primitives(metrics), usage_timeout_s=0)]) as master:
        job = master.run(app(), technique_options={"shots": 100}, timeout=60)
    (result,) = [r for r in job.results.values() if r.backend_id == "hw"]
    assert result.usage.quantum_time_s.status is status and result.usage.quantum_time_s.value == value


def test_quantum_time_budget_is_enforced_with_observed_usage():
    with LLQMMaster(backends=[LocalAdapter(), adapter()]) as master:
        job = master.run(app(quantum_time_budget_s=2), technique_options={"shots": 100}, timeout=60)
    assert job.status is JobStatus.FAILED and "budget exceeded: quantum_time_budget_s" in job.outcome.reason


def test_execution_and_submission_failures():
    with LLQMMaster(backends=[LocalAdapter(), adapter(primitives=primitives(fail="Error code 1517"))]) as master:
        job = master.run(app(), technique_options={"shots": 100}, timeout=60)
    assert job.status is JobStatus.FAILED and "Error code 1517" in job.outcome.reason

    class Broken:
        def __init__(self, mode, options):
            raise ConnectionError("service unreachable")

    with LLQMMaster(backends=[LocalAdapter(), adapter(primitives={"sampler": Broken})]) as master:
        job = master.run(app(), technique_options={"shots": 100}, timeout=60)
    assert job.status is JobStatus.FAILED and "service unreachable" in job.outcome.reason


def test_cancellation_reaches_the_provider_and_late_usage_is_kept():
    gate = threading.Event()
    hw = adapter(primitives=primitives(gate=gate))
    with LLQMMaster(backends=[LocalAdapter(), hw]) as master:
        job = master.submit(app(), technique_options={"shots": 100})
        for _ in range(200):
            if any(t.backend_id == "hw" and str(job.task_states[t.task_id]) == "dispatched" for t in job.tasks.values()):
                break
            threading.Event().wait(0.05)
        job.terminate(JobStatus.CANCELLED, reason="user cancelled")
        master.job_changed(job)
        assert master.wait(job, 30).status is JobStatus.CANCELLED
        for _ in range(200):
            if any(r.backend_id == "hw" for r in job.results.values()):
                break
            threading.Event().wait(0.05)
    (result,) = [r for r in job.results.values() if r.backend_id == "hw"]
    assert str(result.status) == "cancelled" and "cancelled by hw" in result.error


def test_provider_estimator_maps_options_and_records_the_provider_result():
    record = []
    with LLQMMaster(backends=[LocalAdapter(), adapter(primitives=primitives(record=record))]) as master:
        job = master.run(app("ibm_estimator"), timeout=60, technique_options={
            "shots": 4000, "mitigation": "zne", "zne": {"noise_factors": [1, 3, 5], "extrapolator": "linear"},
            "measure_mitigation": True})
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        data = job.artifacts[job.outcome.candidate_artifact_id].data
        assert data["mitigation_owner"] == "provider" and data["values"][0] == pytest.approx(1.0, abs=0.05)
        (kind, options), = record
        assert options["default_shots"] == 4000 and options["resilience"]["zne_mitigation"] is True
        (result,) = [r for r in job.results.values() if r.backend_id == "hw"]
        assert result.usage.shots.status is MeasurementStatus.UNAVAILABLE
        budget = master.run(app("ibm_estimator", shot_budget=10**6), timeout=60)
        assert budget.status is JobStatus.INFEASIBLE and "provider does not report" in budget.outcome.reason


def test_provider_techniques_never_fall_back_to_a_simulator():
    from llqm.backends.ibm.aer import AerAdapter

    with LLQMMaster(backends=[LocalAdapter(), AerAdapter(backend_id="hw")]) as master:
        job = master.run(app("ibm_estimator"), timeout=60)
    assert job.status is JobStatus.INFEASIBLE and "no provider-managed mitigation" in job.outcome.reason


def test_option_mapping():
    assert estimator_options("trex") == {"resilience_level": 1}
    assert estimator_options("pec", pec={"max_overhead": 100})["resilience"]["pec"] == {"max_overhead": 100}
    with pytest.raises(ValueError):
        estimator_options("zne", zne={"scale": 3})
    hw = adapter()
    with pytest.raises(ValueError, match="shots come from"):
        from llqm.backends.base import QISKIT_SAMPLER
        from llqm.core import QPUOperation, Task
        qc = QuantumCircuit(1, 1)
        qc.measure(0, 0)
        hw.submit(Task(job_id="j", application_id="a", plan_version=0, task_type=QISKIT_SAMPLER, stage="s",
                       continuation_id="c", expected_outputs={"c": "counts"}, backend_id="hw",
                       operation=QPUOperation(circuit=qc, shots=10, options={"default_shots": 5})), {})
    hw.shutdown()


def test_noise_learner_and_estimator_interfaces():
    from qiskit.quantum_info import SparsePauliOp

    from llqm.backends.ibm.ibm import NOISE_LEARNER, QISKIT_ESTIMATOR
    from llqm.core import QPUOperation, Task

    learned = ["layer-error-a", "layer-error-b"]

    class Learner:
        def __init__(self, mode, options):
            self.options = options

        def run(self, circuits):
            return MockJob(learned, PENDING_THEN_SETTLED)

    hw = adapter(primitives={**primitives(), "noise_learner": Learner})
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    task = Task(job_id="j", application_id="a", plan_version=0, task_type=NOISE_LEARNER, stage="learn",
                continuation_id="c", expected_outputs={"layer_errors": "noise_learner_result"}, backend_id="hw",
                operation=QPUOperation(circuit=qc, shots=64))
    report = hw.submit(task, {}).result(timeout=30)
    assert report.outputs == {"layer_errors": learned}
    assert report.usage.shots.status is MeasurementStatus.UNAVAILABLE
    estimate = Task(job_id="j", application_id="a", plan_version=0, task_type=QISKIT_ESTIMATOR, stage="est",
                    continuation_id="c", expected_outputs={"estimate": "provider_estimate"}, backend_id="hw",
                    operation=QPUOperation(circuit=qc, shots=4000, observables=(SparsePauliOp("ZZ"),)))
    report = hw.submit(estimate, {}).result(timeout=30)
    assert report.outputs["estimate"]["values"][0] == pytest.approx(1.0, abs=0.05)
    hw.shutdown()


def test_refreshed_calibration_supplies_its_own_target_and_cancellation_before_submission():
    from llqm.backends.adapter import ExecutionCancelled
    from llqm.backends.base import QISKIT_SAMPLER
    from llqm.core import QPUOperation, Task

    backend = MockBackend()
    recalibrated = fake_device("fake_lima")

    def refresh():
        backend.target = recalibrated.target  # The provider updates target and properties together.
        backend._device = recalibrated

    backend.refresh = refresh
    hw = adapter(backend=backend)
    snapshot = hw.calibration_snapshot()
    assert snapshot.data.target["sx"][(0,)].error == recalibrated.target["sx"][(0,)].error
    assert snapshot.captured_at == recalibrated.properties().last_update_date
    assert hw.compilation_target() is snapshot.data.target
    assert hw.cancel("t") is True  # Recorded although no Runtime job exists yet.
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    task = Task(task_id="t", job_id="j", application_id="a", plan_version=0, task_type=QISKIT_SAMPLER, stage="s",
                continuation_id="c", expected_outputs={"c": "counts"}, backend_id="hw",
                operation=QPUOperation(circuit=qc, shots=10))
    with pytest.raises(ExecutionCancelled):
        hw.submit(task, {}).result(timeout=30)
    hw.shutdown()
