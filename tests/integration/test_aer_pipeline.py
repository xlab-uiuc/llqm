"""End-to-end runs of vqe_n4.qasm on a local, noiseless Aer simulator.

These tests drive the real LLQM path: OpenQASM → Application → JobContext →
technique → CPU preparation task → continuation-created QPU task → Aer →
TaskResult → Artifact → terminal continuation → JobOutcome.
"""

import json
import threading
import time
from functools import partial
from pathlib import Path

import pytest

pytest.importorskip("qiskit_aer")

from llqm.backends.ibm.aer import AerAdapter
from llqm.backends.local import LocalAdapter
from llqm.common.measurement import MeasurementStatus
from llqm.core import (
    Constraints,
    ContinuationState,
    Hints,
    JobContext,
    JobStatus,
    TaskResultStatus,
    TaskState,
)
from llqm.core.job import describe_job
from llqm.frontends.openqasm import OpenQASMFrontend
from llqm.master import LLQMMaster
from llqm.orchestration.postprocessor import PostProcessor
from llqm.techniques.base import TechniqueContext
from llqm.techniques.registry import TechniqueRegistry
from llqm.techniques.unmitigated import UnmitigatedSampling, measurement_register_name

pytestmark = pytest.mark.aer

ROOT = Path(__file__).resolve().parents[2]
VQE_N4 = ROOT / "qem_profiler" / "experiments" / "vqe_n4.qasm"
TIMEOUT = 60


def application(**constraints):
    return OpenQASMFrontend().convert(VQE_N4, hints=Hints(techniques=("unmitigated",), backends=("aer",)),
                                      constraints=Constraints(**constraints))


def run(app=None, *, backends=None, shots=2048, seed=11):
    with LLQMMaster(backends=backends) as master:
        return master.run(app or application(), technique_options={"shots": shots, "seed": seed},
                          timeout=TIMEOUT)


DECISION_STAGES = ("layout_selection", "placement_selection", "qem_selection")


def start_decided(master, app, **options):
    """Start a job by hand and run its layout, placement and QEM decisions, one CPU task each."""
    job = JobContext(app)
    master.publish_viable_backends(job)
    assert master.preprocessor.start(job, **options)
    for _ in DECISION_STAGES:
        assert master.planner.dispatch_ready() == 1
        assert master.postprocessor.process_next(TIMEOUT)
    return job


def by_stage(job, stage):
    (task,) = [t for t in job.tasks.values() if t.stage == stage]
    return task


def test_vqe_n4_completes_with_counts_and_provenance():
    app = application()
    ops_before = dict(app.program.count_ops())
    job = run(app, shots=2048)

    outcome = job.outcome
    assert outcome.status is JobStatus.COMPLETED
    # Completion records that no threshold was requested, not a measured fidelity.
    assert outcome.fidelity_passed is None
    assert outcome.reason == "no fidelity threshold requested; fidelity was not assessed"
    final = job.artifacts[outcome.candidate_artifact_id]
    assert final.kind == "sampling_counts"
    assert sum(final.data.values()) == 2048
    assert {len(key) for key in final.data} == {4}

    # Provenance: final ← QPU counts (Aer) ← prepared circuit (local CPU).
    prepare, sample = by_stage(job, "prepare_sampling_circuit"), by_stage(job, "sample")
    (counts,) = (job.artifacts[a] for a in final.dependency_ids)
    (circuit,) = (job.artifacts[a] for a in counts.dependency_ids)
    assert final.producer_continuation_id == job.active_continuation(sample.continuation_id)
    assert (counts.producer_task_id, counts.backend_id, counts.output_name) == (sample.task_id, "aer", "meas")
    assert (circuit.producer_task_id, circuit.backend_id) == (prepare.task_id, "local")
    assert sample.backend_id == "aer" and sample.input_refs == {"circuit": circuit.artifact_id}
    assert circuit.data.num_clbits == 4

    # The submitted program was prepared as a copy, never modified.
    assert app.program.num_clbits == 0 and dict(app.program.count_ops()) == ops_before

    # Usage labels: shots observed, no physical QPU time claimed for a simulator.
    result = job.results[counts.metadata["result_id"]]
    assert result.usage.shots.status is MeasurementStatus.OBSERVED and result.usage.shots.value == 2048
    assert result.usage.quantum_time_s.status is MeasurementStatus.UNAVAILABLE
    assert result.timing.execution_time_s.status is MeasurementStatus.OBSERVED
    assert all(run.status is TaskResultStatus.SUCCEEDED for run in job.continuation_runs.values())
    summary = describe_job(job)
    assert summary["status"] == "completed" and len(summary["provenance"]) == 3
    json.dumps(summary)


def test_counts_follow_the_ideal_distribution_and_seed_reproduces_them():
    # The prepared circuit really is the submitted computation: sampled
    # frequencies match its exact probabilities, and the seed fixes the counts.
    from qiskit.quantum_info import Statevector

    first, second = (run(shots=8192, seed=5) for _ in range(2))
    counts = first.artifacts[first.outcome.candidate_artifact_id].data
    assert counts == second.artifacts[second.outcome.candidate_artifact_id].data
    ideal = Statevector(application().program).probabilities_dict()
    distance = sum(abs(counts.get(key, 0) / 8192 - ideal.get(key, 0)) for key in set(ideal) | set(counts)) / 2
    assert distance < 0.03


def test_qpu_task_is_created_by_the_preparation_continuation():
    # Step the components by hand: after the layout decisions, only the CPU
    # preparation task exists until its continuation runs, which then
    # registers the QPU task bound to Aer.
    master = LLQMMaster()
    job = start_decided(master, application(), technique_options={"shots": 256, "seed": 3})
    (prepare,) = [t for t in job.tasks.values() if t.stage not in DECISION_STAGES]
    assert prepare.task_type.resource == "cpu" and prepare.backend_id is None

    assert master.planner.dispatch_ready() == 1
    assert master.postprocessor.process_next(TIMEOUT)
    (prepare_run,) = [r for r in job.continuation_runs.values() if r.continuation_id == prepare.continuation_id]
    assert job.continuation_states[prepare.continuation_id] is ContinuationState.SUCCEEDED
    sample = by_stage(job, "sample")
    assert sample.continuation_id != prepare.continuation_id
    assert sample.created_at >= prepare_run.timing.started_at
    assert job.task_states[sample.task_id] is TaskState.QUEUED and job.status is JobStatus.ACTIVE

    assert master.planner.dispatch_ready() == 1
    assert master.postprocessor.process_next(TIMEOUT)
    assert job.status is JobStatus.COMPLETED
    master.shutdown()


class FailingAer(AerAdapter):
    def _execute(self, task, inputs):
        raise RuntimeError("simulated backend fault")


class RejectingAer(AerAdapter):
    def submit(self, task, inputs):
        raise ConnectionError("provider unreachable")


class FailingLocal(LocalAdapter):
    def _execute(self, task, inputs):
        if task.stage in DECISION_STAGES:  # Fail the technique's preparation, not the layout decisions.
            return super()._execute(task, inputs)
        raise MemoryError("preparation ran out of memory")


@pytest.mark.parametrize("backends, stage, message", [
    (lambda: (LocalAdapter(), FailingAer()), "sample", "failed on aer: RuntimeError: simulated backend fault"),
    (lambda: (LocalAdapter(), RejectingAer()), "sample", "submission to aer failed: ConnectionError"),
    (lambda: (FailingLocal(), AerAdapter()), "prepare_sampling_circuit", "MemoryError: preparation ran out"),
])
def test_execution_failures_end_the_job_with_their_cause(backends, stage, message):
    job = run(backends=backends())
    assert job.status is JobStatus.FAILED
    assert message in job.outcome.reason and "no recovery" in job.outcome.reason
    assert job.outcome.candidate_artifact_id is None
    failed = by_stage(job, stage)
    assert job.task_states[failed.task_id] is TaskState.FAILED
    # Failures carry no invented usage.
    (result,) = (r for r in job.results.values() if r.task_id == failed.task_id)
    assert all(getattr(result.usage, name).status is MeasurementStatus.UNAVAILABLE
               for name in ("quantum_time_s", "shots", "cpu_time_s"))


def test_handler_failure_ends_the_job(monkeypatch):
    def broken(self, *args):
        raise ValueError("counts check broke")

    monkeypatch.setattr(UnmitigatedSampling, "_on_sampled", broken)
    job = run()
    assert job.status is JobStatus.FAILED
    assert "collect_counts handler failed: ValueError: counts check broke" in job.outcome.reason
    (failed,) = (r for r in job.continuation_runs.values() if r.status is TaskResultStatus.FAILED)
    assert job.continuation_states[failed.continuation_id] is ContinuationState.FAILED


def test_a_technique_that_never_submits_a_candidate_fails_instead_of_hanging(monkeypatch):
    stage = JobContext.stage_continuation

    def without_candidate(self, claim, *, candidate_artifact_id=None, **kwargs):
        return stage(self, claim, **kwargs)

    monkeypatch.setattr(JobContext, "stage_continuation", without_candidate)
    job = run()
    assert job.status is JobStatus.FAILED
    assert job.outcome.reason == "technique finished all its work without submitting a candidate result"
    assert set(job.continuation_states.values()) == {ContinuationState.SUCCEEDED}


def test_a_failure_while_routing_an_event_ends_the_job(monkeypatch):
    def crash(self, job, artifact_id):
        raise RuntimeError("checker crashed")

    monkeypatch.setattr(PostProcessor, "complete", crash)
    job = run()
    (final,) = (a for a in job.artifacts.values() if a.kind == "sampling_counts")
    assert job.status is JobStatus.FAILED
    assert job.outcome.reason == (f"handling the candidate_submitted event for {final.artifact_id} "
                                  f"failed: RuntimeError: checker crashed")


def test_wait_returns_once_the_job_ends_even_if_its_finish_event_is_lost(monkeypatch):
    def lost(self, job):
        raise RuntimeError("finish notification lost")

    monkeypatch.setattr(LLQMMaster, "_job_finished", lost)
    assert run().status is JobStatus.COMPLETED


def test_programs_using_the_measurement_register_name_are_sampled_under_a_free_one():
    app = OpenQASMFrontend().convert(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg meas[2];\nqreg q[1];\nh meas[0];\ncx meas[0], q[0];\n',
        hints=Hints(techniques=("unmitigated",), backends=("aer",)))
    job = run(app, shots=400)
    assert job.status is JobStatus.COMPLETED
    assert by_stage(job, "sample").layout["measurement_register"] == "meas_1"
    counts = job.artifacts[job.outcome.candidate_artifact_id].data
    # Logical qubits are meas[0], meas[1], q[0]; q[0] copies meas[0].
    assert set(counts) == {"000", "101"} and sum(counts.values()) == 400
    assert [r.name for r in app.program.qregs] == ["meas", "q"] and not app.program.cregs


def test_measurement_register_name_skips_every_taken_name():
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    circuit = QuantumCircuit(QuantumRegister(1, "meas"), ClassicalRegister(1, "meas_1"))
    assert measurement_register_name(circuit) == "meas_2"
    assert measurement_register_name(QuantumCircuit(2)) == "meas"


class RetriesCountsOnce(UnmitigatedSampling):
    """Fails its first counts handler, then recovers by re-handling the same counts."""

    def __init__(self, options=None):
        super().__init__(options)
        self.failures = 1

    def _on_sampled(self, job, cid, *args):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("transient handler failure")
        super()._on_sampled(job, cid, *args)

    def recover(self, job, continuation_id, reason):
        old = job.continuations[continuation_id]
        plan, cid = job.advance_plan(), f"{continuation_id}-retry"
        _, _, _, *rest = old.handler.args  # job, cid, plan, then task ID, register, bits.
        job.supersede(self._continuation(
            job, continuation_id=cid, plan_version=plan, stage=old.stage,
            handler=partial(self._on_sampled, job, cid, plan, *rest),
            required_task_ids=old.required_task_ids, expected_outputs=dict(old.expected_outputs),
            supersedes_continuation_id=continuation_id))
        return True


def test_a_recovery_replacement_with_published_inputs_is_invoked():
    # The replacement carries the already-sampled counts, so no new result
    # arrives to trigger it; the runtime must invoke it after recovery.
    with LLQMMaster(techniques=TechniqueRegistry({"unmitigated": RetriesCountsOnce})) as master:
        job = master.run(application(), technique_options={"shots": 100, "seed": 3}, timeout=TIMEOUT)
    assert job.status is JobStatus.COMPLETED
    sample = by_stage(job, "sample")
    assert [r.task_id for r in job.results.values()].count(sample.task_id) == 1
    (failed,) = (cid for cid, s in job.continuation_states.items() if s is ContinuationState.SUPERSEDED)
    final = job.artifacts[job.outcome.candidate_artifact_id]
    assert final.producer_continuation_id == f"{failed}-retry"
    assert job.continuation_states[final.producer_continuation_id] is ContinuationState.SUCCEEDED


def test_shot_budget_admits_exact_usage_and_rejects_overruns():
    job = run(application(shot_budget=1000), shots=1000)
    assert job.status is JobStatus.COMPLETED
    shots = job.budget_assessments()["shot_budget"]
    assert (str(shots.state), shots.observed, shots.missing) == ("within", 1000, 0)

    rejected = run(application(shot_budget=999), shots=1000)
    assert rejected.status is JobStatus.INFEASIBLE
    assert rejected.outcome is not None
    # The technique is chosen by the QEM decision, so it is admitted once the decisions have run.
    assert "technique unmitigated requests 1000 shots, exceeding shot_budget=999" in rejected.outcome.reason
    assert {t.stage for t in rejected.tasks.values()} == set(DECISION_STAGES)
    assert not any(t.task_type.resource == "qpu" for t in rejected.tasks.values())


def test_dispatch_refuses_a_qpu_task_the_shot_budget_cannot_cover():
    # Admission is not the only guard: the Planner's reservation is checked by
    # JobContext, so a QPU task that would overrun is never submitted.
    master = LLQMMaster()
    job = JobContext(application(shot_budget=100))
    technique = UnmitigatedSampling({"shots": 500})  # Started directly, bypassing admission.
    master.task_queues.add_job(job)
    aer = master.backends.get("aer")
    technique.start(job, TechniqueContext(backend=aer.description, compilation_target=aer.compilation_target()))
    master.planner.dispatch_ready()
    assert master.postprocessor.process_next(TIMEOUT)
    sample = by_stage(job, "sample")
    master.planner.dispatch_ready()
    assert job.status is JobStatus.INFEASIBLE
    assert f"sample task {sample.task_id} was not admitted" in job.outcome.reason
    assert "shot_budget" in job.outcome.reason
    assert job.task_states[sample.task_id] is TaskState.CANCELLED
    assert sample.task_id not in {r.task_id for r in job.results.values()}
    master.shutdown()


@pytest.mark.parametrize("constraints, message", [
    ({"fidelity_target": 0.9}, "fidelity_target=0.9 cannot be assessed: the sampling application has no "
                               "ideal bitstring reference"),
    ({"quantum_time_budget_s": 1.0}, "is a classical simulator and reports no physical QPU time"),
    ({"classical_time_budget_s": 1.0}, "classical_time_budget_s cannot be enforced"),
    ({"memory_budget_bytes": 10**9}, "memory_budget_bytes cannot be enforced"),
])
def test_unsupported_requirements_are_rejected_before_any_work(constraints, message):
    job = run(application(**constraints))
    assert job.status is JobStatus.INFEASIBLE and message in job.outcome.reason
    assert not job.tasks


def test_programs_with_measurements_and_unknown_selections_are_rejected():
    measured = OpenQASMFrontend().convert(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\nh q[0];\nmeasure q[0] -> c[0];\n',
        hints=Hints(techniques=("unmitigated",), backends=("aer",)))
    assert "must be unitary without classical bits" in run(measured).outcome.reason
    unknown = OpenQASMFrontend().convert(VQE_N4, hints=Hints(techniques=("nonexistent",), backends=("aer",)))
    rejected = run(unknown)
    assert rejected.outcome is not None
    assert rejected.status is JobStatus.FAILED and "unknown technique: nonexistent" in rejected.outcome.reason
    implicit = OpenQASMFrontend().convert(VQE_N4)
    assert "select a technique explicitly" in run(implicit).outcome.reason


class SlowAer(AerAdapter):
    started = threading.Event()

    def _execute(self, task, inputs):
        self.started.set()
        time.sleep(0.3)
        return super()._execute(task, inputs)


def test_shutdown_cancels_unfinished_jobs_and_still_accounts_late_results():
    master = LLQMMaster(backends=(LocalAdapter(), SlowAer())).start()
    job = master.submit(application(), technique_options={"shots": 100})
    assert SlowAer.started.wait(TIMEOUT)
    master.shutdown(timeout=TIMEOUT)
    assert job.status is JobStatus.CANCELLED and job.outcome.reason == "runtime shutdown"
    assert not any(thread.is_alive() for thread in master._threads)
    # The running simulation finished after cancellation; its cost is still recorded.
    sample = by_stage(job, "sample")
    (result,) = (r for r in job.results.values() if r.task_id == sample.task_id)
    assert result.usage.shots.value == 100
    assert any(key == f"result:{result.result_id}" for key in job.usage_entries)
