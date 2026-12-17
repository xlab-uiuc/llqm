"""Layout and configuration decisions, and calibration drift recovery, on fake-device Aer."""

import time
from dataclasses import replace

import pytest
from qiskit import QuantumCircuit

from llqm.applications.workloads import mirror_application
from llqm.backends.ibm.aer import AerAdapter
from llqm.backends.local import LocalAdapter
from llqm.common.types import ResourceType
from llqm.core import Constraints, Hints, JobStatus
from llqm.core.artifact import ArtifactKind
from llqm.frontends.qiskit import QiskitFrontend
from llqm.master import LLQMMaster
from llqm.policy.layout import BaseLayoutSelector, EspLayout, TranspilerLayout
from llqm.policy.placement import BasePlacementSelector
from llqm.profiler.models import build_configuration_model, calibration_key, circuit_fingerprint

pytestmark = pytest.mark.aer


def mirrored(target=0.0, backends=("dev",), layouts=()):
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    base = QiskitFrontend().convert(qc, hints=Hints(techniques=("unmitigated",), backends=backends, layouts=layouts))
    return replace(mirror_application(base), constraints=Constraints(fidelity_target=target))


def device():
    return AerAdapter(backend_id="dev", device="fake_guadalupe")


def test_layout_decision_task_selects_and_is_accounted():
    policy = EspLayout("esp_best", optimization_level=1, max_candidates=4)
    with LLQMMaster(backends=[LocalAdapter(), device()], layout_policy=policy) as master:
        job = master.run(mirrored(), technique_options={"shots": 1000, "seed": 1}, timeout=300)
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        # The local CPU backend is viable but not quantum, so only "dev" gets a layout task.
        (layout_task,) = [t for t in job.tasks.values() if t.stage == "layout_selection"]
        (placement_task,) = [t for t in job.tasks.values() if t.stage == "placement_selection"]
        assert layout_task.configuration == policy.configuration  # The policy is recorded for profiling.
        (layouts,) = [a for a in job.artifacts.values() if a.kind == ArtifactKind.BACKEND_LAYOUT]
        (placement,) = [a for a in job.artifacts.values() if a.kind == ArtifactKind.PLACEMENT]
        assert placement.dependency_ids == (layouts.artifact_id,)
        assert placement.data.backend_id == "dev" and placement.data.selected.accepted
        final = job.artifacts[job.outcome.candidate_artifact_id]
        assert final.layout["initial_layout"] == placement.data.selected.layout
        # The decisions' cost is the job's: their task results and observations exist.
        for task in (layout_task, placement_task):
            assert any(r.task_id == task.task_id for r in job.results.values())
        stages = {o.get("stage") for o in master.profiler.observations(job_id=job.job_id)}  # pyright: ignore[reportUnhashable]
        assert {"layout_selection", "placement_selection"} <= stages
    with LLQMMaster(backends=[LocalAdapter(), device()], layout_policy=EspLayout(max_log10_gamma=1e-9)) as master:
        none = master.run(mirrored(), timeout=300)
        assert none.status is JobStatus.INFEASIBLE and "no acceptable layout" in none.outcome.reason
    with pytest.raises(ValueError, match="unknown layout strategy"):
        EspLayout("random")


def test_builtin_policies_ignore_layout_hints():
    # A layout hint means nothing to the default TranspilerLayout: no layout is imposed.
    with LLQMMaster(backends=[LocalAdapter(), device()]) as master:
        job = master.run(mirrored(layouts=("esp_worst",)), technique_options={"shots": 500, "seed": 1}, timeout=300)
        assert job.outcome is not None
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        (placement,) = [a for a in job.artifacts.values() if a.kind == ArtifactKind.PLACEMENT]
        assert placement.data.candidate_layouts == [] and placement.data.selected is None


class CalibratedOrTranspiler(BaseLayoutSelector):
    """A user layout policy built from the built-ins: ESP where calibration exists, else the transpiler."""

    def __init__(self):
        self.esp = EspLayout("esp_best", optimization_level=1, max_candidates=2)

    def select(self, app, backend):
        if self.esp.admission_problems(app, backend):
            return TranspilerLayout().select(app, backend)
        return self.esp.select(app, backend)


class LastCandidate(BasePlacementSelector):
    """A user placement policy: always the last backend offered."""

    def select(self, app, candidates, backends):
        assert set(backends) == {c.backend_id for c in candidates}
        return candidates[-1]


def test_placement_chooses_among_every_admitted_backend():
    # "local" is hinted but classical, so it is dropped; both devices get a layout task.
    app = mirrored(backends=("dev", "other", "local"))
    options = {"technique_options": {"shots": 500, "seed": 1}, "timeout": 300}
    policy = EspLayout("esp_best", optimization_level=1, max_candidates=2)
    devices = lambda: [LocalAdapter(), device(), AerAdapter(backend_id="other", device="fake_manila")]  # noqa: E731
    with LLQMMaster(backends=devices(), layout_policy=policy) as master:
        job = master.run(app, **options)
        assert job.outcome is not None
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        layout_tasks = [t for t in job.tasks.values() if t.stage == "layout_selection"]
        assert {t.metadata["candidate_backend"] for t in layout_tasks} == {"dev", "other"}  # pyright: ignore[reportUnhashable]
        layouts = [a for a in job.artifacts.values() if a.kind == ArtifactKind.BACKEND_LAYOUT]
        (placement,) = [a for a in job.artifacts.values() if a.kind == ArtifactKind.PLACEMENT]
        assert set(placement.dependency_ids) == {a.artifact_id for a in layouts}
        # The default placement takes the backend whose chosen layout has the best log ESP.
        best = max((a.data for a in layouts), key=lambda c: c.selected.metrics["log_esp"])
        assert placement.data.backend_id == best.backend_id
        assert job.outcome.candidate_artifact_id is not None
        final = job.artifacts[job.outcome.candidate_artifact_id]
        assert final.layout["initial_layout"] == best.selected.layout
        assert any(r.backend_id == best.backend_id for r in job.results.values())
    with LLQMMaster(backends=devices(), layout_policy=policy, placement_policy=LastCandidate()) as master:
        job = master.run(app, **options)
        assert job.outcome is not None
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        (placement,) = [a for a in job.artifacts.values() if a.kind == ArtifactKind.PLACEMENT]
        assert placement.data.backend_id == "other"  # Candidates follow the backend hint order.
        assert any(r.backend_id == "other" for r in job.results.values())


def test_custom_policy_falls_back_on_builtins():
    # EspLayout alone would drop the uncalibrated noiseless simulator; the custom policy keeps it.
    with LLQMMaster(backends=[LocalAdapter(), device(), AerAdapter()], layout_policy=CalibratedOrTranspiler()) as master:
        job = master.run(mirrored(backends=("dev", "aer")), technique_options={"shots": 500, "seed": 1}, timeout=300)
        assert job.outcome is not None
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        by_backend = {a.data.backend_id: a.data for a in job.artifacts.values() if a.kind == ArtifactKind.BACKEND_LAYOUT}
        assert by_backend["aer"].candidate_layouts == [] and by_backend["dev"].selected is not None
        (placement,) = [a for a in job.artifacts.values() if a.kind == ArtifactKind.PLACEMENT]
        assert placement.data.backend_id == "dev"  # Only dev's layout has a log ESP to rank by.


def test_configuration_model_selects_only_on_a_matching_basis():
    adapter = device()
    app = mirrored()
    with LLQMMaster(backends=[LocalAdapter(), adapter]) as master:
        runs = []
        for shots in (200, 2000):
            for seed in (1, 2):
                options = {"shots": shots, "initial_layout": [0, 1, 2]}
                runs.append((options, master.run(app, technique_options={**options, "seed": seed}, timeout=300)))
        basis = {"circuit_sha256": circuit_fingerprint(app.program), "backend_id": "dev", "technique": "unmitigated",
                 "implementation": "llqm.unmitigated_sampling", "layout": None,
                 "calibration": calibration_key(adapter.calibration_snapshot())}
        model = build_configuration_model(basis, runs)
        assert {row["repetitions"] for row in model.rows} == {2}
        job = master.run(app, timeout=300, configuration_model=model)
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        # The default QEM policy (HintedQEM) applies the model's selection to the technique it starts.
        (decision,) = master.preprocessor.decisions.get(job.job_id, [{}]) or [{}]
        configuration = decision["qem"]["configuration"]
        assert {k: configuration[k] for k in ("shots", "initial_layout")} in [r["options"] for r in model.rows]
        other = replace(model, basis={**basis, "layout": [5, 6, 7]})
        mismatch = master.run(app, timeout=60, configuration_model=other)
        assert mismatch.status is JobStatus.INFEASIBLE and "basis does not match" in mismatch.outcome.reason


def step_until_qpu_ready(master, job):
    # Layout selection, placement selection, and preparation each run one CPU task first.
    # The Post-processor thread is still running, so either it or process_next handles
    # each result: wait for the dispatched task's continuation to run, whichever does.
    while not any(t.task_type.resource is ResourceType.QPU for t in job.ready_tasks()):
        runs = len(job.continuation_runs)
        assert master.planner.dispatch_ready() == 1
        deadline = time.monotonic() + 60
        while len(job.continuation_runs) == runs:
            assert time.monotonic() < deadline, "the dispatched task's continuation did not run"
            master.postprocessor.process_next(0.1)
        master.job_changed(job)


def test_recalibration_before_dispatch_refreshes_the_attempt():
    adapter = device()
    master = LLQMMaster(backends=[LocalAdapter(), adapter]).start()
    master._stop_planning.set()  # Step the Planner by hand.
    master.task_queues.notify()
    job = master.submit(mirrored(), technique_options={"shots": 500, "seed": 3})
    step_until_qpu_ready(master, job)
    old = adapter.calibration_snapshot()
    new = adapter.recalibrate(error_scale=1.5)
    master.planner.dispatch_ready()  # The gate expires the old calibration instead of dispatching.
    assert master.drift_gate.expirations and master.drift_gate.expirations[0]["snapshot_id"] == old.snapshot_id
    master.job_changed(job)
    assert job.attempt_id == 1 and job.status is JobStatus.ACTIVE
    while job.status is JobStatus.ACTIVE:
        master.planner.dispatch_ready()
        master.postprocessor.process_next(1)
    assert job.status is JobStatus.COMPLETED, job.outcome.reason
    final = job.artifacts[job.outcome.candidate_artifact_id]
    assert new.snapshot_id in final.calibration_snapshot_ids and old.snapshot_id not in final.calibration_snapshot_ids
    # The discarded first preparation still counts toward the job's usage.
    prepares = [t for t in job.tasks.values() if t.stage == "prepare_measurement_circuits"]
    assert len(prepares) == 2 and all(any(r.task_id == t.task_id for r in job.results.values()) for t in prepares)
    master.shutdown()


class RecalibratesDuringExecution(AerAdapter):
    """Recalibrates once, between dispatch and execution of the first QPU task."""

    def _execute(self, task, inputs):
        if not getattr(self, "_done", False):
            self._done = True
            self.recalibrate(error_scale=1.2)
        return super()._execute(task, inputs)


def test_disagreement_after_execution_refreshes_then_succeeds_and_refreshes_are_bounded():
    adapter = RecalibratesDuringExecution(backend_id="dev", device="fake_guadalupe")
    with LLQMMaster(backends=[LocalAdapter(), adapter]) as master:
        job = master.run(mirrored(), technique_options={"shots": 500, "seed": 3}, timeout=300)
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        assert job.attempts[0].status is JobStatus.FAILED and "calibration" in job.attempts[0].reason
    adapter = RecalibratesDuringExecution(backend_id="dev", device="fake_guadalupe")
    with LLQMMaster(backends=[LocalAdapter(), adapter], max_refreshes=0) as master:
        job = master.run(mirrored(), technique_options={"shots": 500, "seed": 3}, timeout=300)
        assert job.status is JobStatus.FAILED and "calibration disagreement" in job.outcome.reason


def test_stale_calibration_without_a_newer_one_is_infeasible():
    from llqm.orchestration.drift import DriftGate

    # fake_guadalupe's calibration is years old, so an age limit expires it with nothing newer to use.
    with LLQMMaster(backends=[LocalAdapter(), device()], drift_gate=DriftGate(max_age_s=3600)) as master:
        job = master.run(mirrored(), technique_options={"shots": 200}, timeout=120)
    assert job.status is JobStatus.INFEASIBLE and "reports no newer calibration" in job.outcome.reason
