"""Experiment workflows: sweeps, repetitions, models, telemetry, and exports through LLQM jobs."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from llqm.experiments.ibm_stats import backend_error_stats, instance_usage
from llqm.experiments.runner import expand_grid, run_experiment
from llqm.profiler.profile import Profiler

ROOT = Path(__file__).resolve().parents[2]
VQE_N4 = str(ROOT / "qem_profiler" / "experiments" / "vqe_n4.qasm")


def test_grid_expansion():
    assert expand_grid({"shots": 10}, {"mode": ["a", "b"], "x": [1, 2]}) == [
        {"shots": 10, "mode": "a", "x": 1}, {"shots": 10, "mode": "a", "x": 2},
        {"shots": 10, "mode": "b", "x": 1}, {"shots": 10, "mode": "b", "x": 2}]
    assert expand_grid({"shots": 10}, None) == [{"shots": 10}]


@pytest.mark.aer
def test_experiment_runs_every_repetition_as_its_own_job(tmp_path):
    spec = {
        "name": "small", "repetitions": 2, "seed": 11,
        "runtime": {"backends": [{"id": "local", "kind": "local"}, {"id": "dev", "kind": "aer", "device": "fake_manila"}]},
        "telemetry": {"enabled": True, "interval_s": 0.2},
        "workloads": [{"qasm": VQE_N4, "mirror": True, "fidelity_target": 0.0}],
        "runs": [
            {"label": "unmitigated", "technique": "unmitigated", "backend": "dev", "options": {"shots": 1000}},
            {"label": "zne", "technique": "zne", "backend": "dev", "options": {"shots": 500},
             "grid": {"mode": ["pipelined", "barrier"]}},
            {"label": "model", "technique": "unmitigated", "backend": "dev",
             "model": {"grid": {"shots": [200, 2000]}}},
        ]}
    rows = run_experiment(spec, output_dir=tmp_path)
    # 2 unmitigated + 2 modes x 2 ZNE + 2 shots x 2 model runs + 2 runs of the selected configuration.
    assert len(rows) == 2 + 4 + 4 + 2 and {r["status"] for r in rows} == {"completed"}
    assert len({r["job_id"] for r in rows}) == len(rows)
    seeds = [r["seed"] for r in rows if r["run"] == "unmitigated"]
    assert len(set(seeds)) == 2  # Independent repetitions have their own seeds.
    zne = [r for r in rows if r["run"] == "zne"]
    assert all(r["score"] is not None and "zne_fold" in r["stage_times"] for r in zne)
    # Simulated execution time splits into the simulator's own time and the overhead around it.
    for r in zne:
        stages = r["stage_times"]
        assert stages["zne_execute:simulation"] + stages["zne_execute:overhead"] == pytest.approx(
            stages["zne_execute"], rel=1e-6)
        assert r["simulation_time_s"] == pytest.approx(stages["zne_execute:simulation"])
        assert r["simulation_overhead_s"] == pytest.approx(stages["zne_execute:overhead"])
    assert all("zne_fold:simulation" not in r["stage_times"] for r in zne)  # CPU stages are not split.
    with open(tmp_path / "summary.csv") as handle:
        assert len(list(csv.DictReader(handle))) == len(rows)
    model = json.loads((tmp_path / "models" / "mirror_vqe_n4_model.json").read_text())
    assert {row["repetitions"] for row in model["rows"]} == {2}
    observations = Profiler.load(tmp_path / "observations.jsonl")
    assert {o["job_id"] for o in observations} == {r["job_id"] for r in rows}
    telemetry = json.loads((tmp_path / "telemetry.json").read_text())
    assert telemetry["collectors"]["psutil"]["available"] and telemetry["samples"]
    assert len(list((tmp_path / "runs").rglob("*.json"))) == len(rows)


@pytest.mark.aer
def test_a_failing_entry_is_recorded_and_the_experiment_continues(tmp_path):
    broken = tmp_path / "broken.qasm"
    broken.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nhh q[0];\n')
    spec = {
        "runtime": {"backends": [{"id": "local", "kind": "local"}, {"id": "dev", "kind": "aer"}]},
        "workloads": [{"qasm": str(broken), "mirror": True}, {"qasm": VQE_N4, "mirror": True}],
        "runs": [{"label": "unmitigated", "technique": "unmitigated", "backend": "dev", "options": {"shots": 100}}]}
    rows = run_experiment(spec, output_dir=tmp_path / "out")
    assert [(r["workload"], r["status"]) for r in rows] == [("mirror_broken", "error"), ("mirror_vqe_n4", "completed")]
    assert "OpenQASM 2 import failed" in rows[0]["reason"]
    with open(tmp_path / "out" / "summary.csv") as handle:
        assert [r["status"] for r in csv.DictReader(handle)] == ["error", "completed"]
    observations = Profiler.load(tmp_path / "out" / "observations.jsonl")
    assert {o["job_id"] for o in observations} == {rows[1]["job_id"]}  # pyright: ignore[reportUnhashable]


def test_a_runtime_that_cannot_be_built_is_recorded_for_every_workload(tmp_path):
    spec = {
        "runtime": {"backends": [{"id": "dev", "kind": "aer", "device": "fake_nonexistent"}]},
        "workloads": [{"qasm": VQE_N4, "mirror": True}, {"trotter": {"num_qubits": 2}}],
        "runs": [{"label": "unmitigated", "technique": "unmitigated", "backend": "dev"}]}
    rows = run_experiment(spec, output_dir=tmp_path)
    assert [(r["workload"], r["status"]) for r in rows] == [("mirror_vqe_n4", "error"), ("trotter_n2", "error")]
    assert "unknown fake device 'fake_nonexistent'" in rows[0]["reason"]
    assert (tmp_path / "summary.csv").exists()


def test_ibm_backend_statistics_from_recorded_properties():
    from llqm.backends.ibm.aer import fake_device

    properties = fake_device("fake_manila").properties()
    backend = SimpleNamespace(properties=lambda: properties, status=lambda: SimpleNamespace(pending_jobs=7))
    service = SimpleNamespace(backend=lambda name: backend, instances=lambda: [{"crn": "crn:a"}],
                              usage=lambda: {"usage_consumed_seconds": 12, "usage_limit_seconds": 600})
    (row,) = backend_error_stats(service, ["ibm_mock"])
    readouts = [properties.readout_error(q) for q in range(5)]
    assert row["pending_jobs"] == 7 and row["readout_error_count"] == 5
    assert row["readout_error_median"] == pytest.approx(sorted(readouts)[2])
    assert row["2q_error_count"] == 8 and row["broken_couplings"] == 0
    assert instance_usage(service) == [{"instance": "crn:a", "usage_consumed_seconds": 12, "usage_limit_seconds": 600}]
