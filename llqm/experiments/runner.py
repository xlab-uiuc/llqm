"""Experiment workflows run entirely through LLQM jobs.

An experiment specification (JSON) lists workloads, runs, and how often to
repeat them. Every run of every repetition is its own LLQM job with its own
derived seed; nothing is aggregated inside a job. The runner writes:

- ``runs/<workload>/<run>/rep<k>.json``: the job summary (``describe_job``)
  with the run's request;
- ``summary.csv`` and ``summary.json``: one row per job with values,
  references, scores, shots, QPU tasks, quantum and classical time, and the
  execution time of every stage (for phase breakdowns). A run entry that
  fails (an unreadable workload, an unbuildable backend) is logged and
  recorded as a row with status ``error`` with the exception as its reason.
  The summary is written even if the
  experiment is interrupted;
- ``observations.jsonl``: every Profiler observation;
- ``models/<name>.json``: configuration models built by ``model`` runs;
- ``telemetry.csv`` and ``telemetry.json`` when telemetry is enabled.

Specification fields:

.. code-block:: json

    {"name": "zne_vs_pec", "output_dir": "out", "repetitions": 3, "seed": 7,
     "runtime": {"backends": [{"id": "local", "kind": "local"},
                              {"id": "dev", "kind": "aer", "device": "fake_fez"}]},
     "telemetry": {"enabled": true, "interval_s": 1.0, "perf": false},
     "workloads": [{"qasm": "qem_profiler/experiments/vqe_n4.qasm", "mirror": true}],
     "runs": [{"label": "unmitigated", "technique": "unmitigated", "backend": "dev",
               "options": {"shots": 4096}},
              {"label": "zne", "technique": "zne", "backend": "dev",
               "grid": {"mode": ["pipelined", "barrier"]}},
              {"label": "pna_model", "technique": "pna", "backend": "dev",
               "model": {"grid": {"num_terms_to_measure": [100, 500], "shots": [512, 1024]},
                         "tolerance": 0.01}}]}

A workload is ``{"qasm": path}`` or ``{"trotter": {"num_qubits", "steps"}}``,
with ``mirror`` (explicit, default false), ``observable`` (``average_z``
or null for sampling), ``references`` (``statevector`` to attach exact
references), and ``fidelity_target``. A run names a technique, backend,
options, an optional ``grid`` of option lists (a sweep), optional
``layout`` (an ``EspLayout`` strategy, configured with
``layout_options``; the run's master uses that layout policy),
``max_refreshes``, and
optional ``drift`` (``{"after_s", "error_scale"}``) that recalibrates the
run's device backend while the job runs. A ``model`` run measures its grid
(with the experiment's repetitions), builds a configuration model, and then
runs the configuration it selects.
"""

import csv
import itertools
import json
import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llqm.applications.workloads import (
    mirror_application,
    qasm_benchmark,
    trotter_application,
    with_exact_references,
)
from llqm.config import RuntimeConfig
from llqm.core.application import Application, Constraints, Hints
from llqm.core.job import JobContext, describe_job
from llqm.master import LLQMMaster
from llqm.policy.layout import EspLayout
from llqm.profiler.models import (
    build_configuration_model,
    calibration_key,
    circuit_fingerprint,
    job_costs,
)

__all__ = ["run_experiment", "load_spec", "build_workload", "expand_grid", "summary_row"]

_LOG = logging.getLogger(__name__)

SUMMARY_FIELDS = ("workload", "run", "configuration", "repetition", "seed", "job_id", "status", "reason",
                  "candidate_kind", "value", "std_error", "raw_value", "reference", "score", "fidelity_passed",
                  "executed_shots", "qpu_tasks", "quantum_time_s", "classical_task_wall_s", "handler_wall_s",
                  "simulation_time_s", "simulation_overhead_s", "attempts", "stage_times")


def load_spec(path: str | Path) -> dict[str, Any]:
    """Read an experiment specification (JSON, or TOML for ``.toml`` files)."""
    path = Path(path)
    if path.suffix == ".toml":
        import tomllib

        return tomllib.loads(path.read_text())
    return json.loads(path.read_text())


def build_workload(spec: Mapping[str, Any], *, technique: str, backend: str) -> Application:
    """Build the Application for one workload entry and one run's selections."""
    hints = Hints(techniques=(technique,), backends=(backend,))
    constraints = Constraints(fidelity_target=spec.get("fidelity_target"), shot_budget=spec.get("shot_budget"))
    if "qasm" in spec:
        app = qasm_benchmark(spec["qasm"], hints=hints, constraints=constraints, observable=spec.get("observable", "average_z"))
    elif "trotter" in spec:
        params = dict(spec["trotter"])
        app = trotter_application(params["num_qubits"], params.get("steps", 10), hints=hints, constraints=constraints)
    else:
        raise ValueError("a workload needs 'qasm' or 'trotter'")
    if spec.get("mirror"):
        app = mirror_application(app)
        if spec.get("observable", "average_z") is None:
            app = replace(app, observables=(), ideal_expectation_values=())
    elif spec.get("references") == "statevector" and app.observables:
        app = with_exact_references(app)
    return app


def expand_grid(options: Mapping[str, Any], grid: Mapping[str, Sequence[Any]] | None) -> list[dict[str, Any]]:
    """Return the option sets of a sweep: ``options`` combined with every grid point."""
    if not grid:
        return [dict(options)]
    keys = list(grid)
    return [{**options, **dict(zip(keys, values, strict=False))} for values in itertools.product(*(grid[k] for k in keys))]


def _workload_name(spec: Mapping[str, Any]) -> str:
    base = Path(spec["qasm"]).stem if "qasm" in spec else f"trotter_n{spec['trotter']['num_qubits']}"
    return f"mirror_{base}" if spec.get("mirror") else base


def summary_row(job: JobContext, **fields: Any) -> dict[str, Any]:
    """Return the summary row of a finished job."""
    outcome = job.outcome
    final = None if outcome is None or outcome.candidate_artifact_id is None else job.artifacts[outcome.candidate_artifact_id]
    data = final.data if final is not None else None
    value = std = raw = None
    if final is not None and final.kind == "expectation_values":
        value, std = data["values"][0], data["std_errors"][0]
        raw = (data.get("raw_values") or [None])[0]
    elif final is not None and final.kind == "sqd_energies":
        value = data["energy"]
    reference = job.application.ideal_expectation_values[0] if job.application.ideal_expectation_values else None
    assessment = None if outcome is None else outcome.fidelity_assessment
    stages: dict[str, float] = {}
    simulation = overhead = None
    for result in job.results.values():
        stage = job.tasks[result.task_id].stage
        wall = result.timing.execution_time_s.value or 0.0
        stages[stage] = stages.get(stage, 0.0) + wall
        # Determine if we have ran on a simulator
        sim_s = result.metadata.get("simulator_time_taken_execute_s")
        if sim_s is not None:

            # The simulator provides these values, so we should pass them through
            # TODO: Seems a bit too coded for a particular simulator, 
            # maybe we can find something more generic?

            sim_s = min(float(sim_s), wall)  # pyright: ignore[reportArgumentType]  (untyped result metadata)
            stages[f"{stage}:simulation"] = stages.get(f"{stage}:simulation", 0.0) + sim_s
            stages[f"{stage}:overhead"] = stages.get(f"{stage}:overhead", 0.0) + (wall - sim_s)
            simulation = (simulation or 0.0) + sim_s
            overhead = (overhead or 0.0) + (wall - sim_s)
    for run in job.continuation_runs.values():
        stage = job.continuations[run.continuation_id].stage
        stages[f"{stage}:handler"] = stages.get(f"{stage}:handler", 0.0) + (run.timing.execution_time_s.value or 0.0)
    costs = job_costs(job)
    return {**fields, "job_id": job.job_id, "status": str(job.status), "reason": None if outcome is None else outcome.reason,
            "candidate_kind": None if final is None else final.kind, "value": value, "std_error": std,
            "raw_value": raw, "reference": reference, "score": None if assessment is None else assessment["score"],
            "fidelity_passed": None if outcome is None else outcome.fidelity_passed,
            "executed_shots": costs["executed_shots"], "qpu_tasks": costs["qpu_tasks"],
            "quantum_time_s": costs["quantum_time_s"] if costs["complete"]["quantum_time_s"] else None,
            "classical_task_wall_s": costs["classical_task_wall_s"], "handler_wall_s": costs["handler_wall_s"],
            "simulation_time_s": simulation, "simulation_overhead_s": overhead,
            "attempts": len(job.attempts), "stage_times": stages}


class _Recalibrator(threading.Thread):
    """Recalibrate a device backend after a delay, to inject drift into a running job."""

    def __init__(self, adapter: Any, after_s: float, error_scale: float) -> None:
        super().__init__(daemon=True)
        self._adapter, self._after, self._scale = adapter, after_s, error_scale
        self.applied_at: str | None = None

    def run(self) -> None:
        threading.Event().wait(self._after)
        self._adapter.recalibrate(error_scale=self._scale)
        self.applied_at = datetime.now(UTC).isoformat()


def run_experiment(spec: Mapping[str, Any], *, output_dir: str | Path | None = None,
                   timeout: float | None = None) -> list[dict[str, Any]]:
    """Run an experiment specification and return its summary rows."""
    out = Path(output_dir or spec.get("output_dir") or f"llqm_experiment_{datetime.now(UTC):%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(json.dumps(spec, indent=2))
    config = RuntimeConfig.from_dict(spec.get("runtime", {}))
    repetitions = int(spec.get("repetitions", 1))
    base_seed = spec.get("seed")
    telemetry_spec = spec.get("telemetry", {})
    rows: list[dict[str, Any]] = []
    telemetry = None
    if telemetry_spec.get("enabled"):
        from llqm.telemetry import PerfCollector, PsutilCollector, RunTelemetry

        collectors = [PsutilCollector()] + ([PerfCollector()] if telemetry_spec.get("perf") else [])
        telemetry = RunTelemetry(collectors, interval_s=telemetry_spec.get("interval_s", 1.0))
        telemetry.start()
    try:
        for run in spec["runs"]:
            try:
                layout_policy = EspLayout(run["layout"], **run.get("layout_options", {})) if run.get("layout") else None
                master = LLQMMaster.from_config(config, max_refreshes=run.get("max_refreshes", 1),
                                                layout_policy=layout_policy)
            except Exception as error:
                rows += [_error_row(workload, run, error) for workload in spec["workloads"]]
                continue
            try:
                with master:
                    for workload in spec["workloads"]:
                        try:
                            _run_entry(master, run, workload, repetitions, base_seed, out, timeout, rows)
                        except Exception as error:
                            rows.append(_error_row(workload, run, error))
            finally:
                with open(out / "observations.jsonl", "a") as handle:
                    for observation in master.profiler.observations():
                        handle.write(json.dumps(observation) + "\n")
    finally:
        if telemetry is not None:
            telemetry.stop()
            telemetry.write_csv(out / "telemetry.csv")
            (out / "telemetry.json").write_text(json.dumps(telemetry.describe()))
        _write_summary(out, rows)
    return rows


def _error_row(workload: Mapping[str, Any], run: Mapping[str, Any], error: Exception) -> dict[str, Any]:
    """Return the summary row of a run entry that resulted in an error."""
    _LOG.exception("run %r on workload %r failed", run.get("label", run.get("technique")), workload)
    try:
        name = _workload_name(workload)
    except (KeyError, TypeError):
        name = json.dumps(workload, default=str)
    return {"workload": name, "run": run.get("label", run.get("technique")), "status": "error",
            "reason": f"{type(error).__name__}: {error}"}


def _seed(base: int | None, *keys: int) -> int | None:
    from llqm.techniques.estimation import derive_seed

    return derive_seed(base, *keys)


def _run_entry(master: LLQMMaster, run: Mapping[str, Any], workload: Mapping[str, Any], repetitions: int,
               base_seed: int | None, out: Path, timeout: float | None, rows: list[dict[str, Any]]) -> None:
    """Run one run entry (sweep, model, or single configuration) on one workload.

    Each finished job's row is appended to ``rows`` when it finished,
    including jobs that failed to build or run.
    """
    name = _workload_name(workload)
    label = run.get("label", run["technique"])
    app = build_workload(workload, technique=run["technique"], backend=run["backend"])
    request = {}
    if "model" in run:
        model_spec = run["model"]
        runs = []
        for index, options in enumerate(expand_grid(run.get("options", {}), model_spec["grid"])):
            for rep in range(repetitions):
                job, row = _submit(master, app, options, request, name, f"{label}:model", index, rep, base_seed,
                                   out, timeout)
                runs.append((options, job))
                rows.append(row)
        adapter = master.backends.get(run["backend"])
        basis = {"circuit_sha256": circuit_fingerprint(app.program), "backend_id": run["backend"],
                 "technique": run["technique"],
                 "implementation": master.techniques.create(run["technique"], run.get("options", {})).implementation,
                 "layout": None, "calibration": calibration_key(adapter.calibration_snapshot())}
        model = build_configuration_model(basis, runs)
        (out / "models").mkdir(exist_ok=True)
        model.save(out / "models" / f"{name}_{label}.json")
        request = {**request, "configuration_model": model}
        configurations = [run.get("options", {})]
    else:
        configurations = expand_grid(run.get("options", {}), run.get("grid"))
    for index, options in enumerate(configurations):
        for rep in range(repetitions):
            recalibrator = None
            if run.get("drift"):
                recalibrator = _Recalibrator(master.backends.get(run["backend"]), run["drift"]["after_s"],
                                             run["drift"]["error_scale"])
            job, row = _submit(master, app, options, request, name, label, index, rep, base_seed, out, timeout,
                               recalibrator)
            rows.append(row)


def _submit(master, app, options, request, workload, label, index, rep, base_seed, out, timeout, recalibrator=None):
    seed = _seed(base_seed, index, rep)
    options = dict(options)
    if seed is not None and "seed" not in options:
        try:  # Only techniques that take a seed receive the derived one.
            master.techniques.create(app.hints.techniques[0], {**options, "seed": seed})
            options["seed"] = seed
        except ValueError:
            pass
    if recalibrator is not None:
        recalibrator.start()
    job = master.submit(app, technique_options=options, **{k: v for k, v in request.items() if v is not None})
    try:
        master.wait(job, timeout)
    except TimeoutError:
        from llqm.core.job import JobStatus

        if job.status is JobStatus.ACTIVE:
            job.terminate(JobStatus.CANCELLED, reason=f"not finished within {timeout} s")
            master.job_changed(job)
    row = summary_row(job, workload=workload, run=label, configuration=json.dumps(options, sort_keys=True),
                      repetition=rep, seed=seed)
    if recalibrator is not None:
        recalibrator.join()
        row["drift_applied_at"] = recalibrator.applied_at
        row["drift_expirations"] = [e for e in master.drift_gate.expirations if e["job_id"] == job.job_id]
    summary = describe_job(job)
    summary["request"] = {"technique_options": options, "run": label, "repetition": rep,
                          "decisions": master.preprocessor.decisions.get(job.job_id, [])}
    path = out / "runs" / workload / label.replace(":", "_") / f"cfg{index}_rep{rep}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str))
    return job, row


def _write_summary(out: Path, rows: list[dict[str, Any]]) -> None:
    (out / "summary.json").write_text(json.dumps(rows, indent=2, default=str))
    fields = list(SUMMARY_FIELDS) + sorted({k for r in rows for k in r} - set(SUMMARY_FIELDS))
    with open(out / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
