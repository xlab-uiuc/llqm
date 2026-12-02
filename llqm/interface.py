"""Accepting application requests and returning job outcomes.

``run_openqasm`` runs one OpenQASM program end to end on a fresh runtime
and returns its job, whose records stay inspectable. ``describe_job``
summarizes a job as JSON: outcome, final artifact, the artifact provenance
chain, and every task and continuation run with labelled usage. ``main``
is the ``llqm`` command-line entry point; see docs/running-llqm.md.
"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from llqm.common.measurement import Measurement
from llqm.common.types import JSONObject
from llqm.core.application import Constraints, Hints
from llqm.core.job import JobContext, JobStatus
from llqm.core.result import ResourceUsage, TaskTiming
from llqm.frontends.openqasm import OpenQASMFrontend
from llqm.master import LLQMMaster, default_backends

__all__ = ["describe_job", "main", "run_openqasm", "run_program"]


def run_openqasm(source: str | Path, *, shots: int = 1024, seed: int | None = None,
                 optimization_level: int = 0, technique: str = "unmitigated", backend: str = "aer",
                 constraints: Constraints | None = None, timeout: float | None = None) -> JobContext:
    """Run an OpenQASM program or file on a local runtime and return the ended job.

    The technique and backend are selected explicitly. The default
    runtime provides the local CPU backend and a noiseless Aer simulator.
    A job still running after ``timeout`` seconds is ended as CANCELLED
    and its queued work is cancelled. A submission already running on a
    backend cannot be interrupted, so this returns only after it finishes;
    ``timeout`` bounds the job's outcome, not the wall time of the call.
    """

    if constraints is None:
        constraints = Constraints()

    application = OpenQASMFrontend().convert(
        source, hints=Hints(techniques=(technique,), backends=(backend,)), constraints=constraints,
    )
    options = {"shots": shots, "seed": seed, "optimization_level": optimization_level}
    with LLQMMaster() as master:
        job = master.submit(application, technique_options=options)
        try:
            master.wait(job, timeout)
        except TimeoutError:
            if job.status is JobStatus.ACTIVE:
                job.terminate(JobStatus.CANCELLED, reason=f"not finished within {timeout} s")
                master.job_changed(job)
    return job


def _measurement(value: Measurement) -> JSONObject:
    return {"value": value.value, "status": str(value.status)}


def _timing(timing: TaskTiming) -> JSONObject:
    return {name: _measurement(getattr(timing, name))
            for name in ("llqm_queue_wait_s", "backend_queue_wait_s", "execution_time_s")}


def _usage(usage: ResourceUsage) -> JSONObject:
    return {name: _measurement(getattr(usage, name))
            for name in ("quantum_time_s", "shots", "cpu_time_s", "gpu_time_s",
                         "peak_memory_bytes", "peak_gpu_memory_bytes")}


def describe_job(job: JobContext) -> JSONObject:
    """Return a JSON summary of a job's outcome, final artifact, provenance, and usage."""
    outcome, application = job.outcome, job.application
    tasks, artifacts, results, runs = job.tasks, job.artifacts, job.results, job.continuation_runs
    result_by_task = {r.task_id: r for r in results.values()}
    run_by_continuation = {r.continuation_id: r for r in runs.values()}

    # Walk the final artifact's dependencies breadth first, back to the program's preparation.
    candidate = None if outcome is None else outcome.candidate_artifact_id
    provenance, pending = [], [] if candidate is None else [candidate]
    while pending:
        artifact = artifacts[pending.pop(0)]
        entry = {"artifact_id": artifact.artifact_id, "kind": artifact.kind,
                 "output_name": artifact.output_name, "backend_id": artifact.backend_id,
                 "plan_version": artifact.plan_version, "dependency_ids": list(artifact.dependency_ids),
                 "calibration_snapshot_ids": list(artifact.calibration_snapshot_ids)}
        if artifact.producer_task_id is not None:
            task = tasks[artifact.producer_task_id]
            entry["producer"] = {"task_id": task.task_id, "stage": task.stage,
                                 "result_id": artifact.metadata.get("result_id")}
        else:
            continuation = job.continuations[artifact.producer_continuation_id]
            run = run_by_continuation.get(continuation.continuation_id)
            entry["producer"] = {"continuation_id": continuation.continuation_id,
                                 "stage": continuation.stage,
                                 "run_id": None if run is None else run.run_id}
        provenance.append(entry)
        pending.extend(artifact.dependency_ids)

    final = None
    if candidate is not None:
        artifact = artifacts[candidate]
        data = artifact.data
        final = {"artifact_id": artifact.artifact_id, "kind": artifact.kind,
                 "metadata": artifact.metadata, "configuration": artifact.configuration,
                 "data": dict(sorted(data.items())) if isinstance(data, dict) else repr(data)}

    target = application.constraints.fidelity_target
    return {
        "job_id": job.job_id,
        "application": {"name": application.name, "source_format": application.source_format,
                        "num_qubits": getattr(application.program, "num_qubits", None),
                        "metadata": application.metadata},
        "status": str(job.status),
        "reason": None if outcome is None else outcome.reason,
        "fidelity": {"target": target, "assessed": outcome is not None and outcome.fidelity_passed is not None,
                     "passed": None if outcome is None else outcome.fidelity_passed,
                     "assessment": None if outcome is None else outcome.fidelity_assessment},
        "final_artifact": final,
        "provenance": provenance,
        "tasks": [{
            "task_id": task.task_id, "stage": task.stage, "technique": task.technique,
            "type": f"{task.task_type.resource}/{task.task_type.interface}",
            "bound_backend_id": task.backend_id, "continuation_id": task.continuation_id,
            "state": str(job.task_states[task.task_id]), "configuration": task.configuration,
            "layout": task.layout,
            "result": None if (r := result_by_task.get(task.task_id)) is None else {
                "result_id": r.result_id, "status": str(r.status), "backend_id": r.backend_id,
                "error": r.error, "execution_calibration_snapshot_id": r.execution_calibration_snapshot_id,
                "timing": _timing(r.timing), "usage": _usage(r.usage), "metadata": r.metadata},
        } for task in sorted(tasks.values(), key=lambda t: t.created_at)],
        "continuation_runs": [{
            "continuation_id": run.continuation_id, "stage": job.continuations[run.continuation_id].stage,
            "status": str(run.status), "error": run.error,
            "published_artifact_ids": list(run.published_artifact_ids),
            "timing": _timing(run.timing), "usage": _usage(run.usage), "metadata": run.metadata,
        } for run in sorted(runs.values(), key=lambda r: r.created_at)],
        "budgets": {name: {"state": str(a.state), "limit": a.limit, "observed": a.observed,
                           "estimated": a.estimated, "reserved": a.reserved, "missing": a.missing}
                    for name, a in job.budget_assessments().items()},
    }


def run_program(source: str | Path, *, technique: str = "unmitigated", backend: str = "aer",
                technique_options: dict | None = None, observables: tuple[str, ...] = (), mirror: bool = False,
                references: str | None = None, constraints: Constraints | None = None, device: str | None = None,
                config: str | Path | None = None, layout: str | None = None, layout_options: dict | None = None,
                timeout: float | None = None, observations_path: str | Path | None = None) -> JobContext:
    """Run a QASM program with any technique on a configured or default runtime; return the ended job.

    ``observables`` are Pauli labels or ``average_z``; ``mirror`` applies
    the explicit mirror transformation; ``references="statevector"``
    attaches exact references; ``device`` adds a fake-device Aer backend
    named ``device``; ``config`` loads a runtime configuration instead.
    """
    from dataclasses import replace

    from llqm.applications.workloads import average_z_observable, mirror_application, with_exact_references
    from llqm.config import load_config
    from llqm.frontends.qiskit import to_sparse_pauli_op

    if constraints is None:
        constraints = Constraints()

    hints = Hints(techniques=(technique,), backends=(backend,), layouts=(layout,) if layout else ())
    application = OpenQASMFrontend().convert(source, hints=hints, constraints=constraints)
    n = application.program.num_qubits
    if observables:
        application = replace(application, observables=tuple(
            average_z_observable(n) if o == "average_z" else to_sparse_pauli_op(o, n) for o in observables))
    if mirror:
        application = mirror_application(application)
    elif references == "statevector" and application.observables:
        application = with_exact_references(application)
    if config is not None:
        master = LLQMMaster.from_config(load_config(config))
    else:
        from llqm.backends.ibm.aer import AerAdapter

        backends = list(default_backends()) + ([AerAdapter(backend_id="device", device=device)] if device else [])
        master = LLQMMaster(backends=backends)
    with master:
        job = master.submit(application, technique_options=technique_options or {}, layout_options=layout_options)
        try:
            master.wait(job, timeout)
        except TimeoutError:
            if job.status is JobStatus.ACTIVE:
                job.terminate(JobStatus.CANCELLED, reason=f"not finished within {timeout} s")
                master.job_changed(job)
    if observations_path is not None:
        master.profiler.export(observations_path)
    return job


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llqm", description="Low-Level Quantum Machine")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an OpenQASM program end to end",
                              description="Run an OpenQASM 2/3 program through the LLQM task, result, "
                                          "and continuation path and print a JSON job summary.")
    run.add_argument("source", type=Path, help="OpenQASM file")
    run.add_argument("--shots", type=int, default=None, help="shots per measured circuit (default 1024)")
    run.add_argument("--seed", type=int, default=None, help="seed for transpilation and simulator sampling")
    run.add_argument("--optimization-level", type=int, default=None, choices=range(4),
                     help="transpiler optimization level (default 0)")
    run.add_argument("--technique", default="unmitigated",
                     help="technique: unmitigated, zne, pec, pna, sqd, ibm_estimator (default unmitigated)")
    run.add_argument("--technique-options", type=json.loads, default=None, help="technique options as JSON")
    run.add_argument("--backend", default=None, help="quantum backend ID (default aer, or device with --device)")
    run.add_argument("--device", default=None, help="add a fake-device Aer backend named 'device' (e.g. fake_fez)")
    run.add_argument("--config", type=Path, default=None, help="runtime configuration file (JSON or TOML)")
    run.add_argument("--observable", action="append", default=[],
                     help="Pauli label to estimate (repeatable), or average_z; omit for sampling")
    run.add_argument("--mirror", action="store_true", help="run U followed by U^-1 with the average-Z reference")
    run.add_argument("--reference", choices=["statevector"], default=None, help="attach exact references")
    run.add_argument("--layout", default=None, help="layout decision: esp_best, esp_worst, or transpiler")
    run.add_argument("--layout-options", type=json.loads, default=None, help="layout options as JSON")
    run.add_argument("--shot-budget", type=int, default=None, help="maximum total shots")
    run.add_argument("--fidelity-target", type=float, default=None,
                     help="minimum reference agreement; needs a reference (--mirror or --reference)")
    run.add_argument("--quantum-time-budget", type=float, default=None,
                     help="QPU seconds (needs a backend that reports QPU time)")
    run.add_argument("--classical-time-budget", type=float, default=None, help="CPU/GPU seconds (not enforceable yet)")
    run.add_argument("--memory-budget", type=int, default=None, help="peak bytes (not enforceable yet)")
    run.add_argument("--timeout", type=float, default=None,
                     help="cancel the job if it has not ended after this many seconds "
                          "(a running simulation still finishes before the command returns)")
    run.add_argument("--observations", type=Path, default=None, help="write profiler observations (JSON lines)")
    run.add_argument("--output", type=Path, default=None, help="also write the JSON summary to this file")
    run.add_argument("--log-level", default="WARNING", help="Python logging level (default WARNING)")
    experiment = commands.add_parser("experiment", help="run an experiment specification (JSON)")
    experiment.add_argument("spec", type=Path)
    experiment.add_argument("--output-dir", type=Path, default=None)
    experiment.add_argument("--timeout", type=float, default=None, help="per-job timeout in seconds")
    experiment.add_argument("--log-level", default="WARNING")
    stats = commands.add_parser("telemetry-stats", help="summarize a run-level telemetry CSV")
    stats.add_argument("csv", type=Path)
    for name, text in (("ibm-stats", "collect IBM backend error statistics (needs credentials)"),
                       ("ibm-usage", "show IBM Runtime instance usage (needs credentials)")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--token-env", default=None, help="environment variable holding the token")
        command.add_argument("--token-file", default=None, help="key file with 'apikey' or '_all_keys'")
        command.add_argument("--token-name", default=None, help="key name within the key file")
        command.add_argument("--output", type=Path, default=None, help="CSV output")
        if name == "ibm-stats":
            command.add_argument("backends", nargs="+")
    return parser


def _service(args):
    from qiskit_ibm_runtime import QiskitRuntimeService

    from llqm.config import read_token

    options = {k: v for k, v in (("token_env", args.token_env), ("token_file", args.token_file),
                                 ("token_name", args.token_name)) if v}
    return QiskitRuntimeService(token=read_token(options))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return 0 on success and 1 otherwise."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=getattr(args, "log_level", "WARNING").upper(),
                        format="%(levelname)s %(name)s: %(message)s")
    if args.command == "experiment":
        from llqm.experiments.runner import load_spec, run_experiment

        rows = run_experiment(load_spec(args.spec), output_dir=args.output_dir, timeout=args.timeout)
        print(json.dumps({"runs": len(rows), "statuses": sorted({r["status"] for r in rows})}))
        return 0 if all(r["status"] == "completed" for r in rows) else 1
    if args.command == "telemetry-stats":
        import csv as _csv

        from llqm.telemetry import telemetry_stats

        with open(args.csv) as handle:
            samples = [{k: (float(v) if v not in ("", None) and k != "timestamp" else (v or None))
                        for k, v in row.items()} for row in _csv.DictReader(handle)]
        print(json.dumps(telemetry_stats(samples), indent=2))
        return 0
    if args.command in ("ibm-stats", "ibm-usage"):
        from llqm.experiments.ibm_stats import backend_error_stats, instance_usage, write_rows

        service = _service(args)
        rows = backend_error_stats(service, args.backends) if args.command == "ibm-stats" else instance_usage(service)
        if args.output:
            write_rows(rows, args.output)
        print(json.dumps(rows, indent=2, default=str))
        return 0
    if args.shots is not None and args.shots <= 0:
        print("llqm: --shots must be positive", file=sys.stderr)
        return 2
    constraints = Constraints(
        fidelity_target=args.fidelity_target, shot_budget=args.shot_budget,
        quantum_time_budget_s=args.quantum_time_budget, classical_time_budget_s=args.classical_time_budget,
        memory_budget_bytes=args.memory_budget,
    )
    options = dict(args.technique_options or {})
    for key, value in (("shots", args.shots), ("seed", args.seed), ("optimization_level", args.optimization_level)):
        if value is not None:
            options.setdefault(key, value)
    if args.technique == "unmitigated":
        options.setdefault("shots", 1024)
    backend = args.backend or ("device" if args.device else "aer")
    job = run_program(args.source, technique=args.technique, backend=backend, technique_options=options,
                      observables=tuple(args.observable), mirror=args.mirror, references=args.reference,
                      constraints=constraints, device=args.device, config=args.config, layout=args.layout,
                      layout_options=args.layout_options, timeout=args.timeout, observations_path=args.observations)
    text = json.dumps(describe_job(job), indent=2, default=str)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n")
    return 0 if job.status is JobStatus.COMPLETED else 1
