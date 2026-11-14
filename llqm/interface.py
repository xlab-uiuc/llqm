"""Accepting application requests and returning job outcomes.

``run_openqasm`` runs one OpenQASM program end to end on a fresh runtime
and returns its job, whose records stay inspectable. ``describe_job``
summarizes a job as JSON: outcome, final artifact, the artifact provenance
chain, and every task and continuation run with labelled usage. ``main``
is the ``llqm`` command-line entry point; see docs/running-llqm.md.
"""

import argparse
from collections.abc import Sequence
import json
import logging
from pathlib import Path
import sys

from llqm.common.measurement import Measurement
from llqm.common.types import JSONObject
from llqm.core.application import Constraints, Hints
from llqm.core.job import JobContext, JobStatus
from llqm.core.result import ResourceUsage, TaskTiming
from llqm.frontends.openqasm import OpenQASMFrontend
from llqm.master import LLQMMaster

__all__ = ["describe_job", "main", "run_openqasm"]


def run_openqasm(source: str | Path, *, shots: int = 1024, seed: int | None = None,
                 optimization_level: int = 0, technique: str = "unmitigated", backend: str = "aer",
                 constraints: Constraints = Constraints(), timeout: float | None = None) -> JobContext:
    """Run an OpenQASM program or file on a local runtime and return the ended job.

    The technique and backend are selected explicitly. The default
    runtime provides the local CPU backend and a noiseless Aer simulator.
    A job still running after ``timeout`` seconds is ended as CANCELLED
    and its queued work is cancelled. A submission already running on a
    backend cannot be interrupted, so this returns only after it finishes;
    ``timeout`` bounds the job's outcome, not the wall time of the call.
    """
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
                     "passed": None if outcome is None else outcome.fidelity_passed},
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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llqm", description="Low-Level Quantum Machine")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an OpenQASM program end to end",
                              description="Run an OpenQASM 2/3 program through the LLQM task, result, "
                                          "and continuation path and print a JSON job summary.")
    run.add_argument("source", type=Path, help="OpenQASM file")
    run.add_argument("--shots", type=int, default=1024, help="shots for the sampling task (default 1024)")
    run.add_argument("--seed", type=int, default=None, help="seed for transpilation and simulator sampling")
    run.add_argument("--optimization-level", type=int, default=0, choices=range(4),
                     help="transpiler optimization level for preparation (default 0)")
    run.add_argument("--technique", default="unmitigated", help="technique registry key (default unmitigated)")
    run.add_argument("--backend", default="aer", help="quantum backend ID (default aer)")
    run.add_argument("--shot-budget", type=int, default=None, help="maximum total shots")
    run.add_argument("--fidelity-target", type=float, default=None,
                     help="minimum fidelity; rejected because no estimator is available yet")
    run.add_argument("--quantum-time-budget", type=float, default=None, help="QPU seconds (not enforceable on Aer)")
    run.add_argument("--classical-time-budget", type=float, default=None, help="CPU/GPU seconds (not enforceable yet)")
    run.add_argument("--memory-budget", type=int, default=None, help="peak bytes (not enforceable yet)")
    run.add_argument("--timeout", type=float, default=None,
                     help="cancel the job if it has not ended after this many seconds "
                          "(a running simulation still finishes before the command returns)")
    run.add_argument("--output", type=Path, default=None, help="also write the JSON summary to this file")
    run.add_argument("--log-level", default="WARNING", help="Python logging level (default WARNING)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return 0 when the job completed and 1 otherwise."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    if args.shots <= 0:
        print("llqm: --shots must be positive", file=sys.stderr)
        return 2
    constraints = Constraints(
        fidelity_target=args.fidelity_target, shot_budget=args.shot_budget,
        quantum_time_budget_s=args.quantum_time_budget, classical_time_budget_s=args.classical_time_budget,
        memory_budget_bytes=args.memory_budget,
    )
    job = run_openqasm(args.source, shots=args.shots, seed=args.seed,
                       optimization_level=args.optimization_level, technique=args.technique,
                       backend=args.backend, constraints=constraints, timeout=args.timeout)
    text = json.dumps(describe_job(job), indent=2)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n")
    return 0 if job.status is JobStatus.COMPLETED else 1
