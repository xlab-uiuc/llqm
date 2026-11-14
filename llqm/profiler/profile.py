"""Profiling observations recorded from task results and continuation runs.

The Post-processor reports every recorded task result and handler run to
the Profiler, which stores one JSON observation per report. An observation
connects timing and usage to the application, stage, technique and
implementation, configuration, backend, layout, and calibration snapshots,
and keeps each measurement's evidence status (observed, estimated,
unavailable). Queue waits and execution time stay separate. Reports whose
outputs were discarded or rejected are still observations, because their
cost was real; duplicates are not recorded twice.

Raw observations are kept apart from fitted models (``profiler.models``),
which are built from them with an explicit basis. Observations can be
appended to a JSON-lines file as they arrive and exported later.
"""

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
import json
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from llqm.common.measurement import Measurement
from llqm.common.types import JSONObject
from llqm.core.continuation import Continuation
from llqm.core.job import JobContext, ReportDisposition
from llqm.core.result import ContinuationRun, ResourceUsage, TaskResult, TaskTiming
from llqm.core.task import Task

__all__ = ["Profiler", "measurement_json", "timing_json", "usage_json", "circuit_features"]


def measurement_json(value: Measurement) -> JSONObject:
    """Return a measurement as ``{"value", "status"}``."""
    return {"value": value.value, "status": str(value.status)}


def timing_json(timing: TaskTiming) -> JSONObject:
    """Return queue waits and execution time with their evidence status."""
    data = {name: measurement_json(getattr(timing, name))
            for name in ("llqm_queue_wait_s", "backend_queue_wait_s", "execution_time_s")}
    data["started_at"] = None if timing.started_at is None else timing.started_at.isoformat()
    data["finished_at"] = None if timing.finished_at is None else timing.finished_at.isoformat()
    return data


def usage_json(usage: ResourceUsage) -> JSONObject:
    """Return every usage field with its evidence status."""
    return {name: measurement_json(getattr(usage, name))
            for name in ("quantum_time_s", "shots", "cpu_time_s", "gpu_time_s",
                         "peak_memory_bytes", "peak_gpu_memory_bytes")}


def circuit_features(circuit: Any) -> JSONObject | None:
    """Return width, size, depth, and gate counts of a circuit, or None for non-circuits."""
    count_ops = getattr(circuit, "count_ops", None)
    if count_ops is None:
        return None
    ops = {name: int(n) for name, n in count_ops().items()}
    two_qubit = sum(1 for inst in circuit.data if len(inst.qubits) == 2)
    active = len({circuit.find_bit(q).index for inst in circuit.data
                  if inst.operation.name not in ("barrier", "delay") for q in inst.qubits})
    return {"num_qubits": circuit.num_qubits, "active_qubits": active, "size": circuit.size(),
            "depth": circuit.depth(), "two_qubit_gates": two_qubit, "ops": ops}


class Profiler:
    """Collect observations, optionally appending them to a JSON-lines file.

    ``clock`` supplies UTC timestamps for observation records. Listeners
    (``subscribe``) receive each observation after it is stored, which is
    how models are refreshed from new evidence.
    """

    def __init__(self, path: str | Path | None = None, *,
                 clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        """Create an empty profiler writing to ``path`` when given."""
        self._path = None if path is None else Path(path)
        self._clock = clock
        self._lock = Lock()
        self._observations: list[JSONObject] = []
        self._seen: set[str] = set()
        self._listeners: list[Callable[[JSONObject], None]] = []

    def subscribe(self, listener: Callable[[JSONObject], None]) -> None:
        """Call ``listener`` with every new observation."""
        with self._lock:
            self._listeners.append(listener)

    def observations(self, *, job_id: str | None = None, kind: str | None = None) -> list[JSONObject]:
        """Return stored observations, optionally for one job or kind."""
        with self._lock:
            return [o for o in self._observations
                    if (job_id is None or o["job_id"] == job_id) and (kind is None or o["kind"] == kind)]

    def export(self, path: str | Path, *, job_ids: Iterable[str] | None = None) -> int:
        """Write observations (all, or for ``job_ids``) as JSON lines; return how many."""
        wanted = None if job_ids is None else set(job_ids)
        rows = [o for o in self.observations() if wanted is None or o["job_id"] in wanted]
        with open(path, "w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        return len(rows)

    @staticmethod
    def load(path: str | Path) -> list[JSONObject]:
        """Read observations written by ``export`` or a profiler path."""
        with open(path) as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def record(self, observation: JSONObject) -> None:
        """Store one observation (deduplicated by its report ID) and notify listeners."""
        with self._lock:
            key = f"{observation['kind']}:{observation.get('report_id')}"
            if observation.get("report_id") is not None and key in self._seen:
                return
            self._seen.add(key)
            self._observations.append(observation)
            listeners = tuple(self._listeners)
            if self._path is not None:
                with open(self._path, "a") as handle:
                    handle.write(json.dumps(observation) + "\n")
        for listener in listeners:
            listener(observation)

    def _common(self, job: JobContext, kind: str) -> JSONObject:
        app = job.application
        return {"observation_id": str(uuid4()), "recorded_at": self._clock().isoformat(), "kind": kind,
                "job_id": job.job_id, "application_id": app.application_id, "application_name": app.name,
                "application_metadata": app.metadata}

    def record_task(self, job: JobContext, task: Task, result: TaskResult,
                    disposition: ReportDisposition) -> None:
        """Record the observation for one task result."""
        if disposition is ReportDisposition.DUPLICATE:
            return
        circuit = getattr(task.operation, "circuit", None)
        observation = {
            **self._common(job, "task"), "report_id": result.result_id, "subject_id": task.task_id,
            "plan_version": task.plan_version, "attempt_id": _attempt_of(job, task.plan_version),
            "stage": task.stage, "technique": task.technique, "implementation": task.implementation,
            "configuration": task.configuration, "layout": task.layout,
            "task_type": f"{task.task_type.resource}/{task.task_type.interface}",
            "bound_backend_id": task.backend_id, "backend_id": result.backend_id,
            "planned_snapshot_ids": list(task.calibration_snapshot_ids),
            "execution_snapshot_id": result.execution_calibration_snapshot_id,
            "requested_shots": getattr(task.operation, "shots", None),
            "requested_resources": {"cpu_cores": task.resources.cpu_cores,
                                    "capabilities": list(task.resources.capabilities)},
            "circuit": None if circuit is None else circuit_features(circuit),
            "status": str(result.status), "disposition": str(disposition), "error": result.error,
            "timing": timing_json(result.timing), "usage": usage_json(result.usage), "metadata": result.metadata,
        }
        self.record(observation)

    def record_run(self, job: JobContext, continuation: Continuation, run: ContinuationRun,
                   disposition: ReportDisposition) -> None:
        """Record the observation for one continuation handler run."""
        if disposition is ReportDisposition.DUPLICATE:
            return
        observation = {
            **self._common(job, "continuation"), "report_id": run.run_id,
            "subject_id": continuation.continuation_id, "plan_version": continuation.plan_version,
            "attempt_id": _attempt_of(job, continuation.plan_version), "stage": continuation.stage,
            "technique": continuation.technique, "implementation": continuation.implementation,
            "configuration": {}, "fan_in": len(continuation.required_task_ids),
            "requires_common_snapshot": continuation.requires_common_snapshot,
            "status": str(run.status), "disposition": str(disposition), "error": run.error,
            "published_artifact_ids": list(run.published_artifact_ids),
            "timing": timing_json(run.timing), "usage": usage_json(run.usage), "metadata": run.metadata,
        }
        self.record(observation)

    def record_outcome(self, job: JobContext) -> None:
        """Record a job's terminal outcome with its budget assessments."""
        outcome = job.outcome
        if outcome is None:
            return
        observation = {
            **self._common(job, "outcome"), "report_id": f"outcome:{job.job_id}", "status": str(outcome.status),
            "reason": outcome.reason, "attempt_id": outcome.attempt_id,
            "candidate_artifact_id": outcome.candidate_artifact_id, "fidelity_passed": outcome.fidelity_passed,
            "fidelity_assessment": outcome.fidelity_assessment,
            "budgets": {name: {"state": str(a.state), "limit": a.limit, "observed": a.observed,
                               "estimated": a.estimated, "reserved": a.reserved, "missing": a.missing}
                        for name, a in job.budget_assessments().items()},
        }
        self.record(observation)


def _attempt_of(job: JobContext, plan_version: int) -> int | None:
    """Return the attempt that owns ``plan_version``."""
    for attempt in job.attempts.values():
        if plan_version in attempt.plan_versions:
            return attempt.attempt_id
    return None
