"""Cost-quality models fitted from completed jobs, kept apart from raw observations.

A ``ConfigurationModel`` tabulates measured configurations of one technique
for one circuit, backend, layout, and calibration (its ``basis``): for each
configuration, the quality scores of independent repetitions and their
measured costs. ``select_configuration`` picks the cheapest configuration
whose mean score is within a tolerance of the best mean, as the legacy
end-to-end experiment did, and refuses a model whose basis does not match
the job it would configure: a model built for another layout or
calibration never drives selection silently.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from llqm.common.types import JSONObject

__all__ = ["ConfigurationModel", "circuit_fingerprint", "calibration_key", "job_costs", "build_configuration_model",
           "select_configuration", "BASIS_FIELDS"]

BASIS_FIELDS = ("circuit_sha256", "backend_id", "technique", "implementation", "layout", "calibration")


def circuit_fingerprint(circuit: Any) -> str:
    """Return a SHA-256 of the circuit's instructions (names, qubits, parameters)."""
    text = json.dumps([(inst.operation.name, [circuit.find_bit(q).index for q in inst.qubits],
                        [str(p) for p in inst.operation.params]) for inst in circuit.data])
    return hashlib.sha256(f"{circuit.num_qubits}:{text}".encode()).hexdigest()


def calibration_key(snapshot: Any) -> str | None:
    """Return a calibration identity comparable across runtimes, or None when unknown."""
    if snapshot is None or snapshot.captured_at is None:
        return None
    scale = snapshot.metadata.get("error_scale")
    return f"{snapshot.backend_id}:{snapshot.captured_at.isoformat()}" + ("" if scale in (None, 1.0) else f":x{scale}")


def job_costs(job: Any) -> JSONObject:
    """Return measured costs of a finished job: shots, QPU tasks, classical time, quantum time.

    Only observed values are summed; ``complete`` lists the costs for
    which every applicable report was observed.
    """
    shots = qpu = 0
    quantum, cpu_wall, cpu_time = 0.0, 0.0, 0.0
    complete = {"shots": True, "quantum_time_s": True, "classical_cpu_time_s": True}
    for result in job.results.values():
        task = job.tasks[result.task_id]
        if task.task_type.resource == "qpu":
            qpu += 1
            if result.usage.shots.status == "observed":
                shots += result.usage.shots.value
            else:
                complete["shots"] = False
            if result.usage.quantum_time_s.status == "observed":
                quantum += result.usage.quantum_time_s.value
            else:
                complete["quantum_time_s"] = False
        else:
            if result.timing.execution_time_s.value is not None:
                cpu_wall += result.timing.execution_time_s.value
            if result.usage.cpu_time_s.status == "observed":
                cpu_time += result.usage.cpu_time_s.value
            else:
                complete["classical_cpu_time_s"] = False
    handler_wall = sum(r.timing.execution_time_s.value or 0.0 for r in job.continuation_runs.values())
    return {"executed_shots": shots, "qpu_tasks": qpu, "quantum_time_s": quantum,
            "classical_task_wall_s": cpu_wall, "classical_cpu_time_s": cpu_time, "handler_wall_s": handler_wall,
            "complete": complete}


@dataclass
class ConfigurationModel:
    """Measured configurations of one technique on one basis."""

    basis: JSONObject
    rows: list[JSONObject]
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    metadata: JSONObject = field(default_factory=dict)

    def to_json(self) -> JSONObject:
        return {"basis": self.basis, "rows": self.rows, "created_at": self.created_at, "metadata": self.metadata}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "ConfigurationModel":
        return cls(dict(data["basis"]), list(data["rows"]), data.get("created_at", ""), dict(data.get("metadata", {})))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ConfigurationModel":
        return cls.from_json(json.loads(Path(path).read_text()))


def build_configuration_model(basis: JSONObject, runs: Sequence[tuple[JSONObject, Any]]) -> ConfigurationModel:
    """Tabulate ``(options, finished job)`` runs into a model, grouping repetitions by options.

    A run's quality is its fidelity assessment score; runs without an
    assessed candidate are counted as failed repetitions, not as zeros.
    """
    groups: dict[str, list[tuple[JSONObject, Any]]] = {}
    for options, job in runs:
        groups.setdefault(json.dumps(options, sort_keys=True), []).append((options, job))
    rows = []
    for _key, members in groups.items():
        scores = [job.outcome.fidelity_assessment["score"] for _, job in members
                  if job.outcome is not None and job.outcome.fidelity_assessment is not None]
        costs = [job_costs(job) for _, job in members]
        rows.append({"options": members[0][0], "repetitions": len(members), "assessed": len(scores),
                     "score_mean": mean(scores) if scores else None,
                     "score_std": stdev(scores) if len(scores) > 1 else None, "scores": scores,
                     "executed_shots_mean": mean(c["executed_shots"] for c in costs),
                     "qpu_tasks_mean": mean(c["qpu_tasks"] for c in costs),
                     "classical_task_wall_s_mean": mean(c["classical_task_wall_s"] for c in costs),
                     "job_ids": [job.job_id for _, job in members]})
    return ConfigurationModel(dict(basis), rows)


def select_configuration(model: ConfigurationModel, basis: Mapping[str, Any], *, tolerance: float = 0.01,
                         cost_key: str = "executed_shots_mean") -> tuple[JSONObject, JSONObject]:
    """Return the selected options and a decision record, or raise ValueError.

    The model's basis must match ``basis`` on every field the model
    records. Eligible rows have a mean score within ``tolerance`` of the
    best mean; the cheapest by ``cost_key`` wins (ties by QPU tasks).
    """
    mismatched = sorted(f for f in BASIS_FIELDS if f in model.basis and model.basis[f] != basis.get(f))
    if mismatched:
        raise ValueError(f"configuration model basis does not match this job: {', '.join(mismatched)}")
    scored = [row for row in model.rows if row["score_mean"] is not None]
    if not scored:
        raise ValueError("configuration model has no assessed configurations")
    best = max(row["score_mean"] for row in scored)
    eligible = [row for row in scored if row["score_mean"] >= best - tolerance]
    chosen = min(eligible, key=lambda row: (row[cost_key], row["qpu_tasks_mean"]))
    return dict(chosen["options"]), {"selected": chosen["options"], "best_score_mean": best, "tolerance": tolerance,
                                     "cost_key": cost_key, "eligible": [row["options"] for row in eligible],
                                     "basis": model.basis}
