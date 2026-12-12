"""Execution on IBM Quantum hardware through Qiskit Runtime primitives.

Each QPU task is one Runtime job in job mode. Three interfaces are offered:

- ``qiskit.sampler``: one measured circuit, counts per register (the Aer
  adapter's output contract);
- ``qiskit.estimator``: one circuit with its observables and provider
  options (for provider-managed TREX, ZNE, and PEC); the output
  ``estimate`` holds the provider's values, standard errors, and metadata;
- ``qiskit.noise_learner``: one circuit whose layers the provider's noise
  learner characterizes; the output ``layer_errors`` holds its results.

Evidence follows the provider's reports and is never invented:

- shots: observed for the sampler from the returned bit arrays; for the
  estimator and noise learner the provider adds work it does not count, so
  consumed shots are unavailable and its reported base shots stay in
  metadata;
- quantum time: the settled ``usage.quantum_seconds`` from job metrics is
  observed; while the ledger is pending, ``bss.seconds`` is recorded as an
  estimate; otherwise it is unavailable;
- waits: provider timestamps give the backend queue wait (created to
  running) and execution time (running to finished);
- calibration: ``calibration_snapshot`` records the backend's current
  properties, keyed by their ``last_update_date``. The execution snapshot
  comes from a properties history query at the job's start time; when that
  query fails it is unknown, never the current calibration.

Credentials are passed once to ``from_service_options`` and not stored.
Primitive classes can be injected, which is how the adapter is tested with
recorded responses and without credentials.
"""

from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import UTC, datetime
from threading import Lock
from time import monotonic, sleep
from typing import Any

from llqm.backends.adapter import ExecutionCancelled, ExecutionReport, PooledAdapter
from llqm.backends.base import QISKIT_SAMPLER, BackendCapability, BackendDescription
from llqm.backends.ibm.aer import DeviceCalibration  # target may be None for history-only evidence
from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.types import ResourceType
from llqm.common.validation import validate_nonempty_string
from llqm.core.artifact import Artifact, CalibrationSnapshot
from llqm.core.result import ResourceUsage
from llqm.core.task import Task, TaskType

__all__ = ["IBMAdapter", "QISKIT_ESTIMATOR", "NOISE_LEARNER", "PROVIDER_RESILIENCE", "NOISE_LEARNER_CAPABILITY"]

QISKIT_ESTIMATOR = TaskType(resource=ResourceType.QPU, interface="qiskit.estimator")
NOISE_LEARNER = TaskType(resource=ResourceType.QPU, interface="qiskit.noise_learner")
PROVIDER_RESILIENCE = "provider.resilience"
NOISE_LEARNER_CAPABILITY = "noise_learner"
_FORBIDDEN_OPTIONS = frozenset({"default_shots", "default_precision", "shots"})


def _parse_time(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    text = str(value).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _accepts_refresh(backend: Any) -> bool:
    """Return whether ``backend.properties`` takes ``refresh`` (Runtime backends do)."""
    import inspect

    try:
        return "refresh" in inspect.signature(backend.properties).parameters
    except (TypeError, ValueError):
        return False


def _default_primitives() -> dict[str, Callable[..., Any]]:
    from qiskit_ibm_runtime import EstimatorV2, NoiseLearner, SamplerV2

    return {"sampler": SamplerV2, "estimator": EstimatorV2, "noise_learner": NoiseLearner}


class IBMAdapter(PooledAdapter):
    """Submit QPU tasks as Qiskit Runtime jobs on one IBM backend.

    ``backend`` is a Runtime backend (or an object with the same
    ``name``, ``num_qubits``, ``target``, and ``properties``). ``primitives``
    maps ``sampler``, ``estimator``, and ``noise_learner`` to classes taking
    ``mode=backend`` and ``options``. ``usage_timeout_s`` bounds how long a
    finished job's usage ledger is polled.
    """

    def __init__(self, *, backend_id: str, backend: Any, max_concurrency: int = 4,
                 primitives: Mapping[str, Callable[..., Any]] | None = None, usage_poll_s: float = 5.0,
                 usage_timeout_s: float = 120.0, fetch_execution_properties: bool = True,
                 properties_ttl_s: float = 60.0, clock: Callable[[], float] = monotonic,
                 sleeper: Callable[[float], None] = sleep) -> None:
        """Create an adapter bound to ``backend``.

        ``properties_ttl_s`` bounds how long the current calibration is
        reused before the backend's properties are fetched again, since the
        Drift Gate asks before every QPU dispatch.
        """
        validate_nonempty_string(backend_id, "backend_id")
        super().__init__(max_concurrency=max_concurrency, thread_name_prefix=f"llqm-{backend_id}")
        self._backend = backend
        self._primitives = dict(primitives or _default_primitives())
        self._usage_poll, self._usage_timeout = usage_poll_s, usage_timeout_s
        self._fetch_execution_properties = fetch_execution_properties
        self._clock, self._sleep = clock, sleeper
        self._lock = Lock()
        self._jobs: dict[str, Any] = {}
        self._cancelled: set[str] = set()
        self._snapshots: dict[str, CalibrationSnapshot] = {}
        self._ttl = properties_ttl_s
        self._current: tuple[float, CalibrationSnapshot | None] | None = None
        self._description = BackendDescription(
            backend_id=backend_id, provider="ibm-quantum", task_types=(QISKIT_SAMPLER, QISKIT_ESTIMATOR, NOISE_LEARNER),
            num_qubits=backend.num_qubits,
            capabilities=(BackendCapability.REPORTS_QUANTUM_TIME, BackendCapability.CALIBRATED,
                          PROVIDER_RESILIENCE, NOISE_LEARNER_CAPABILITY),
            metadata={"backend_name": backend.name, "max_concurrency": max_concurrency, "mode": "job"})

    @classmethod
    def from_service_options(cls, *, backend_id: str, token: str, backend_name: str, channel: str | None = None,
                             instance: str | None = None, use_fractional_gates: bool = False,
                             **options: Any) -> "IBMAdapter":
        """Connect to Qiskit Runtime with ``token`` (not stored) and bind ``backend_name``."""
        from qiskit_ibm_runtime import QiskitRuntimeService

        kwargs = {key: value for key, value in (("channel", channel), ("instance", instance)) if value}
        service = QiskitRuntimeService(token=token, **kwargs)
        backend = service.backend(backend_name, use_fractional_gates=use_fractional_gates)
        return cls(backend_id=backend_id, backend=backend, **options)

    @property
    def description(self) -> BackendDescription:
        """Return the hardware backend's description."""
        return self._description

    def compilation_target(self) -> Any:
        """Return the target of the current calibration snapshot (so plans match their evidence)."""
        snapshot = self.calibration_snapshot()
        if snapshot is not None and snapshot.data.target is not None:
            return snapshot.data.target
        return self._backend.target

    def _snapshot_for(self, properties: Any, target: Any) -> CalibrationSnapshot | None:
        """Return the snapshot for a properties record, reusing it while its update date is unchanged.

        ``target`` is the calibration's target, or None when only the
        properties of that time are known (a history query without a target
        history).
        """
        if properties is None:
            return None
        updated = getattr(properties, "last_update_date", None)
        key = None if updated is None else _parse_time(updated).isoformat()
        with self._lock:
            if key is not None and key in self._snapshots:
                return self._snapshots[key]
            snapshot = CalibrationSnapshot(
                backend_id=self.backend_id, captured_at=None if key is None else _parse_time(updated),
                data=DeviceCalibration(self._backend.name, None if target is None else deepcopy(target)),
                metadata={"source": "ibm_properties", "backend_name": self._backend.name, "last_update_date": key,
                          "has_target": target is not None})
            if key is not None:
                self._snapshots[key] = snapshot
            return snapshot

    def calibration_snapshot(self) -> CalibrationSnapshot | None:
        """Return the snapshot of the backend's current calibration (cached for the TTL).

        The backend is refreshed first, so its target and properties
        describe the same calibration.
        """
        now = self._clock()
        with self._lock:
            cached = self._current
        if cached is not None and now - cached[0] < self._ttl:
            return cached[1]
        if callable(getattr(self._backend, "refresh", None)):
            self._backend.refresh()
        snapshot = self._snapshot_for(self._backend.properties(), self._backend.target)
        with self._lock:
            self._current = (now, snapshot)
        return snapshot

    def cancel(self, task_id: str) -> bool:
        """Cancel the Runtime job of a running task."""
        with self._lock:
            self._cancelled.add(task_id)
            job = self._jobs.get(task_id)
        # A task still being submitted is cancelled as soon as its Runtime job exists.
        if job is not None:
            job.cancel()
        return True

    def _validate(self, task: Task, inputs: Mapping[str, Artifact]) -> None:
        """Reject shot settings in provider options; QPUOperation.shots is authoritative."""
        conflicting = _FORBIDDEN_OPTIONS & set(task.operation.options)
        if conflicting:
            raise ValueError(f"shots come from QPUOperation.shots; remove {sorted(conflicting)} from options")
        if task.task_type == QISKIT_ESTIMATOR and not task.operation.observables:
            raise ValueError("qiskit.estimator tasks need observables")

    def _usage(self, job: Any) -> tuple[Measurement, dict[str, Any]]:
        """Poll the job's usage ledger; return quantum time evidence and the metrics."""
        deadline = self._clock() + self._usage_timeout
        metrics = job.metrics() or {}
        while (metrics.get("usage") or {}).get("status") == "pending" and self._clock() < deadline:
            self._sleep(self._usage_poll)
            metrics = job.metrics() or {}
        usage = metrics.get("usage") or {}
        if usage.get("status") != "pending" and usage.get("quantum_seconds") is not None:
            return Measurement(value=float(usage["quantum_seconds"]), status=MeasurementStatus.OBSERVED), metrics
        bss = (metrics.get("bss") or {}).get("seconds")
        if bss is not None:
            return Measurement(value=float(bss), status=MeasurementStatus.ESTIMATED), metrics
        return Measurement(), metrics

    def _execute(self, task: Task, inputs: Mapping[str, Artifact]) -> ExecutionReport:
        """Submit one Runtime job, wait for it, and convert its result and evidence."""
        with self._lock:
            if task.task_id in self._cancelled:
                raise ExecutionCancelled("cancelled before submission")
        operation = task.operation
        if task.task_type == QISKIT_SAMPLER:
            primitive = self._primitives["sampler"](mode=self._backend, options=dict(operation.options))
            job = primitive.run([(operation.circuit,)], shots=operation.shots)
        elif task.task_type == QISKIT_ESTIMATOR:
            options = {**deepcopy(operation.options), "default_shots": operation.shots}
            primitive = self._primitives["estimator"](mode=self._backend, options=options)
            job = primitive.run([(operation.circuit, list(operation.observables))])
        else:
            options = {**deepcopy(operation.options), "shots_per_randomization": operation.shots}
            primitive = self._primitives["noise_learner"](mode=self._backend, options=options)
            job = primitive.run([operation.circuit])
        with self._lock:
            self._jobs[task.task_id] = job
            cancelled = task.task_id in self._cancelled
        if cancelled:
            job.cancel()
        try:
            try:
                result = job.result()
            except Exception as exc:
                with self._lock:
                    cancelled = task.task_id in self._cancelled
                if cancelled or "CANCEL" in str(getattr(job, "status", lambda: "")()).upper():
                    raise ExecutionCancelled(str(exc) or "cancelled") from exc
                raise
        finally:
            with self._lock:
                self._jobs.pop(task.task_id, None)
        quantum, metrics = self._usage(job)
        stamps = metrics.get("timestamps") or {}
        created, running, finished = (_parse_time(stamps.get(k)) for k in ("created", "running", "finished"))
        wait = (Measurement(value=(running - created).total_seconds(), status=MeasurementStatus.OBSERVED)
                if created and running else Measurement())
        duration = (Measurement(value=(finished - running).total_seconds(), status=MeasurementStatus.OBSERVED)
                    if running and finished else Measurement())
        snapshot = None
        if self._fetch_execution_properties and running is not None:
            try:
                history = getattr(self._backend, "target_history", None)
                snapshot = self._snapshot_for(self._backend.properties(datetime=running),
                                              history(datetime=running) if callable(history) else None)
            except Exception:
                snapshot = None
        outputs, shots, extra = self._outputs(task, result)
        return ExecutionReport(
            outputs=outputs, usage=ResourceUsage(quantum_time_s=quantum, shots=shots),
            backend_queue_wait_s=wait, execution_time_s=duration, started_at=running, finished_at=finished,
            execution_calibration_snapshot_id=None if snapshot is None else snapshot.snapshot_id,
            execution_calibration_snapshot=snapshot,
            metadata={"provider_job_id": job.job_id(), "backend_name": self._backend.name,
                      "usage": {k: v for k, v in (metrics.get("usage") or {}).items()
                                if isinstance(v, (str, int, float, bool)) or v is None},
                      "quantum_time_status": str(quantum.status), **extra})

    @staticmethod
    def _outputs(task: Task, result: Any) -> tuple[dict[str, Any], Measurement, dict[str, Any]]:
        """Convert a primitive result into outputs, consumed-shot evidence, and JSON metadata."""
        if task.task_type == QISKIT_SAMPLER:
            pub = result[0]
            outputs, consumed = {}, set()
            for name in pub.data.keys():  # noqa: SIM118  (DataBin is not typed as iterable)
                bits = pub.data[name]
                outputs[name] = {key: int(value) for key, value in bits.get_counts().items()}
                consumed.add(int(bits.num_shots))
            if len(consumed) != 1:
                raise RuntimeError(f"registers report different shot counts: {sorted(consumed)}")
            return outputs, Measurement(value=consumed.pop(), status=MeasurementStatus.OBSERVED), {}
        if task.task_type == QISKIT_ESTIMATOR:
            import numpy as np

            pub = result[0]
            data = pub.data
            estimate = {"values": [float(v) for v in np.atleast_1d(data.evs)],
                        "std_errors": [float(v) for v in np.atleast_1d(data.stds)]}
            if hasattr(data, "evs_noise_factors"):
                estimate["evs_noise_factors"] = np.asarray(data.evs_noise_factors).tolist()
            reported = {k: v for k, v in dict(getattr(pub, "metadata", {}) or {}).items()
                        if isinstance(v, (str, int, float, bool)) or v is None}
            estimate["provider_metadata"] = reported
            return {"estimate": estimate}, Measurement(), {"provider_reported": reported,
                                                           "shots_note": "provider-added shots are not reported"}
        return {"layer_errors": list(result)}, Measurement(), {"shots_note": "noise learner shots are provider internal"}
