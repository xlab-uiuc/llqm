"""Execution of sampling tasks on a local Qiskit Aer simulator.

Output contract for the QPU/``qiskit.sampler`` interface: the operation's
circuit is a measured, backend-compatible QuantumCircuit, and the result
reports one output per classical register, named after the register, whose
payload maps bitstrings to counts. Bitstrings follow Qiskit's order: the
rightmost character is the register's bit 0.

Three noise sources are supported, chosen explicitly when the adapter is
configured:

- none: a noiseless simulator (the default);
- ``device``: a fake IBM device from ``qiskit-ibm-runtime``, whose target
  (coupling map, basis, calibrated errors) is the compilation target and
  whose calibration defines the noise model;
- ``noise_model``: an explicit Aer ``NoiseModel`` (for example, one built
  from a Pauli-Lindblad model as a known ground truth).

A noisy simulator records its calibration as a ``CalibrationSnapshot``.
Because the simulator applies exactly that calibration, the snapshot in
effect when a task runs is known and reported as the execution snapshot.
``recalibrate`` replaces the calibration with a new snapshot, for drift
experiments. Aer runs on classical hardware, so no physical QPU time is
consumed or reported: ``quantum_time_s`` stays unavailable and the backend
does not advertise ``usage.quantum_time``.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import median
from threading import Lock
from time import perf_counter
from typing import Any

from llqm.backends.adapter import ExecutionReport, PooledAdapter
from llqm.backends.base import QISKIT_SAMPLER, BackendCapability, BackendDescription
from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.validation import validate_nonempty_string, validate_nonnegative_integer
from llqm.core.artifact import Artifact, CalibrationSnapshot
from llqm.core.result import ResourceUsage
from llqm.core.task import Task

__all__ = ["AerAdapter", "DeviceCalibration", "fake_device", "fake_device_names"]

# Provider options a task may set; the shot count comes only from QPUOperation.shots.
_SUPPORTED_OPTIONS = frozenset({"seed_simulator"})


def fake_device_names() -> list[str]:
    """Return the names of the installed fake IBM devices (for example ``fake_fez``), sorted."""
    from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

    return sorted(backend.name for backend in FakeProviderForBackendV2().backends() if backend.name)


def fake_device(name: str) -> Any:
    """Return the fake IBM device ``name`` (for example ``fake_fez``).

    Unknown names are rejected rather than replaced with another device.
    """
    from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

    names = fake_device_names()
    if name not in names:
        raise ValueError(f"unknown fake device {name!r}; available: {', '.join(names)}")
    return FakeProviderForBackendV2().backend(name)


@dataclass(frozen=True, slots=True, eq=False)
class DeviceCalibration:
    """Captured calibration of a (fake) device: its name and a copy of its target.

    The target holds the calibrated gate and readout errors and durations,
    or is None when only the device's reported properties are known;
    ``error_scale`` records any scaling applied by ``AerAdapter.recalibrate``.
    """

    device: str
    target: Any
    error_scale: float = 1.0


def _summary(target: Any) -> dict[str, Any]:
    """Return JSON medians of a target's two-qubit and readout errors."""
    two, readout = [], []
    for name in target.operation_names:
        for qargs, props in (target[name] or {}).items():
            if props is None or props.error is None or qargs is None:
                continue
            if name == "measure":
                readout.append(props.error)
            elif len(qargs) == 2:
                two.append(props.error)
    return {"num_qubits": target.num_qubits,
            "median_2q_error": median(two) if two else None,
            "median_readout_error": median(readout) if readout else None}


class AerAdapter(PooledAdapter):
    """Run each QPU task as one Aer SamplerV2 job with a single PUB.

    ``method`` selects the Aer simulation method. ``device`` names a fake
    IBM device and ``noise_model`` supplies an explicit Aer noise model; at
    most one may be given. Tasks may set ``seed_simulator`` in their
    operation options for reproducible sampling; other options, including
    any shot setting, are rejected.
    """

    def __init__(self, *, backend_id: str = "aer", method: str = "automatic", max_concurrency: int = 1,
                 device: str | None = None, noise_model: Any = None,
                 noise_label: str | None = None) -> None:
        """Create a simulator backend bound to ``backend_id``."""
        from qiskit_aer import AerSimulator

        validate_nonempty_string(backend_id, "backend_id")
        validate_nonempty_string(method, "method")
        if device is not None and noise_model is not None:
            raise ValueError("give either a device or an explicit noise model, not both")
        super().__init__(max_concurrency=max_concurrency, thread_name_prefix=f"llqm-{backend_id}")
        self._backend_id = backend_id
        self._method = method
        self._lock = Lock()
        self._device_name = device
        self._noise_model = None
        self._snapshot: CalibrationSnapshot | None = None
        if device is not None:
            source = fake_device(device)
            self._device = source
            properties = source.properties()
            captured = getattr(properties, "last_update_date", None)
            self._apply_device(deepcopy(source.target), 1.0,
                               None if captured is None else captured.astimezone(UTC))
            num_qubits, noise = source.num_qubits, {"source": "fake_device", "device": device}
        else:
            self._device = None
            self._target = AerSimulator(method=method, noise_model=noise_model).target
            if noise_model is not None:
                self._noise_model = noise_model
                self._snapshot = CalibrationSnapshot(
                    backend_id=backend_id, data=noise_model,
                    metadata={"source": "explicit_noise_model", "label": noise_label,
                              "basis_gates": list(noise_model.basis_gates)})
            num_qubits = AerSimulator(method=method).num_qubits
            noise = None if noise_model is None else {"source": "explicit_noise_model", "label": noise_label}
        capabilities = [BackendCapability.SIMULATOR, BackendCapability.SEEDED]
        capabilities.append(BackendCapability.NOISELESS if noise is None else BackendCapability.CALIBRATED)
        self._description = BackendDescription(
            backend_id=backend_id, provider="qiskit-aer", task_types=(QISKIT_SAMPLER,),
            num_qubits=num_qubits, capabilities=tuple(capabilities),
            metadata={"method": method, "noise_model": noise, "max_concurrency": max_concurrency},
        )

    def _apply_device(self, target: Any, scale: float, captured_at: datetime | None) -> None:
        """Install a device calibration: target, noise model, and a new snapshot."""
        from qiskit_aer.noise import NoiseModel

        device = deepcopy(self._device)
        device._target = target
        noise_model = NoiseModel.from_backend(device)
        snapshot = CalibrationSnapshot(
            backend_id=self._backend_id, data=DeviceCalibration(self._device_name, target, scale),
            captured_at=captured_at,
            metadata={"source": "fake_device", "device": self._device_name, "error_scale": scale,
                      **_summary(target)})
        with self._lock:
            self._target, self._noise_model, self._snapshot = target, noise_model, snapshot

    @property
    def description(self) -> BackendDescription:
        """Return the simulator's description."""
        return self._description

    def compilation_target(self):
        """Return the transpilation target: the device's, or the simulator's."""
        with self._lock:
            return self._target

    def calibration_snapshot(self) -> CalibrationSnapshot | None:
        """Return the calibration currently applied, or None when noiseless."""
        with self._lock:
            return self._snapshot

    def recalibrate(self, *, error_scale: float, captured_at: datetime | None = None) -> CalibrationSnapshot:
        """Scale the device's original gate and readout errors and apply them as a new calibration.

        This simulates a device recalibration for drift experiments: tasks
        that run afterwards execute under, and report, the new snapshot.
        Only a ``device`` backend can be recalibrated.
        """
        from qiskit.transpiler import InstructionProperties

        if self._device is None:
            raise ValueError("only a device-backed simulator can be recalibrated")
        if error_scale <= 0:
            raise ValueError("error_scale must be positive")
        target = deepcopy(self._device.target)
        for name in target.operation_names:
            for qargs, props in list((target[name] or {}).items()):
                if props is None or props.error is None or qargs is None:
                    continue
                target.update_instruction_properties(name, qargs, InstructionProperties(
                    duration=props.duration, error=min(props.error * error_scale, 0.75)))
        self._apply_device(target, error_scale, captured_at or datetime.now(UTC))
        return self.calibration_snapshot()

    def _validate(self, task: Task, inputs: Mapping[str, Artifact]) -> None:
        """Check the circuit and provider options before queueing."""
        from qiskit.circuit import QuantumCircuit

        operation = task.operation
        circuit = operation.circuit
        if not isinstance(circuit, QuantumCircuit):
            raise TypeError("qiskit.sampler tasks require a QuantumCircuit")
        if operation.observables:
            raise ValueError("qiskit.sampler tasks do not take observables")
        if circuit.parameters:
            raise ValueError("circuit has unbound parameters")
        if not circuit.cregs or "measure" not in circuit.count_ops():
            raise ValueError("sampling circuit has no measurements")
        if circuit.num_qubits > self._description.num_qubits:
            raise ValueError(f"circuit needs {circuit.num_qubits} qubits; backend has "
                             f"{self._description.num_qubits}")
        unknown = set(operation.options) - _SUPPORTED_OPTIONS
        if unknown:
            raise ValueError(f"unsupported Aer options: {sorted(unknown)}; shots come from "
                             "QPUOperation.shots")
        seed = operation.options.get("seed_simulator")
        if seed is not None:
            validate_nonnegative_integer(seed, "seed_simulator")

    def _execute(self, task: Task, inputs: Mapping[str, Artifact]) -> ExecutionReport:
        """Sample the circuit once with the requested shots under the current calibration."""
        from qiskit_aer.primitives import SamplerV2

        operation = task.operation
        seed = operation.options.get("seed_simulator")
        with self._lock:
            noise_model, snapshot = self._noise_model, self._snapshot
        backend_options = {"method": self._method}
        if noise_model is not None:
            backend_options["noise_model"] = noise_model
        sampler = SamplerV2(seed=seed, options={"backend_options": backend_options})
        started_at = datetime.now(UTC)
        wall = perf_counter()
        pub_result = sampler.run([(operation.circuit,)], shots=operation.shots).result()[0]
        wall = perf_counter() - wall
        finished_at = datetime.now(UTC)

        outputs, consumed = {}, set()
        for name in pub_result.data.keys():  # noqa: SIM118  (DataBin is not typed as iterable)
            bits = pub_result.data[name]
            outputs[name] = {key: int(value) for key, value in bits.get_counts().items()}
            consumed.add(int(bits.num_shots))
        if len(consumed) != 1:
            raise RuntimeError(f"registers report different shot counts: {sorted(consumed)}")
        execute_s = pub_result.metadata.get("simulator_metadata", {}).get("time_taken_execute")
        return ExecutionReport(
            outputs=outputs,
            usage=ResourceUsage(shots=Measurement(value=consumed.pop(), status=MeasurementStatus.OBSERVED)),
            execution_time_s=Measurement(value=wall, status=MeasurementStatus.OBSERVED),
            started_at=started_at,
            finished_at=finished_at,
            execution_calibration_snapshot_id=None if snapshot is None else snapshot.snapshot_id,
            execution_calibration_snapshot=snapshot,
            metadata={
                "simulator": "qiskit-aer",
                "method": self._method,
                "seed_simulator": seed,
                "noise": self._description.metadata["noise_model"],
                "simulator_time_taken_execute_s": None if execute_s is None else float(execute_s),
                "quantum_time_note": "classical simulation; no physical QPU time consumed or reported",
            },
        )
