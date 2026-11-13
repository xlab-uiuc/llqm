"""Execution of sampling tasks on a local, noiseless Qiskit Aer simulator.

Output contract for the QPU/``qiskit.sampler`` interface: the operation's
circuit is a measured, backend-compatible QuantumCircuit, and the result
reports one output per classical register, named after the register, whose
payload maps bitstrings to counts. Bitstrings follow Qiskit's order: the
rightmost character is the register's bit 0.

Aer runs on classical hardware, so no physical QPU time is consumed or
reported: ``quantum_time_s`` stays unavailable and the backend does not
advertise ``usage.quantum_time``. Simulator wall time is execution time
only. There is no device calibration, so no calibration snapshot is
recorded.
"""

from collections.abc import Mapping
from datetime import UTC, datetime
from time import perf_counter

from llqm.backends.adapter import ExecutionReport, PooledAdapter
from llqm.backends.base import QISKIT_SAMPLER, BackendCapability, BackendDescription
from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.common.validation import validate_nonempty_string, validate_nonnegative_integer
from llqm.core.artifact import Artifact
from llqm.core.result import ResourceUsage
from llqm.core.task import Task

__all__ = ["AerAdapter"]

# Provider options a task may set; the shot count comes only from QPUOperation.shots.
_SUPPORTED_OPTIONS = frozenset({"seed_simulator"})


class AerAdapter(PooledAdapter):
    """Run each QPU task as one Aer SamplerV2 job with a single PUB.

    ``method`` selects the Aer simulation method. Tasks may set
    ``seed_simulator`` in their operation options for reproducible sampling;
    other options, including any shot setting, are rejected.
    """

    def __init__(self, *, backend_id: str = "aer", method: str = "automatic",
                 max_concurrency: int = 1) -> None:
        """Create a noiseless simulator backend bound to ``backend_id``."""
        from qiskit_aer import AerSimulator

        validate_nonempty_string(backend_id, "backend_id")
        validate_nonempty_string(method, "method")
        super().__init__(max_concurrency=max_concurrency, thread_name_prefix=f"llqm-{backend_id}")
        self._method = method
        self._simulator = AerSimulator(method=method)
        self._description = BackendDescription(
            backend_id=backend_id, provider="qiskit-aer", task_types=(QISKIT_SAMPLER,),
            num_qubits=self._simulator.num_qubits,
            capabilities=(BackendCapability.SIMULATOR, BackendCapability.NOISELESS,
                          BackendCapability.SEEDED),
            metadata={"method": method, "noise_model": None, "max_concurrency": max_concurrency},
        )

    @property
    def description(self) -> BackendDescription:
        """Return the simulator's description."""
        return self._description

    def compilation_target(self):
        """Return the simulator's transpilation target."""
        return self._simulator.target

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
        """Sample the circuit once with the requested shots."""
        from qiskit_aer.primitives import SamplerV2

        operation = task.operation
        seed = operation.options.get("seed_simulator")
        sampler = SamplerV2(seed=seed, options={"backend_options": {"method": self._method}})
        started_at = datetime.now(UTC)
        wall = perf_counter()
        pub_result = sampler.run([(operation.circuit,)], shots=operation.shots).result()[0]
        wall = perf_counter() - wall
        finished_at = datetime.now(UTC)

        outputs, consumed = {}, set()
        for name in pub_result.data.keys():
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
            metadata={
                "simulator": "qiskit-aer",
                "method": self._method,
                "seed_simulator": seed,
                "simulator_time_taken_execute_s": None if execute_s is None else float(execute_s),
                "quantum_time_note": "classical simulation; no physical QPU time consumed or reported",
            },
        )
