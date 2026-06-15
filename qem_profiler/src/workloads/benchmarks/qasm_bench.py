from __future__ import annotations

from qiskit.quantum_info import Pauli, SparsePauliOp
import qiskit

from pathlib import Path

from qem_profiler.src.utils.config import ProblemConfig, WorkloadType
from qem_profiler.src.workloads.applications.helpers import make_mirror_circuit
from qem_profiler.src.workloads.base import (
    GeneratedProblem,
    ProblemGenerator,
)

class QASMBenchmark(ProblemGenerator):

    def __init__(
        self,
        config: ProblemConfig,
        qasm_file: str
    ) -> None:
        self.config = config
        self.config.qasm_file = qasm_file
        assert qasm_file is not None, "QASM file must be specified."
        assert self.config.problem_type == WorkloadType.Benchmark.QASMBench, "Config must be for QASMBench."

    def generate(self) -> GeneratedProblem:
        if not self.config.qasm_file:
            raise ValueError("QASM file not specified in the configuration.")

        qasm_path = Path(self.config.qasm_file)
        if not qasm_path.exists():
            raise FileNotFoundError(f"QASM file not found: {qasm_path}")

        # Create a quantum circuit from the QASM code
        circuit = qiskit.QuantumCircuit.from_qasm_file(qasm_path)
        circuit.name = qasm_path.name
        assert self.config.num_qubits == circuit.num_qubits
        n = self.config.num_qubits

        #TODO Currently, its only mirror circuit support, can change in future.
        id_pauli = Pauli("I" * n)
        observable = SparsePauliOp([id_pauli.dot(Pauli("Z"), [i]) for i in range(n)]) / n

        problem = GeneratedProblem(
            config=self.config,
            circuit=circuit,
            observable=observable,
            ideal_bitstring=None,
            ideal_measurement_value=None,
            extra_params={
                "problem_type": self.config.problem_type,
                "qasm_file": self.config.qasm_file,
                "num_qubits": n,
                "name": circuit.name
            }
        )

        # TODO make mirror circuit optional in future
        # Apply any necessary transformations or optimizations
        # For example, you might want to add a mirror circuit for testing purposes
        #if self.config.generate_mirror:
        #    circuit = make_mirror_circuit(circuit)

        return make_mirror_circuit(problem)