"""
SQD problem generator.

Sample-based Quantum Diagonalization does not measure a fixed observable on a
prepared state; it samples computational-basis configurations and diagonalizes
a Hamiltonian inside the subspace those samples span. That makes an SQD
problem a *pair* — a state-preparation circuit and the Hamiltonian it belongs
to — which a bare QASM file cannot express. This generator therefore loads a
``.qasm`` circuit together with a ``.ham.json`` sidecar carrying the qubit
Hamiltonian and the classical reference energies.

Two things it deliberately does *not* do, both of which differ from
:class:`~qem_profiler.workloads.benchmarks.qasm_bench.QASMBenchmark`:

  * It does not mirror the circuit. A mirrored circuit prepares |0…0⟩, whose
    sampled subspace is one-dimensional and carries no chemistry.
  * It does not synthesize an averaged-Z observable. The observable *is* the
    Hamiltonian being diagonalized.

Accuracy is measured against ``ideal_measurement_value``, the exact
ground-state energy within the correct electron-number sector (CASCI/FCI).
Instances are produced by ``scripts/gen_sqd_problems.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import qiskit
from qiskit.quantum_info import SparsePauliOp

from qem_profiler.utils.config import ProblemConfig, WorkloadType
from qem_profiler.workloads.base import (
    GeneratedProblem,
    ProblemGenerator,
)


class SQDGenerator(ProblemGenerator):
    """Load an SQD problem (circuit + paired Hamiltonian) from disk.

    Parameters
    ----------
    config : ProblemConfig
        Must have ``problem_type == WorkloadType.Application.SQD``.
    problem_file : str
        Path to either the ``.ham.json`` sidecar or its ``.qasm`` circuit;
        the counterpart is located alongside it.
    """

    def __init__(self, config: ProblemConfig, problem_file: str) -> None:
        super().__init__(config)
        assert problem_file is not None, "SQD problem file must be specified."
        assert self.config.problem_type == WorkloadType.Application.SQD, \
            "Config must be for the SQD workload."

        path = Path(problem_file)
        if path.suffix == ".qasm":
            path = path.parent / f"{path.stem}.ham.json"
        self.sidecar_path = path
        self.config.qasm_file = problem_file

    def generate(self) -> GeneratedProblem:
        if not self.sidecar_path.exists():
            raise FileNotFoundError(
                f"SQD Hamiltonian sidecar not found: {self.sidecar_path}. "
                "Generate instances with scripts/gen_sqd_problems.py."
            )

        spec = json.loads(self.sidecar_path.read_text())

        qasm_path = self.sidecar_path.parent / spec["qasm_file"]
        if not qasm_path.exists():
            raise FileNotFoundError(f"QASM circuit not found: {qasm_path}")

        circuit = qiskit.QuantumCircuit.from_qasm_file(qasm_path)
        circuit.name = spec["name"]

        n = spec["num_qubits"]
        if circuit.num_qubits != n:
            raise ValueError(
                f"{spec['name']}: sidecar declares {n} qubits but the circuit "
                f"has {circuit.num_qubits}."
            )
        # num_qubits is fixed by the instance on disk, not by the caller.
        self.config.num_qubits = n

        ham = spec["hamiltonian"]
        coeffs = np.array(ham["coeffs_real"], dtype=complex)
        coeffs += 1j * np.array(ham["coeffs_imag"], dtype=complex)
        observable = SparsePauliOp(ham["paulis"], coeffs)

        reference = spec["reference"]

        return GeneratedProblem(
            config=self.config,
            circuit=circuit,
            observable=observable,
            ideal_bitstring=None,
            # The exact ground-state energy in the correct electron sector.
            ideal_measurement_value=reference["fci_energy"],
            extra_params={
                "problem_type": self.config.problem_type,
                "qasm_file": str(qasm_path),
                "sidecar_file": str(self.sidecar_path),
                "num_qubits": n,
                "name": spec["name"],
                # Carried through for the technique's symmetry postselection:
                # without it a subspace solve can return an eigenvalue from a
                # different electron-number sector, which lies *below*
                # fci_energy and makes fidelity meaningless.
                "num_electrons": spec["num_electrons"],
                "occupied_qubits": spec["occupied_qubits"],
                "reference": reference,
                # How spread the prepared state is (support, max_amplitude).
                # max_amplitude near 1 means SQD keeps re-sampling the same
                # configuration and the subspace barely grows with shots.
                "state": spec.get("state", {}),
                "ansatz": spec["ansatz"],
                "chemistry": spec["metadata"],
            },
        )


def discover(directory: str | Path) -> list[Path]:
    """Return every SQD instance sidecar in ``directory``, sorted by name."""
    return sorted(Path(directory).glob("*.ham.json"))
