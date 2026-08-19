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
Instances are produced by ``scripts/gen_sqd_programs.py``.

The Hamiltonian is loaded from the ``.integrals.npz`` companion as
``(hcore, eri, constant)`` rather than from the sidecar's Pauli list. That is
what ``qiskit_addon_sqd.fermion`` consumes, and it is the only form that allows
postselecting on ``(n_alpha, n_beta)`` -- the qubit path applies no symmetry
projection at all, so noisy samples from other electron-number sectors enter
the subspace and the solve can return an eigenvalue *below* the reference. The
Pauli list is still read when present, but only as a legacy observable for
tools that expect one; it is not what the SQD technique diagonalizes.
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
                "Generate instances with scripts/gen_sqd_programs.py."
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

        # The integrals are the Hamiltonian the technique actually
        # diagonalizes. Missing means the instance predates the fermionic path.
        if "integrals_file" not in spec:
            raise ValueError(
                f"{spec['name']}: sidecar has no 'integrals_file'. It was "
                "written by the old Pauli-only generator, which cannot drive "
                "solve_fermion or postselect on (n_alpha, n_beta). Regenerate "
                "with scripts/gen_sqd_programs.py."
            )
        integrals_path = self.sidecar_path.parent / spec["integrals_file"]
        if not integrals_path.exists():
            raise FileNotFoundError(f"Integrals not found: {integrals_path}")
        with np.load(integrals_path) as data:
            hcore = data["one_body_tensor"]
            eri = data["two_body_tensor"]
            # The core energy is *not* included in what solve_fermion returns,
            # so it has to be added back to get a total energy comparable to
            # the FCI reference.
            core_energy = float(data["constant"])

        # The exact ground state of the sector, when the instance ships one.
        # Its consumer is `captured_weight`: the share of the true ground state
        # a run's sampled subspace spans. That is the measure that predicts
        # energy error, where the dimensional `subspace_coverage` does not -
        # the ground state is concentrated, so a subspace can hold 90% of the
        # determinants and 8% of the wavefunction.
        #
        # Absent on instances generated before v3, and null on ones whose
        # sector is too large to ship a vector for. Both are ordinary: the run
        # proceeds and only weight-based scoring is unavailable.
        reference_ci = None
        ci_file = spec.get("reference_ci_file")
        if ci_file:
            ci_path = self.sidecar_path.parent / ci_file
            if ci_path.exists():
                with np.load(ci_path) as data:
                    reference_ci = {
                        "ci_vector": data["ci_vector"],
                        # Occupation bitmasks, so a run's sampled determinants
                        # are matched to the reference by value rather than by
                        # trusting two libraries to order determinants alike.
                        "ci_strs_a": data["ci_strs_a"],
                        "ci_strs_b": data["ci_strs_b"],
                    }
            else:
                raise FileNotFoundError(
                    f"{spec['name']}: sidecar names reference_ci_file "
                    f"{ci_file!r} but {ci_path} is missing. Regenerate the "
                    "instance with scripts/gen_sqd_programs.py, or clear the "
                    "field to run without captured-weight scoring."
                )

        # Legacy Pauli list, kept only so tools expecting an observable still
        # work. Absent when the instance was generated with --no-paulis.
        observable = None
        if "hamiltonian" in spec:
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
                # The Hamiltonian solve_fermion diagonalizes.
                "hcore": hcore,
                "eri": eri,
                "core_energy": core_energy,
                # Carried through for the technique's symmetry postselection.
                # Both spin counts, not just the total: recovering the right
                # answer needs the (alpha, beta) pair, and the total alone
                # cannot distinguish a correctly prepared state from one that
                # drifted into a different Sz sector.
                "num_electrons": spec["num_electrons"],
                "num_alpha": spec["num_alpha"],
                "num_beta": spec["num_beta"],
                "num_spatial_orbitals": spec["num_spatial_orbitals"],
                # Target <S^2> = S(S+1), from PySCF's 2S convention. Occupation
                # postselection pins Sz but not S, and the Sz sector holds every
                # multiplicity with that Sz -- so on a system with near-degenerate
                # frontier orbitals the subspace solve can converge to a triplet
                # root sitting above the singlet ground state. h4_square does
                # exactly this, returning +14.33 mHa with <S^2> = 2 until the
                # solver is told which multiplicity to look for.
                "spin_squared_target": (spec["metadata"]["spin"] / 2)
                                       * (spec["metadata"]["spin"] / 2 + 1),
                "occupied_qubits": spec["occupied_qubits"],
                "reference": reference,
                # The exact ground-state amplitudes, for captured-weight
                # scoring. None when the instance ships no vector.
                "reference_ci": reference_ci,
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
