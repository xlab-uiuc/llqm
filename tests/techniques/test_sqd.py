"""SQD: energies equal direct diagonalization of the sampled subspace."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, SparsePauliOp

from llqm.core import Hints, JobStatus
from llqm.frontends.qiskit import QiskitFrontend
from llqm.master import LLQMMaster
from llqm.techniques.sqd import solve_sampled_subspace

H = SparsePauliOp(["ZZI", "IZZ", "XII", "IXI", "IIX", "ZII"], [1.0, 0.7, -0.5, -0.4, -0.3, 0.2])


def reference(counts, hamiltonian):
    matrix = Operator(hamiltonian).data
    # Count keys are big-endian bitstrings: index = int(key, 2).
    states = sorted(int(key, 2) for key in counts)
    return np.linalg.eigvalsh(matrix[np.ix_(states, states)])


@pytest.mark.parametrize("counts", [
    {"000": 10, "011": 5, "101": 3, "110": 2, "111": 1},
    {"010": 7},                       # One bitstring: dense fallback.
    {"000": 4, "111": 4},             # Two bitstrings: still too small for eigsh.
])
def test_energies_match_direct_diagonalization(counts):
    solution = solve_sampled_subspace(counts, H, num_eigenvalues=1, return_eigenvectors=True)["solution"]
    expected = reference(counts, H)
    assert solution["energy"] == pytest.approx(expected[0], abs=1e-9)
    assert solution["subspace_dimension"] == len(counts) and solution["num_samples"] == sum(counts.values())
    assert solution["solver"] == ("sparse_eigsh" if len(counts) > 2 else "dense_eigh")
    assert len(solution["eigenvectors"]["real"]) == len(counts)


def test_sqd_pipeline_and_failure_paths():
    qc = QuantumCircuit(3)
    qc.h([0, 1, 2])
    qc.cx(0, 1)
    app = QiskitFrontend().convert(qc, observables=[H], hints=Hints(techniques=("sqd",), backends=("aer",)))
    with LLQMMaster() as master:
        job = master.run(app, technique_options={"shots": 2000, "seed": 4}, timeout=120)
        assert job.status is JobStatus.COMPLETED, job.outcome.reason
        final = job.artifacts[job.outcome.candidate_artifact_id]
        counts = next(a for a in job.artifacts.values() if a.kind == "counts").data
        assert final.kind == "sqd_energies"
        assert final.data["energy"] == pytest.approx(reference(counts, H)[0], abs=1e-9)
        assert {t.stage for t in job.tasks.values()} == {"layout_selection", "placement_selection", "qem_selection",
                                                         "sqd_prepare", "sqd_sample", "sqd_solve"}
        two = QiskitFrontend().convert(qc, observables=[H, H], hints=Hints(techniques=("sqd",), backends=("aer",)))
        assert "exactly one observable" in master.run(two, timeout=60).outcome.reason
