"""
The classical null for SQD: a sampler that has no idea what it is doing.

This arm runs no circuit. It draws bitstrings from a distribution chosen to
carry *no* information about the Hamiltonian, postselects them on
``(n_alpha, n_beta)`` and diagonalizes what survives - through the identical
code path a hardware run takes. Whatever it returns is what SQD achieves from a
device that contributed nothing.

It exists because the null is otherwise something a reader has to reconstruct.
A sweep on ibm_fez returned 9.449% survival, exact FCI energies in 51 of 72
runs, and subspaces spanning the full 400-determinant sector - all of which
reads as a working method until it is put beside 400/4096 = 9.766%, the
fraction of *any* distribution that postselection keeps. Running the null as an
arm makes that comparison a row in the same table, on the same instance, at the
same budget, rather than an arithmetic argument in a footnote.

Two distributions, because they answer different questions:

``full``
    Uniform over all 2^n bitstrings, the default. This is the null for the
    *whole pipeline*: it reproduces the survival fraction as well as everything
    downstream of it, so an arm matching it has no signal at any stage.

``sector``
    Uniform over the sector only - every draw survives by construction. This
    isolates the subspace-growth question from the leakage one: it answers
    "given this many surviving samples, how much does the subspace and the
    energy depend on *which* samples they were?" Use it when comparing against
    a hardware arm at matched ``kept`` rather than matched ``shots``.

Neither is a strawman that can be beaten by accident. A device retaining any
coherence emits the Hartree-Fock determinant - 90.3% of the H6 ground state -
in most of its shots, which no uniform draw over 400 determinants will do.
"""

from __future__ import annotations

import logging
import time

from typing import Callable

import numpy as np

from qem_profiler.backends.base import ExecutionResult
from qem_profiler.techniques.base import QEMTechniqueBase, MitigatedResult
from qem_profiler.techniques.sqd.ibm import (
    _complex_array_to_dict,
    postselect_and_solve,
)
from qem_profiler.utils.config import ResultType
from qem_profiler.workloads.base import GeneratedProblem


logger = logging.getLogger(__name__)

SAMPLING_MODES = ("full", "sector")


def sample_uniform_full(rng: np.random.Generator, shots: int,
                        num_qubits: int) -> np.ndarray:
    """``shots`` bitstrings drawn uniformly from all 2^n, as a bool matrix.

    Column order matches ``BitArray.to_bool_array()`` - MSB first - because the
    postselection downstream slices alpha and beta halves out of it positionally
    and would silently swap the two spins if this were reversed.
    """
    return rng.integers(0, 2, size=(shots, num_qubits), dtype=np.int8).astype(bool)


def sample_uniform_sector(rng: np.random.Generator, shots: int, num_qubits: int,
                          num_alpha: int, num_beta: int) -> np.ndarray:
    """``shots`` bitstrings drawn uniformly from the sector; all survive.

    Each row gets exactly ``num_alpha`` occupied alpha orbitals and
    ``num_beta`` occupied beta ones, with the occupied positions chosen
    uniformly at random - which is a uniform draw over the sector's
    ``C(norb, n_alpha) * C(norb, n_beta)`` determinants, since every
    determinant corresponds to exactly one such pair of choices.
    """
    norb = num_qubits // 2
    bits = np.zeros((shots, num_qubits), dtype=bool)

    # `argsort` of uniform noise gives an independent uniform permutation per
    # row; taking the first k columns of it is a uniform k-subset. Vectorised
    # over shots, so a 100k-shot control costs no more than a loop-free draw.
    for offset, count in ((num_qubits // 2, num_alpha), (0, num_beta)):
        chosen = np.argsort(rng.random((shots, norb)), axis=1)[:, :count]
        rows = np.repeat(np.arange(shots), count)
        bits[rows, offset + chosen.ravel()] = True

    return bits


class SQD_Uniform(QEMTechniqueBase):
    """SQD driven by uniformly random bitstrings instead of a quantum device.

    Emits the same metadata schema as :class:`~...sqd.ibm.SQD_IBM` so both arms
    land in one summary table without special-casing. The fields that describe
    a device are null rather than absent: there was no job, no layout and no
    calibration, and a reader should be able to see that rather than infer it
    from a missing key.

    ``seed`` comes from the problem's ``extra_params["uniform_seed"]`` and is
    recorded in the metadata, so a control arm is reproducible run to run.
    """

    def run(
        self,
        problem: GeneratedProblem,
        pre_function: Callable | None = None,
        post_function: Callable | None = None,
    ) -> MitigatedResult:

        params = problem.extra_params
        num_qubits = problem.circuit.num_qubits
        shots = int(problem.config.shots)

        mode = params.get("uniform_mode", "full")
        if mode not in SAMPLING_MODES:
            raise ValueError(
                f"uniform_mode must be one of {SAMPLING_MODES}, got {mode!r}."
            )

        seed = params.get("uniform_seed")
        rng = np.random.default_rng(seed)

        num_alpha = int(params["num_alpha"])
        num_beta = int(params["num_beta"])

        # Milestone list has the same shape as the hardware path's - four
        # stamps, sampling then solving - so `execution_time_milestones` in the
        # result JSON is populated identically and the caller needs no branch.
        time_milestones = [time.perf_counter()]

        if mode == "full":
            bitstring_matrix = sample_uniform_full(rng, shots, num_qubits)
        else:
            bitstring_matrix = sample_uniform_sector(
                rng, shots, num_qubits, num_alpha, num_beta)

        time_milestones.append(time.perf_counter())

        pre_function() if pre_function else None

        time_milestones.append(time.perf_counter())

        solved = postselect_and_solve(bitstring_matrix, params)

        time_milestones.append(time.perf_counter())

        post_function() if post_function else None

        total_energy = solved["total_energy"]
        sci_state_summary = solved["sci_state_summary"]

        logger.info(
            "uniform control (%s, seed=%s): %d/%d shots survived (%.4f%%), "
            "subspace %d",
            mode, seed, solved["postselection"]["kept"], shots,
            100 * solved["postselection"]["survival_fraction"],
            solved["subspace_dimension"],
        )

        eresult = ExecutionResult(
            job_id=None,
            raw_result=None,
            result_type=ResultType.EIGEN,
            measurement_value=total_energy,
            fidelity=0,
            metadata={
                "eigenvalues": _complex_array_to_dict(np.array([total_energy])),
                "eigenvectors": (
                    sci_state_summary["amplitudes"]
                    if sci_state_summary["amplitudes_inline"]
                    else {"real": [], "imag": [],
                          "note": f"{sci_state_summary['num_amplitudes']} "
                                  "amplitudes; too large to inline. See "
                                  "sci_state_summary.dominant_configurations, "
                                  "or the saved .npz for the full vector."}
                ),
                **solved,
                # No device, so no layout to report. Null rather than omitted:
                # the summary writer reads these keys on every arm, and a
                # reader comparing rows should see "there was nothing here"
                # instead of a KeyError or a silently absent column.
                "layout": {
                    "requested": None,
                    "final": None,
                    "transpiled_against": None,
                    "scored_against": None,
                    "metrics": None,
                    "operation_counts": {},
                    "depth": 0,
                },
                # What makes this arm what it is, recorded with the results it
                # produced rather than only in the run config.
                "uniform_control": {
                    "mode": mode,
                    "seed": seed,
                    "distribution": (
                        "uniform over 2^n bitstrings" if mode == "full"
                        else "uniform over the (n_alpha, n_beta) sector"
                    ),
                },
            },
        )

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=[eresult],
            mitigated_value=eresult.measurement_value,
            raw_value=None,
            std_error=0,
            # No circuit was executed. Counted as zero rather than one so a
            # sweep's total quantum cost stays honest when the control is
            # included in it.
            num_circuits_executed=0,
            total_shots=shots,
            metadata={
                "technique": "sqd",
                "provider": "uniform_control",
                "num_samples": shots,
                "time_milestones": time_milestones,
            },
        )
