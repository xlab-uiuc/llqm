"""
Self-consistent configuration recovery (S-CORE) for SQD.

Plain postselection *discards* every shot whose occupation pattern is wrong.
Configuration recovery repairs them instead: given an estimate of the average
occupancy of each spin orbital, a bitstring with the wrong Hamming weight is
pushed back into the ``(n_alpha, n_beta)`` sector by flipping the bits that
disagree most with that estimate. The occupancies come from the previous
iteration's solve, so the procedure alternates repair and diagonalization until
it stops moving - hence "self-consistent". It is the standard postprocessing
step in the SQD literature (Robledo-Moreno et al., arXiv:2405.05068) and the
thing this codebase was, until now, deliberately not doing.

Two things about it are worth stating before reading any result it produces.

**It is variational.** Every configuration it emits is inside the sector by
construction, so each iteration's subspace is a legitimate variational subspace
for the sector ground state and its energy is an upper bound. Taking the
minimum over iterations is therefore sound, not cherry-picking.

**It manufactures determinants.** A repaired bitstring is not a measurement.
On an instance whose sector is small enough to enumerate, recovery can fill the
subspace with configurations whose only provenance is the repair rule, and the
energy will fall for the same reason the `uniform-sector` control's energy
falls: enumeration, not signal. That is why
``scripts/experiments/analysis/sqd_recovery_study.py`` runs recovery on the
`uniform` arm as well. If random bitstrings plus recovery match the device plus
recovery, the recovery did the work.

The loop here is the tutorial loop from ``qiskit-addon-sqd``, with two
deliberate differences:

- **No subsampling by default.** The addon splits the recovered configurations
  into batches and solves each, because on large instances the full set will
  not fit. These instances have sectors of 63,504 (h10) and 853,776 (h12)
  determinants and the existing pipeline already solves over everything that
  survives, so batching is off unless asked for. Leaving it on would confound
  "recovery helps" with "batching helps".
- **The seed iteration is the existing pipeline, exactly.** Iteration 0 is
  plain postselection with no repair, so its energy reproduces
  ``postselect_and_solve`` bit for bit and the A/B comparison is internal to
  one function rather than across two code paths.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from qiskit_addon_sqd.configuration_recovery import recover_configurations
from qiskit_addon_sqd.fermion import solve_fermion
from qiskit_addon_sqd.subsampling import (
    postselect_by_hamming_right_and_left,
    subsample,
)


logger = logging.getLogger(__name__)


# How many repair/solve rounds to run past the seed. The addon tutorial uses
# 5-10; the occupancies on these instances settle within 2-3 because the ground
# state is concentrated on one determinant, so 5 leaves headroom without
# costing much - each iteration is one selected-CI solve.
DEFAULT_ITERATIONS = 5

# Where the repair rule gets its occupancies from.
#
#   occupancy   S-CORE proper. Occupancies come from the previous iteration's
#               diagonalization, so the repair is guided by the emerging ground
#               state and the loop is self-consistent.
#   flat        The ablation. Occupancies are pinned at the naive filling ratio
#               n_elec / norb for every orbital and never updated. At that
#               value every flip probability in the addon's rule collapses to
#               `eps`, so the choice of which bits to flip becomes uniform over
#               the candidates - i.e. the Hamming weight is repaired at random.
#
# The ablation is not "random in-sector strings": it keeps the measured bits and
# only fixes the excess or deficit, exactly as S-CORE does. That is the point -
# it holds "use the sampled bitstring" fixed and removes only the *prior*, so
# the difference between the two modes is the value of the occupancy
# information and nothing else.
REPAIR_MODES = ("occupancy", "flat")


def _sector_mask(matrix: np.ndarray, num_alpha: int, num_beta: int) -> np.ndarray:
    """Rows of an MSB-first bool matrix that sit in the (n_alpha, n_beta) sector.

    Same slicing as ``postselect_and_solve``: alpha occupies the right-hand
    columns, beta the left-hand ones. Duplicated here rather than imported
    because importing it from ``ibm`` would make this module and that one
    mutually dependent.
    """
    half = matrix.shape[1] // 2
    return (
        (matrix[:, half:].sum(axis=1) == num_alpha)
        & (matrix[:, :half].sum(axis=1) == num_beta)
    )


def counts_from_samples(bitstring_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse per-shot rows into unique bitstrings and their frequencies.

    ``recover_configurations`` walks its input row by row in Python, so handing
    it 8,000 raw shots costs 8,000 corrections where 800 unique strings cost
    800. The frequencies carry the multiplicity that would otherwise be lost -
    they are the probability distribution the repair rule reweights.
    """
    unique, counts = np.unique(bitstring_matrix, axis=0, return_counts=True)
    return unique, counts / counts.sum()


def _solve_batch(batch: np.ndarray, params: dict):
    """One selected-CI solve, with this codebase's spin conventions.

    ``open_shell=False`` pools the alpha and beta strings into one set used for
    both spins, which is what makes the subspace ``pool x pool`` rather than a
    product of two separate sets. It is the same call
    ``postselect_and_solve`` makes, and the two must not drift.
    """
    num_alpha = int(params["num_alpha"])
    num_beta = int(params["num_beta"])
    return solve_fermion(
        batch,
        params["hcore"],
        params["eri"],
        open_shell=(num_alpha != num_beta),
        spin_sq=params["spin_squared_target"],
    )


def run_configuration_recovery(
    bitstring_matrix: np.ndarray,
    params: dict,
    *,
    iterations: int = DEFAULT_ITERATIONS,
    seed: int | None = None,
    num_batches: int = 1,
    samples_per_batch: int | None = None,
    repair_mode: str = "occupancy",
) -> dict:
    """Run S-CORE over a batch of sampled bitstrings.

    ``bitstring_matrix`` is MSB-first, one row per shot, exactly as
    ``postselect_and_solve`` takes it.

    Returns the best iteration's solve alongside a per-iteration trace. The
    caller is expected to report both: the trace is what distinguishes
    "recovery converged to something better" from "iteration 0 was already the
    answer and the rest was noise".

    ``num_batches``/``samples_per_batch`` reproduce the addon's batching when
    asked for. Left at the defaults there is a single batch holding every
    recovered configuration, which is what makes iteration 0 identical to plain
    postselection.

    ``repair_mode="flat"`` is the ablation described at ``REPAIR_MODES``: same
    loop, same shots, occupancy prior removed.
    """
    if repair_mode not in REPAIR_MODES:
        raise ValueError(
            f"repair_mode must be one of {REPAIR_MODES}, got {repair_mode!r}.")

    num_alpha = int(params["num_alpha"])
    num_beta = int(params["num_beta"])
    norb = int(params["num_spatial_orbitals"])
    rng = np.random.default_rng(seed)

    unique_matrix, probabilities = counts_from_samples(bitstring_matrix)

    # The naive filling ratio, which is what the flat ablation pins the
    # occupancies to and what the occupancy path falls back on when not one
    # sample landed in the sector.
    flat_occupancies = (np.full(norb, num_alpha / norb),
                        np.full(norb, num_beta / norb))

    # Occupancies are what the repair rule needs and what it does not have on
    # the first pass. `None` means "no repair yet", so iteration 0 is plain
    # postselection in both modes.
    occupancies: tuple[np.ndarray, np.ndarray] | None = None

    trace: list[dict] = []
    best: dict | None = None

    # Wall time split into the repair step (recovery, postselection,
    # subsampling) and the selected-CI solves it feeds. The two scale on
    # entirely different axes - repair with shots, solves with subspace
    # dimension - and on a large instance the solves dominate by orders of
    # magnitude, so a single "recovery time" would hide where it went.
    loop_start = time.perf_counter()
    repair_total = solve_total = 0.0

    for iteration in range(iterations + 1):
        repair_start = time.perf_counter()
        if occupancies is None:
            candidates, candidate_probs = unique_matrix, probabilities
        else:
            candidates, candidate_probs = recover_configurations(
                unique_matrix,
                probabilities,
                occupancies,
                num_alpha,
                num_beta,
                rand_seed=rng,
            )

        # Recovery does not *guarantee* the right Hamming weight: when every
        # flip probability in a half comes out zero the addon leaves that half
        # alone. So postselect after repairing, exactly as the addon's own
        # pipeline does.
        kept_matrix, kept_probs = postselect_by_hamming_right_and_left(
            candidates,
            candidate_probs,
            hamming_right=num_alpha,
            hamming_left=num_beta,
        )

        # The recovered configurations, before any batching. This is the
        # number that answers "how much of the discarded budget came back".
        recovered_weight = float(
            candidate_probs[_sector_mask(candidates, num_alpha, num_beta)].sum()
        ) if len(candidates) else 0.0

        if len(kept_matrix) == 0:
            # Only reachable at iteration 0, and only when not a single shot
            # landed in the sector. Seeding the occupancies from the naive
            # ratio lets the repair rule run anyway: with occ == the expected
            # ratio every flip probability collapses to `eps`, so the
            # correction becomes a uniform random repair of the Hamming
            # weight. That is a weak seed, not a broken one, and it is
            # strictly better than the ValueError the non-recovery path
            # raises here.
            if iteration == 0 and occupancies is None:
                occupancies = flat_occupancies
                repair_time = time.perf_counter() - repair_start
                repair_total += repair_time
                trace.append({
                    "iteration": iteration,
                    "energy": None,
                    "note": "no sample in the sector; seeded occupancies "
                            "from the naive filling ratio",
                    "kept": 0,
                    "recovered_weight": recovered_weight,
                    "repair_time_s": repair_time,
                    "solve_time_s": 0.0,
                })
                continue
            raise ValueError(
                "configuration recovery produced no in-sector configuration "
                f"at iteration {iteration}."
            )

        if samples_per_batch is None:
            batches = [kept_matrix]
        else:
            batches = subsample(
                kept_matrix, kept_probs, samples_per_batch, num_batches,
                rand_seed=rng,
            )

        solve_start = time.perf_counter()
        repair_time = solve_start - repair_start

        energies, occupancy_estimates, solutions = [], [], []
        for batch in batches:
            energy, sci_state, avg_occupancies, spin_sq = _solve_batch(batch, params)
            energies.append(float(energy))
            occupancy_estimates.append(avg_occupancies)
            solutions.append((float(energy), sci_state, float(spin_sq), batch))

        solve_time = time.perf_counter() - solve_start
        repair_total += repair_time
        solve_total += solve_time

        # The occupancy estimate that seeds the next repair is averaged over
        # batches, per the addon tutorial. With the default single batch this
        # is just that batch's estimate.
        #
        # Under the ablation it is discarded and the flat prior reinstated: the
        # solve still runs, and its energy is still reported, but nothing it
        # learned about the ground state is allowed back into the repair. That
        # is the whole of the difference between the two modes.
        if repair_mode == "flat":
            occupancies = flat_occupancies
        else:
            occupancies = (
                np.mean([occ[0] for occ in occupancy_estimates], axis=0),
                np.mean([occ[1] for occ in occupancy_estimates], axis=0),
            )

        # Lowest energy wins within an iteration and across them. Legitimate
        # because every configuration is in-sector, so every subspace solve is
        # a variational upper bound on the same quantity.
        best_index = int(np.argmin(energies))
        energy, sci_state, spin_sq, batch = solutions[best_index]

        trace.append({
            "iteration": iteration,
            "energy": energy + float(params["core_energy"]),
            "active_space_energy": energy,
            "spin_squared": spin_sq,
            "kept": int(len(kept_matrix)),
            "unique_configurations": int(
                np.unique(kept_matrix, axis=0).shape[0]),
            "subspace_dimension": int(sci_state.amplitudes.size),
            # Share of the sampled distribution that made it into the sector
            # after repair. 1.0 means nothing was discarded.
            "recovered_weight": recovered_weight,
            "batch_energies": [e + float(params["core_energy"]) for e in energies],
            "repair_time_s": repair_time,
            "solve_time_s": solve_time,
        })

        if best is None or energy < best["active_space_energy"]:
            best = {
                "iteration": iteration,
                "active_space_energy": energy,
                "sci_state": sci_state,
                "spin_squared": spin_sq,
                "solve_matrix": batch,
                "kept_matrix": kept_matrix,
                "recovered_weight": recovered_weight,
            }

    assert best is not None
    best["trace"] = trace
    best["occupancies"] = occupancies
    # `total_s` is the whole loop, so it also covers the bookkeeping between
    # the two timed phases; `repair_s + solve_s` falls short of it by that.
    best["timing"] = {
        "total_s": time.perf_counter() - loop_start,
        "repair_s": repair_total,
        "solve_s": solve_total,
    }
    return best
