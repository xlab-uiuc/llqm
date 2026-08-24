#!/usr/bin/env python3
"""How the sector-filling budget scales with the alpha-string count k.

Every conclusion in the configuration-recovery study is bounded by one number:
``k = C(norb, n_alpha)``, the size of the string set the subspace is built from.
Recovery discards nothing, and the solver pools each kept sample's alpha *and*
beta string into one set, so filling the sector is a coupon-collector problem
over ``k`` coupons drawn ``2`` per shot:

    shots to collect all k  ~  k * ln(k) / 2

That predicted ~700 shots at k=252 and ~3,155 at k=924, against an observed full
sector by 2,000 and 921-of-924 at 8,000 on the ibm_fez sweep. Two points and a
formula is an extrapolation. This measures it across the ladder.

**No diagonalization happens here.** String collection is a property of the
sampler and the repair rule alone, so this script draws samples, repairs them
and counts - seconds per rung instead of the tens of minutes an eigenvalue
solve costs on a 4-million-determinant sector. That is also why it runs on
``n2_10e14o``, which ships no reference CI vector and cannot be scored any other
way.

Repair uses the **flat** prior (``repair_mode="flat"``, see
``qem_profiler.techniques.sqd.recovery``), which needs no solve to seed it and
repairs the Hamming weight at random. That makes the result a clean statement
about counting. S-CORE's occupancy prior only concentrates the repaired strings
further, so the measured budget here is if anything an *upper* bound on what
full recovery needs.

    python scripts/experiments/analysis/sqd_string_scaling.py \\
        --sqd-path experiments/sqd --out string_scaling.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import pathlib
import sys

from math import comb

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from qem_profiler.techniques.sqd.recovery import (  # noqa: E402
    counts_from_samples,
)
from qem_profiler.techniques.sqd.uniform import (  # noqa: E402
    sample_uniform_full,
    sample_uniform_sector,
)
from qiskit_addon_sqd.configuration_recovery import (  # noqa: E402
    recover_configurations,
)
from qiskit_addon_sqd.subsampling import (  # noqa: E402
    postselect_by_hamming_right_and_left,
)

logger = logging.getLogger("sqd_string_scaling")


# The ladder, in ascending k. Every rung is n_reps=1 with local interaction
# pairs - the configuration that gave a non-floor circuit ESP on real hardware.
# k is recomputed from the sidecar rather than trusted from this table.
LADDER = [
    "h6_local_nr1_r1.00_n12",
    "h10_local_nr1_r0.95_n20",
    "h2o_8e12o_631g_local_nr1_n24",
    "n2_10e12o_631g_local_nr1_r1.10_n24",
    "h12_local_nr1_r0.95_n24",
    "h12_stress_local_nr1_r1.91_n24",
    "n2_10e14o_631g_local_nr1_r1.10_n28",
]

# Fraction of the string set that counts as "filled". Not 1.0: the last coupon
# has a long tail, and a threshold at exactly k turns the measurement into a
# statement about the single rarest string rather than about the bulk.
FILL_THRESHOLD = 0.99


def predicted_full(k: int) -> float:
    """Shots to collect *every* string: the k*ln(k)/2 coupon budget.

    Two draws per shot, because the solver pools each kept sample's alpha and
    beta strings into one set (see `pooled_strings`).
    """
    return k * math.log(k) / 2


def predicted_threshold(k: int, fraction: float = FILL_THRESHOLD) -> float:
    """Shots to collect ``fraction`` of the strings - a *different* law.

    After m draws the expected coverage is ``k * (1 - exp(-m/k))``, so reaching
    a fixed fraction ``p`` takes ``m = k * ln(1/(1-p))`` draws regardless of k.
    The coefficient is a constant (4.61 at p = 0.99), not ``ln(k)``.

    This distinction is not pedantic and getting it wrong is easy: measured
    against ``k*ln(k)/2``, the fill budgets on this ladder drift from 0.93x at
    k=252 to 0.71x at k=2002 and look like a failing law. Measured against the
    threshold they actually cross, the same numbers sit at 1.07-1.20x across the
    whole range. The full-collection law is the right one for "the sector is
    exhausted"; this one is the right one for anything measured at a threshold.
    """
    return k * math.log(1.0 / (1.0 - fraction)) / 2


def pooled_strings(matrix: np.ndarray, norb: int) -> set[int]:
    """The distinct occupation strings a batch of in-sector samples contributes.

    ``solve_fermion(open_shell=False)`` merges the alpha and beta strings of
    every kept sample into ONE set and forms the subspace as ``pool x pool``.
    So the quantity that fills the sector is the size of that union, not the
    count of either spin separately - which is exactly why the coupon problem
    runs at two draws per shot.

    Bit order follows the trap recorded in DEVICE_RUN_HANDOFF.md: the matrix is
    MSB-first, alpha occupies the right-hand columns, and *within* each half
    column ``j`` holds orbital ``norb-1-j``. The halves are therefore reversed
    before being read as integers, or every string comes out bit-flipped
    relative to the reference encoding.
    """
    alpha = matrix[:, norb:][:, ::-1]
    beta = matrix[:, :norb][:, ::-1]
    weights = (1 << np.arange(norb)).astype(np.int64)
    return set(np.unique(np.concatenate([alpha @ weights, beta @ weights])).tolist())


def load_instance(sqd_path: pathlib.Path, name: str) -> dict | None:
    """The few sidecar fields this measurement needs. No integrals, no FCI."""
    path = sqd_path / f"{name}.ham.json"
    if not path.exists():
        return None
    spec = json.loads(path.read_text())
    norb = spec["num_spatial_orbitals"]
    num_alpha = spec["num_alpha"]
    if num_alpha != spec["num_beta"]:
        # The pooled-string argument assumes one shared string set, which only
        # holds at Sz = 0. An open-shell rung would need its own treatment.
        raise ValueError(f"{name}: n_alpha != n_beta; not on this ladder.")
    return {
        "name": name,
        "num_qubits": spec["num_qubits"],
        "norb": norb,
        "num_alpha": num_alpha,
        "num_beta": spec["num_beta"],
        "k": comb(norb, num_alpha),
        "sector_dimension": comb(norb, num_alpha) * comb(norb, spec["num_beta"]),
        "qasm": spec.get("qasm_file"),
    }


def collect(matrix: np.ndarray, inst: dict, rng: np.random.Generator,
            repair: bool) -> tuple[int, float]:
    """Distinct pooled strings from one batch, and the fraction of shots used.

    With ``repair=False`` this is plain postselection: out-of-sector shots are
    dropped and contribute nothing. With ``repair=True`` every shot is pushed
    back into the sector first, so the survival fraction stops mattering and
    only the *diversity* of the draws does.
    """
    norb = inst["norb"]
    num_alpha, num_beta = inst["num_alpha"], inst["num_beta"]

    if not repair:
        half = matrix.shape[1] // 2
        keep = ((matrix[:, half:].sum(axis=1) == num_alpha)
                & (matrix[:, :half].sum(axis=1) == num_beta))
        if not keep.any():
            return 0, 0.0
        return len(pooled_strings(matrix[keep], norb)), float(keep.mean())

    unique, probs = counts_from_samples(matrix)
    # Flat prior: pinned at the naive filling ratio, so every flip probability
    # collapses to eps and the Hamming weight is repaired at random. No solve
    # is needed to seed it, which is what keeps this script cheap.
    flat = (np.full(norb, num_alpha / norb), np.full(norb, num_beta / norb))
    repaired, repaired_probs = recover_configurations(
        unique, probs, flat, num_alpha, num_beta, rand_seed=rng)
    kept, _ = postselect_by_hamming_right_and_left(
        repaired, repaired_probs, hamming_right=num_alpha, hamming_left=num_beta)
    if len(kept) == 0:
        return 0, 0.0
    return len(pooled_strings(kept, norb)), 1.0


def fill_budget(rows: list[dict], k: int) -> float | None:
    """Interpolate the budget at which FILL_THRESHOLD of the strings are held.

    Log-linear between the two bracketing budgets, because the collection curve
    is a function of log(shots) over this range and a linear interpolation on
    the raw axis would bias the estimate low.
    """
    target = FILL_THRESHOLD * k
    below = None
    for row in sorted(rows, key=lambda r: r["shots"]):
        if row["strings"] >= target:
            if below is None:
                return float(row["shots"])
            span = row["strings"] - below["strings"]
            if span <= 0:
                return float(row["shots"])
            frac = (target - below["strings"]) / span
            return float(10 ** (math.log10(below["shots"])
                                + frac * (math.log10(row["shots"])
                                          - math.log10(below["shots"]))))
        below = row
    return None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqd-path", type=pathlib.Path,
                        default=pathlib.Path("experiments/sqd"))
    parser.add_argument("--instances", type=str, nargs="*", default=None,
                        help="Override the ladder.")
    parser.add_argument("--shots", type=int, nargs="+",
                        default=[50, 100, 200, 500, 1000, 2000, 4000, 8000,
                                 16000, 32000],
                        help="Budgets to sweep.")
    parser.add_argument("--repeats", type=int, default=20,
                        help="Draws per (instance, arm, budget). Cheap - there "
                             "is no eigenvalue solve here.")
    parser.add_argument("--seed", type=int, default=20260822)
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path("string_scaling.csv"))
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    names = args.instances or LADDER
    rows: list[dict] = []
    summary: list[dict] = []

    for name in names:
        inst = load_instance(args.sqd_path, name)
        if inst is None:
            logger.warning("skipping %s: not generated yet", name)
            continue

        k = inst["k"]
        pred_full = predicted_full(k)
        pred_thr = predicted_threshold(k)
        logger.info("\n%s  k=%d  norb=%d  n_alpha=%d  %d qubits  "
                    "predicted: %.0f shots to %.0f%%, %.0f to exhaust",
                    name, k, inst["norb"], inst["num_alpha"],
                    inst["num_qubits"], pred_thr, 100 * FILL_THRESHOLD,
                    pred_full)

        rng = np.random.default_rng(args.seed)
        per_arm: dict[str, list[dict]] = {}

        for arm, sampler, repair in (
            # The pure coupon-collector reference: every shot lands in the
            # sector already, so nothing is discarded and nothing is repaired.
            ("uniform-sector", "sector", False),
            # Random bitstrings, discarded the classical way. Survival is
            # |sector| / 2^n, so this is the same curve stretched by 1/s.
            ("uniform", "full", False),
            # Random bitstrings, repaired. This is the arm the recovery study
            # showed matching the device, and the one the law is about.
            ("uniform+recovery", "full", True),
        ):
            for shots in args.shots:
                counts, survivals = [], []
                for _ in range(args.repeats):
                    if sampler == "sector":
                        matrix = sample_uniform_sector(
                            rng, shots, inst["num_qubits"],
                            inst["num_alpha"], inst["num_beta"])
                    else:
                        matrix = sample_uniform_full(
                            rng, shots, inst["num_qubits"])
                    n, surv = collect(matrix, inst, rng, repair)
                    counts.append(n)
                    survivals.append(surv)

                row = {
                    "instance": name,
                    "num_qubits": inst["num_qubits"],
                    "norb": inst["norb"],
                    "k": k,
                    "sector_dimension": inst["sector_dimension"],
                    "arm": arm,
                    "shots": shots,
                    "repeats": args.repeats,
                    "strings": float(np.median(counts)),
                    "strings_sd": float(np.std(counts, ddof=1))
                                  if len(counts) > 1 else 0.0,
                    "fraction_of_k": float(np.median(counts)) / k,
                    "survival": float(np.median(survivals)),
                    # Both laws travel with every row: the threshold one is
                    # what `measured_fill_shots` should be read against, the
                    # full one is the budget to exhaust the sector outright.
                    "predicted_threshold_shots": pred_thr,
                    "predicted_full_shots": pred_full,
                }
                rows.append(row)
                per_arm.setdefault(arm, []).append(row)

        for arm, arm_rows in per_arm.items():
            measured = fill_budget(arm_rows, k)
            ratio = measured / pred_thr if measured else None
            summary.append({
                "instance": name, "k": k, "arm": arm,
                "predicted_threshold_shots": pred_thr,
                "predicted_full_shots": pred_full,
                "measured_fill_shots": measured,
                "ratio": ratio,
            })
            logger.info("  %-18s %s%% at %s shots  (%s x predicted)",
                        arm, int(100 * FILL_THRESHOLD),
                        "  >max" if measured is None else f"{measured:8.0f}",
                        " -- " if ratio is None else f"{ratio:.2f}")

    if not rows:
        logger.error("no instances measured")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("\nwrote %s (%d rows)", args.out, len(rows))

    summary_path = args.out.with_name(args.out.stem + "_fit.csv")
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    logger.info("wrote %s", summary_path)

    report_fit(summary)


def report_fit(summary: list[dict]) -> None:
    """Is the measured fill budget proportional to k*ln(k)/2?

    Fitted in log space on ``k``, not on the prediction, so the exponent is a
    free parameter: a slope near 1 says the budget really is close to linear in
    k (times the log), and a slope near 2 would say it tracks the *sector*
    dimension instead - which is the mistake the analysis README records as
    overestimating resistance by a square root.
    """
    print(f"\n{'=' * 74}\nScaling fit\n{'=' * 74}")
    for arm in ("uniform-sector", "uniform+recovery", "uniform"):
        pts = [s for s in summary
               if s["arm"] == arm and s["measured_fill_shots"]]
        if len(pts) < 3:
            print(f"  {arm:<18} too few points that filled ({len(pts)})")
            continue
        x = np.log10([p["k"] for p in pts])
        y = np.log10([p["measured_fill_shots"] for p in pts])
        slope, intercept = np.polyfit(x, y, 1)
        pred = slope * x + intercept
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
        ratios = [p["measured_fill_shots"] / p["predicted_threshold_shots"]
                  for p in pts]
        print(f"  {arm:<18} n={len(pts)}  shots ~ k^{slope:.2f}  "
              f"r2={r2:.4f}  measured/predicted "
              f"{min(ratios):.2f}-{max(ratios):.2f}")


if __name__ == "__main__":
    main()
