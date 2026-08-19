#!/usr/bin/env python3
"""Test an SQD shot sweep against the hypothesis that the device contributed nothing.

Runs the six-step argument behind the "400 of 4096" analysis of
``out/sweep_20260819_123222``, in order. Each step is a separate check and each
depends on the one before it:

    1  does the qubit patch move survival at all?
    2  is there any coherence left for a better patch to preserve?
    3  does survival sit at |sector| / 2**n - the maximally mixed baseline?
    4  are the surviving samples uniform *within* the sector?
    5  is a determinant's importance related to how often it is sampled?
    6  do the exact energies follow from the sector being small, not from the state?

A sweep that passes all six is one where the quantum processor is indistinguishable
from a uniform random bitstring generator, and where any apparent SQD success is a
property of the sector size instead. Run it against a new sweep to check whether a
configuration change has moved the experiment off that null.

    python scripts/experiments/analysis/sqd_null_tests.py out/sweep_20260819_123222
"""

import argparse
import sys

from pathlib import Path

import numpy as np

from scipy import stats

from sweep_data import (alpha_marginals, as_bits, augment, load_summary,
                        mixed_baseline, reference_weights)

ARMS = ["best", "default", "worst"]


def _head(n, title):
    print(f"\n{'=' * 74}\n{n}. {title}\n{'=' * 74}")


# --- Step 1 ---------------------------------------------------------------


def step_layout_effect(df):
    """Compare survival across qubit patches, and the hardware gap behind them."""

    _head(1, "Does the qubit patch move survival?")

    present = [a for a in ARMS if a in set(df.strategy)]
    groups = [df[df.strategy == a].survival_fraction.values for a in present]

    for arm, values in zip(present, groups):
        print(f"  {arm:8s} survival {values.mean():.4%}  (sd {values.std(ddof=1):.4%})")

    if len(groups) > 1:
        f = stats.f_oneway(*groups)
        print(f"\n  one-way ANOVA over arms: F = {f.statistic:.2f}, p = {f.pvalue:.3f}")

    if {"best", "worst"} <= set(present):
        best = df[df.strategy == "best"].survival_fraction
        worst = df[df.strategy == "worst"].survival_fraction
        t = stats.ttest_ind(best, worst, equal_var=False)
        print(f"  best / worst = {best.mean() / worst.mean():.3f}x, "
              f"Welch t = {t.statistic:+.2f}, p = {t.pvalue:.3f}")

    print("\n  hardware gap the patches were selected for (worst / best):")

    for col in ["mean_two_qubit_error", "max_readout_error", "mean_readout_error",
                "realized_mean_two_qubit_error", "realized_max_readout_error",
                "realized_mean_readout_error"]:
        means = df.groupby("strategy")[col].mean()

        if {"best", "worst"} <= set(means.index) and means["best"]:
            print(f"    {col:34s} {means['worst'] / means['best']:8.2f}x")


# --- Step 2 ---------------------------------------------------------------


def step_decoherence(df):
    """Report expected success probability - the ceiling on any coherent signal."""

    _head(2, "Is there coherence left for a better patch to preserve?")

    esp = df.groupby("strategy")[["circuit_esp", "circuit_depth"]].mean()

    for arm, row in esp.iterrows():
        print(f"  {arm:8s} circuit ESP {row.circuit_esp:.3g}   "
              f"mean transpiled depth {row.circuit_depth:.0f}")

    best = esp.circuit_esp.max()
    print(f"\n  best arm ESP is {best:.3g}: a coherent signal cannot exceed this.")

    if best < 1e-2:
        print("  -> below 1%, so no arm retains a signal and the layout comparison")
        print("     is a comparison of two zeroes. Raise the optimization level or")
        print("     cut ansatz repetitions before reading anything into steps 1 and 3.")


# --- Step 3 ---------------------------------------------------------------


def step_baseline(df):
    """Test pooled survival against |sector| / 2**n_qubits."""

    _head(3, "Does survival sit at the maximally mixed baseline?")

    p = mixed_baseline(df)
    sector = int(df.sector_dimension.iloc[0])
    qubits = int(df.num_qubits.iloc[0])

    print(f"  sector {sector} of 2**{qubits} = {2 ** qubits} -> baseline {p:.5f}")

    kept, shots = int(df.kept.sum()), int(df.shots.sum())
    test = stats.binomtest(kept, shots, p)
    low, high = test.proportion_ci()

    print(f"  pooled {kept} kept / {shots} shots = {kept / shots:.5f}")
    print(f"  95% CI [{low:.5f}, {high:.5f}], exact binomial vs baseline p = {test.pvalue:.4f}")

    print("\n  per arm:")

    for arm, sub in df.groupby("strategy"):
        k, n = int(sub.kept.sum()), int(sub.shots.sum())
        t = stats.binomtest(k, n, p)
        print(f"    {arm:8s} {k / n:.5f}   p = {t.pvalue:.4f}")

    ratio = (kept / shots) / p
    print(f"\n  enrichment over the baseline: {ratio:.3f}x  (1.000x = no signal at all)")


# --- Step 4 ---------------------------------------------------------------


def step_uniformity(df):
    """Fit distinct-determinant counts against the coupon-collector prediction."""

    _head(4, "Are the surviving samples uniform within the sector?")

    sector = int(df.sector_dimension.iloc[0])
    predicted = sector * (1 - (1 - 1 / sector) ** df.kept)
    residual = df.unique_kept - predicted

    print(f"  model: unique = {sector} * (1 - (1 - 1/{sector})**kept), no free parameters")

    fit = stats.linregress(predicted, df.unique_kept)
    print(f"  observed = {fit.slope:.4f} * predicted {fit.intercept:+.3f}, "
          f"r2 = {fit.rvalue ** 2:.4f}")
    print(f"  mean residual {residual.mean():+.2f} determinants "
          f"(sd {residual.std(ddof=1):.2f}), "
          f"MAPE {np.mean(np.abs(residual / df.unique_kept)):.2%}")

    t = stats.ttest_1samp(residual, 0)
    print(f"  residual vs zero: t = {t.statistic:+.2f}, p = {t.pvalue:.4f}")

    if t.pvalue < 0.05:
        direction = "fewer" if residual.mean() < 0 else "more"
        print(f"  -> a small but real departure: {direction} distinct determinants than")
        print("     uniform sampling predicts. Check the size before reading into it.")


# --- Step 5 ---------------------------------------------------------------


def step_importance(df, sweep_dir):
    """Test whether a determinant's weight predicts how often it is collected."""

    _head(5, "Does importance predict how often a string is sampled?")

    weights, ref_alpha, _ = reference_weights(sweep_dir, df)
    marginals = alpha_marginals(weights, ref_alpha)
    norb = int(df.num_qubits.iloc[0]) // 2

    unsaturated = df[df.n_alpha < len(ref_alpha)]

    if unsaturated.empty:
        print("  every run collected every alpha string; this test needs runs that")
        print("  did not, so it carries no information for this sweep.")
        return

    print(f"  using the {len(unsaturated)} runs that had not collected all "
          f"{len(ref_alpha)} strings")

    rates, importances = [], []

    for string in ref_alpha:
        rate = float(np.mean([string not in row for row in unsaturated.missing_alpha]))
        rates.append(rate)
        importances.append(marginals[string])

    # Uniform sampling gives every string the same chance, set only by how many
    # draws the run made: each kept sample donates one alpha and one beta string.
    expected = float(np.mean([1 - (1 - 1 / len(ref_alpha)) ** (2 * k)
                              for k in unsaturated.kept]))

    order = np.argsort(importances)[::-1]
    print(f"\n  uniform-sampling prediction, identical for every string: {expected:.3f}")
    print("\n  string    share of ground state    collected in")

    for i in order[:4]:
        print(f"    {as_bits(ref_alpha[i], norb)}   {importances[i]:18.4%}   "
              f"{rates[i]:11.1%}")

    rho = stats.spearmanr(importances, rates)
    print(f"\n  Spearman(importance, collection rate) = {rho.statistic:+.3f}, "
          f"p = {rho.pvalue:.3f}")

    if rho.pvalue > 0.05:
        top = order[0]
        print(f"  -> no relationship. The most important string carries "
              f"{importances[top]:.1%} of the")
        print(f"     ground state and is collected at {rates[top]:.1%}; a coherent device")
        print("     would put it at essentially 100%.")


# --- Step 6 ---------------------------------------------------------------


def step_saturation(df, sweep_dir):
    """Show the exact energies follow from sector size rather than from the state."""

    _head(6, "Do the exact energies come from the sector being small?")

    weights, ref_alpha, _ = reference_weights(sweep_dir, df)
    marginals = alpha_marginals(weights, ref_alpha)
    n_strings = len(ref_alpha)
    norb = int(df.num_qubits.iloc[0]) // 2
    p = mixed_baseline(df)

    draws = n_strings * sum(1 / i for i in range(1, n_strings + 1))
    print(f"  collecting all {n_strings} alpha strings takes {draws:.1f} draws "
          f"= {draws / 2:.1f} kept")
    print(f"  at the mixed-state survival rate that is about {draws / 2 / p:.0f} shots")

    exact = df[df.energy_error < 1e-9]
    print(f"\n  runs returning the exact eigenvalue: {len(exact)} of {len(df)}")

    by_budget = df.assign(exact=df.energy_error < 1e-9).groupby("shots").exact.sum()

    for shots, count in by_budget.items():
        total = int((df.shots == shots).sum())
        print(f"    {shots:5d} shots  {count}/{total}"
              + ("   <- all arms identical here" if count == total else ""))

    dominant = ref_alpha[int(np.argmax([marginals[s] for s in ref_alpha]))]
    missed = df[~df.has_dominant]

    print(f"\n  the dominant string {as_bits(dominant, norb)} carries "
          f"{marginals[dominant]:.1%} of the ground state")
    print(f"  runs that missed it entirely: {len(missed)} of {len(df)}")

    if len(missed):
        print(f"    mean energy error when missed:  {missed.energy_error.mean():.4f} Ha")
        held = df[df.has_dominant & (df.energy_error > 1e-9)]
        print(f"    mean when held (unsaturated):   {held.energy_error.mean():.4f} Ha")

    # Under uniform sampling a string is missed with probability (1 - 1/S)**(2*kept).
    expected_misses = float(np.sum((1 - 1 / n_strings) ** (2 * df.kept)))
    print(f"\n  misses expected under uniform sampling: {expected_misses:.2f}")
    print(f"  observed: {len(missed)}   "
          f"Poisson P(>= observed) = "
          f"{1 - stats.poisson.cdf(len(missed) - 1, expected_misses):.3f}")

    unsat = df[df.energy_error > 1e-9]

    if len(unsat) > 2:
        cov = stats.spearmanr(unsat.subspace_coverage, unsat.energy_error)
        wgt = stats.spearmanr(unsat.captured_weight, unsat.energy_error)
        print(f"\n  predicting energy error across the {len(unsat)} unsaturated runs:")
        print(f"    subspace_coverage (dimensional) Spearman {cov.statistic:+.3f}  "
              f"p = {cov.pvalue:.4f}")
        print(f"    captured ground-state weight    Spearman {wgt.statistic:+.3f}  "
              f"p = {wgt.pvalue:.2e}")


# --- Confounds ------------------------------------------------------------


def step_confounds(df):
    """Flag the things that could masquerade as a shot-count effect."""

    _head(7, "Confounds")

    order = {s: i for i, s in enumerate(sorted(df.shots.unique()))}
    batch = df.shots.map(order)

    print("  Batches run in ascending shot order, so wall-clock drift and shot")
    print("  count are confounded. Survival against batch index:")

    for arm, sub in df.groupby("strategy"):
        fit = stats.linregress(batch[sub.index], sub.survival_fraction)
        flag = "  <- significant" if fit.pvalue < 0.05 else ""
        print(f"    {arm:8s} slope {fit.slope:+.5f} per batch, p = {fit.pvalue:.4f}{flag}")

    print("\n  Randomise batch order to separate the two.")


def main():
    parser = argparse.ArgumentParser(
        description="Test an SQD shot sweep against the maximally mixed null.")
    parser.add_argument("sweep_dir", type=Path,
                        help="Sweep directory written by sqd_shot_sweep.sh.")
    args = parser.parse_args()

    df = load_summary(args.sweep_dir)

    if (df.status != "ok").any():
        failed = int((df.status != "ok").sum())
        print(f"warning: dropping {failed} run(s) with status != ok", file=sys.stderr)
        df = df[df.status == "ok"].reset_index(drop=True)

    print(f"{len(df)} runs | instances {sorted(set(df.instance))} | "
          f"backends {sorted(set(df.backend))}")
    print(f"budgets {sorted(df.shots.unique().tolist())} | arms {sorted(set(df.strategy))}")

    df = augment(df, args.sweep_dir)

    step_layout_effect(df)
    step_decoherence(df)
    step_baseline(df)
    step_uniformity(df)
    step_importance(df, args.sweep_dir)
    step_saturation(df, args.sweep_dir)
    step_confounds(df)

    print()


if __name__ == "__main__":
    main()
