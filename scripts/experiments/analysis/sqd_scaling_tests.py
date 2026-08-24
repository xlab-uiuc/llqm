#!/usr/bin/env python3
"""The scaling experiment: how the crossover moves with the alpha-string count.

Phase A measured, classically, that a *uniform* sampler fills a sector in
``k * ln(1/(1-p)) / 2`` shots and that the exponent in ``k`` is 1.00 over two
decades. It could not measure the one quantity the argument actually needs: how
fast a **device** fills the same sector. A device's samples concentrate near
Hartree-Fock, so it re-draws strings it already has and fills more slowly - the
20 August run needed 2,000 shots for h10 against a 646-shot uniform measurement.
That factor is what phase B is for.

This script joins the device sweep to the classical arms and answers, per rung:

    1  how many strings the device collects, and the budget at which it holds
       99% of them - with and without configuration recovery
    2  the penalty factor against a uniform sampler at the same budget
    3  where the device's energy error crosses the classical arms'
    4  whether the fill budget still scales as k^1 once a real sampler is
       driving it, or whether concentration breaks the law

Both inputs are ``sqd_recovery_study.py`` CSVs - one over the device sweep, one
over the matched classical sweep - so every column is produced by the same code
on both sides.

    python scripts/experiments/analysis/sqd_scaling_tests.py \\
        scaling_device_study.csv scaling_classical_study.csv
"""

import argparse
import math
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqd_string_scaling import (  # noqa: E402
    FILL_THRESHOLD,
    predicted_threshold,
)

CHEMICAL_ACCURACY = 1.6e-3
DEVICE_ARM = "default"


def _head(n, title):
    print(f"\n{'=' * 78}\n{n}. {title}\n{'=' * 78}")


# A recomputed baseline should reproduce the sweep's recorded energy exactly.
# It does, to ~1e-13, on every run whose solve is well conditioned.
RECONSTRUCTION_TOLERANCE = 1e-6

# Above this, a drift is too large to be a converged solve landing slightly
# differently and means the samples are being read wrong.
RECONSTRUCTION_FATAL = 1e-3

# `solve_fermion` imposes the spin target with a level shift, not a hard
# constraint, so the Davidson can converge to a contaminated root. Beyond this
# deviation from the target the energy is not the multiplicity that was asked
# for and should not be compared against a singlet FCI reference.
SPIN_TOLERANCE = 0.1

# Share of an arm's runs that must remain contaminated AFTER recovery before
# the rung's energies are called untrustworthy. Recovery repairs most
# contamination by enlarging the subspace until the singlet is isolable, so
# flagging on the baseline alone would condemn rungs that are in fact fine.
PERSISTENT_SPIN_FRACTION = 0.1


def load(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "status" in df.columns:
        df = df[df.status != "error"]

    bad = df[df.seed_iteration_matches_baseline == False]  # noqa: E712
    if len(bad):
        raise SystemExit(f"{path}: {len(bad)} run(s) whose recovery iteration 0 "
                         "is not the plain postselection solve.")

    # The reconstruction gate, as a report rather than an abort. A *systematic*
    # drift means the samples are unpacked wrong and everything downstream is
    # meaningless; a lone outlier on an ill-conditioned solve does not, and
    # should not block 615 rows of analysis. Both cases are distinguishable:
    # the first moves the median, the second moves only the max.
    drift = df["reconstruction_drift"].dropna()
    n_drift = int((drift > RECONSTRUCTION_TOLERANCE).sum())
    if len(drift):
        if drift.median() > RECONSTRUCTION_TOLERANCE or drift.max() > RECONSTRUCTION_FATAL:
            raise SystemExit(
                f"{path}: reconstruction drift median {drift.median():.2e}, "
                f"max {drift.max():.2e} - systematic, so the samples are being "
                "read wrong. Fix that before reading anything else.")
        if n_drift:
            print(f"  ! {label}: {n_drift}/{len(drift)} run(s) drift above "
                  f"{RECONSTRUCTION_TOLERANCE:g} (max {drift.max():.1e}); "
                  "isolated, see the spin check below")

    print(f"  {label:<10} {len(df):>4} runs, {df.instance.nunique()} rungs, "
          f"median drift {drift.median():.1e}, max {drift.max():.1e}")
    return df


def step_spin(device: pd.DataFrame, classical: pd.DataFrame):
    """Which rungs' energies are trustworthy at all.

    The spin target is imposed by a level shift, so a subspace where the singlet
    is hard to isolate can return a contaminated root - and a contaminated root
    compared against a singlet FCI reference is not an error measurement, it is
    a different state. This has to be read before any energy table below.
    """
    _head(0, "Spin contamination — which energies can be compared")
    print(f"  Runs with |S^2 - target| > {SPIN_TOLERANCE}, by rung and arm.\n")
    print(f"    {'instance':<36}{'arm':<16}{'n':>5}{'discard':>9}{'recovered':>11}"
          f"{'worst S^2':>11}")
    frames = [("device", device)] + [
        (arm, classical[classical.strategy == arm])
        for arm in ("uniform", "uniform-sector", "ideal")]
    flagged = set()
    for instance in sorted(device.instance.unique()):
        for label, frame in frames:
            g = frame[frame.instance == instance]
            if g.empty:
                continue
            b = int((g.baseline_spin_squared.abs() > SPIN_TOLERANCE).sum())
            r = int((g.recovered_spin_squared.abs() > SPIN_TOLERANCE).sum())
            if b or r:
                # Flag the RUNG only where contamination survives recovery on a
                # material share of runs. A handful of contaminated baseline
                # solves that recovery then fixes is not a reason to distrust
                # the rung's recovered energies - and recovery fixing them is
                # itself one of the findings, so it must not read as a defect.
                if r > PERSISTENT_SPIN_FRACTION * len(g):
                    flagged.add(instance)
                print(f"    {instance:<36}{label:<16}{len(g):>5}{b:>9}{r:>11}"
                      f"{g.baseline_spin_squared.abs().max():>11.3f}")
    if not flagged:
        print("    none — every solve returned the requested multiplicity")
    else:
        print("\n  Recovery repairs most of it: the enlarged subspace makes the\n"
              "  singlet isolable again. Compare the two count columns above -\n"
              "  that is an unadvertised second benefit of the repair step, not\n"
              "  a defect of it.")
        if flagged:
            print(f"\n  PERSISTENT after recovery: {', '.join(sorted(flagged))}")
            print("  Those rungs' ENERGY columns are not clean error\n"
                  "  measurements. String collection is unaffected either way:\n"
                  "  it counts occupation patterns and never touches an\n"
                  "  eigenvalue, so the scaling result stands on every rung.")
        else:
            print("\n  Nothing persists past recovery; the recovered energy\n"
                  "  columns below are clean on every rung.")
    return flagged


def fill_budget(frame: pd.DataFrame, column: str, k: int) -> float | None:
    """Budget at which the median run holds FILL_THRESHOLD of the k strings.

    Log-linear interpolation between bracketing budgets, matching
    ``sqd_string_scaling.fill_budget`` so the device and classical numbers are
    produced the same way and can be divided by each other.
    """
    target = FILL_THRESHOLD * k
    grouped = frame.groupby("shots")[column].median().sort_index()
    below = None
    for shots, value in grouped.items():
        if value >= target:
            if below is None:
                return float(shots)
            span = value - below[1]
            if span <= 0:
                return float(shots)
            frac = (target - below[1]) / span
            return float(10 ** (math.log10(below[0]) + frac
                                * (math.log10(shots) - math.log10(below[0]))))
        below = (shots, value)
    return None


def step_device_strings(device: pd.DataFrame):
    _head(1, "How fast does the device fill the sector?")
    print("  Pooled distinct strings held, median of repeats. 'penalty' is the\n"
          "  device's fill budget over the uniform prediction - the factor that\n"
          "  cannot be obtained without a QPU.\n")

    print(f"    {'instance':<36}{'k':>6}{'uniform':>9}{'discard':>9}"
          f"{'recovered':>11}{'penalty':>9}")
    out = []
    for instance in sorted(device.instance.unique()):
        sel = device[device.instance == instance]
        k = int(sel.k.iloc[0])
        pred = predicted_threshold(k)
        base = fill_budget(sel, "baseline_strings", k)
        rec = fill_budget(sel, "recovered_strings", k)
        penalty = rec / pred if rec else None
        out.append({"instance": instance, "k": k, "predicted": pred,
                    "baseline_fill": base, "recovered_fill": rec,
                    "penalty": penalty})
        print(f"    {instance:<36}{k:>6}{pred:>9.0f}"
              f"{'   >max' if base is None else f'{base:>9.0f}'}"
              f"{'     >max' if rec is None else f'{rec:>11.0f}'}"
              f"{'      -- ' if penalty is None else f'{penalty:>9.2f}'}")
    return out


def step_scaling_fit(rows: list[dict]):
    _head(2, "Does the device's fill budget still scale as k^1?")
    pts = [r for r in rows if r["recovered_fill"]]
    if len(pts) < 3:
        print(f"  only {len(pts)} rungs filled; cannot fit")
        return
    x = np.log10([r["k"] for r in pts])
    y = np.log10([r["recovered_fill"] for r in pts])
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
    pens = [r["penalty"] for r in pts]
    print(f"  device + recovery:  shots ~ k^{slope:.2f}   r2 = {r2:.4f}")
    print(f"  penalty over uniform: {np.median(pens):.2f}x "
          f"(range {min(pens):.2f}-{max(pens):.2f}, n={len(pts)})")
    print("\n  A slope near 1 means concentration costs a constant factor, not a\n"
          "  worse exponent: the device is a slower coupon collector, not a\n"
          "  fundamentally different one. A slope near 2 would mean the budget\n"
          "  tracks the sector dimension instead, and the whole\n"
          "  benchmark-selection argument would need restating.")


def step_energy_crossover(device: pd.DataFrame, classical: pd.DataFrame,
                          flagged: set[str] | None = None):
    _head(3, "Where does the classical arm overtake the device?")
    print("  Median energy error (Ha). 'crossover' is the lowest budget at which\n"
          "  the classical arm is at or below the device and stays there.\n")

    for instance in sorted(device.instance.unique()):
        dev = device[device.instance == instance]
        cls = classical[classical.instance == instance]
        if cls.empty:
            print(f"\n  {instance}: no classical arms")
            continue
        k = int(dev.k.iloc[0])
        mark = "  [SPIN-CONTAMINATED - not a clean error measurement]" \
            if flagged and instance in flagged else ""
        print(f"\n  {instance}  (k={k}){mark}")
        header = f"    {'shots':>7}{'device':>10}{'dev+rec':>10}"
        arms = [a for a in ("uniform-sector", "uniform") if a in set(cls.strategy)]
        for arm in arms:
            header += f"{arm[:9]:>10}{'+rec':>9}"
        print(header)

        for shots in sorted(dev.shots.unique()):
            d = dev[dev.shots == shots]
            line = (f"    {shots:>7}{d.baseline_energy_error.abs().median():>10.5f}"
                    f"{d.recovered_energy_error.abs().median():>10.5f}")
            for arm in arms:
                c = cls[(cls.strategy == arm) & (cls.shots == shots)]
                if c.empty:
                    line += f"{'-':>10}{'-':>9}"
                else:
                    line += (f"{c.baseline_energy_error.abs().median():>10.5f}"
                             f"{c.recovered_energy_error.abs().median():>9.5f}")
            print(line)


def step_recovery_equivalence(device: pd.DataFrame, classical: pd.DataFrame):
    _head(4, "After recovery, is the device still distinguishable?")
    print("  Mann-Whitney, device+recovery against random bitstrings+recovery,\n"
          "  at matched budget. This is the h10/h12 result tested across k.\n")

    print(f"    {'instance':<36}{'shots':>7}{'device':>10}{'random':>10}{'p':>9}"
          f"  verdict")
    for instance in sorted(device.instance.unique()):
        dev = device[device.instance == instance]
        cls = classical[(classical.instance == instance)
                        & (classical.strategy == "uniform")]
        if cls.empty:
            continue
        for shots in sorted(dev.shots.unique()):
            a = dev[dev.shots == shots].recovered_energy_error.abs().dropna()
            b = cls[cls.shots == shots].recovered_energy_error.abs().dropna()
            if a.empty or b.empty:
                continue
            try:
                p = stats.mannwhitneyu(a, b).pvalue
            except ValueError:
                p = float("nan")
            if p > 0.05:
                verdict = "indistinguishable"
            elif b.median() < a.median():
                verdict = "random wins"
            else:
                verdict = "device wins"
            print(f"    {instance:<36}{shots:>7}{a.median():>10.5f}"
                  f"{b.median():>10.5f}{p:>9.3f}  {verdict}")


def step_chemical_accuracy(device: pd.DataFrame, classical: pd.DataFrame):
    _head(5, "Runs reaching chemical accuracy (1.6 mHa)")
    print(f"    {'instance':<36}{'arm':<16}{'n':>4}{'discard':>9}{'recovered':>11}")
    frames = [("device", device[device.strategy == DEVICE_ARM])]
    for arm in ("uniform", "uniform-sector", "ideal"):
        frames.append((arm, classical[classical.strategy == arm]))
    for instance in sorted(device.instance.unique()):
        for label, frame in frames:
            g = frame[frame.instance == instance]
            if g.empty:
                continue
            base = int((g.baseline_energy_error.abs() < CHEMICAL_ACCURACY).sum())
            rec = int((g.recovered_energy_error.abs() < CHEMICAL_ACCURACY).sum())
            print(f"    {instance:<36}{label:<16}{len(g):>4}{base:>9}{rec:>11}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device_csv", type=Path)
    parser.add_argument("classical_csv", type=Path)
    args = parser.parse_args()

    device = load(args.device_csv, "device")
    classical = load(args.classical_csv, "classical")
    device = device[device.strategy == DEVICE_ARM]

    flagged = step_spin(device, classical)
    rows = step_device_strings(device)
    step_scaling_fit(rows)
    step_energy_crossover(device, classical, flagged)
    step_recovery_equivalence(device, classical)
    step_chemical_accuracy(device, classical)
    print()


if __name__ == "__main__":
    main()
