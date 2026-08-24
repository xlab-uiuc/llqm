#!/usr/bin/env python3
"""What configuration recovery did, and whether the device is why.

Reads the CSV that ``sqd_recovery_study.py`` writes and answers four questions
in order. They are ordered because each only means something given the one
before it.

    1  does recovery lower the energy error on the device arm?
    2  does it lower the discard count?
    3  does it lower the energy error on arms with *no device at all*?
    4  after recovery, can any arm still be told apart from the others?

A result where 1 and 2 pass and 3 also passes is not a result about SQD. The
repair rule emits in-sector configurations from whatever it is handed, so on a
sector small enough to fill it will lower the energy of uniformly random
bitstrings just as well - and question 4 is where that shows up as arms
collapsing onto each other.

    python scripts/experiments/analysis/sqd_recovery_tests.py recovery_study.csv
"""

import argparse
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from scipy import stats


# Chemical accuracy, in Hartree. The threshold the SQD literature reports
# against, and the one the device run's handoff table counts runs against.
CHEMICAL_ACCURACY = 1.6e-3

DEVICE_ARM = "default"
SECTOR_ARM = "uniform-sector"
NAIVE_ARM = "uniform"
IDEAL_ARM = "ideal"

ARM_ORDER = [DEVICE_ARM, SECTOR_ARM, NAIVE_ARM, IDEAL_ARM]


def _head(n, title):
    print(f"\n{'=' * 78}\n{n}. {title}\n{'=' * 78}")


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "status" in df.columns:
        bad = df[df.status == "error"]
        if len(bad):
            print(f"  ! {len(bad)} run(s) failed and are excluded", file=sys.stderr)
        df = df[df.status != "error"]

    # The reconstruction gate. Every downstream number is a comparison against
    # `baseline_energy_error`, so if that does not reproduce what the sweep
    # recorded, the samples were unpacked wrong and nothing below is real.
    drift = df["reconstruction_drift"].dropna()
    if len(drift) and drift.max() > 1e-6:
        raise SystemExit(
            f"reconstruction drift up to {drift.max():.2e} - the recomputed "
            "baseline does not reproduce the sweep's recorded energies. Fix "
            "that before reading anything else.")
    print(f"  reconstruction: {len(drift)} runs, max drift {drift.max():.2e}")

    mismatched = df[df.seed_iteration_matches_baseline == False]  # noqa: E712
    if len(mismatched):
        raise SystemExit(
            f"{len(mismatched)} run(s) whose recovery iteration 0 does not "
            "equal the plain postselection solve; the A/B is not paired.")

    return df


def _paired(df, column_a, column_b):
    """Wilcoxon signed-rank over a paired column, with the median shift.

    Paired, not two-sample: both columns come from the *same shots*, so the
    run-to-run variation that dominates a two-sample test is differenced away.
    """
    a = df[column_a].values
    b = df[column_b].values
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 2 or np.allclose(a, b):
        return len(a), float(np.median(a) if len(a) else np.nan), \
            float(np.median(b) if len(b) else np.nan), None
    try:
        p = stats.wilcoxon(a, b).pvalue
    except ValueError:
        p = None
    return len(a), float(np.median(a)), float(np.median(b)), p


def step_device_energy(df):
    _head(1, "Does recovery lower the energy error on the device arm?")

    device = df[df.strategy == DEVICE_ARM]
    if device.empty:
        print("  no device arm in this study")
        return

    for instance in sorted(device.instance.unique()):
        print(f"\n  {instance}")
        print(f"    {'shots':>7} {'n':>3} {'without':>10} {'with':>10} "
              f"{'factor':>8} {'p':>10}")
        for shots in sorted(device[device.instance == instance].shots.unique()):
            group = device[(device.instance == instance) & (device.shots == shots)]
            n, base, recov, p = _paired(
                group, "baseline_energy_error", "recovered_energy_error")
            factor = base / recov if recov else float("inf")
            print(f"    {shots:>7} {n:>3} {base:>10.5f} {recov:>10.5f} "
                  f"{factor:>8.1f} {'' if p is None else f'{p:>10.2e}'}")


def step_discards(df):
    _head(2, "Does recovery lower the discard count?")

    print(f"    {'arm':<15} {'n':>4} {'discarded':>11} {'after recovery':>16} "
          f"{'configs before':>15} {'configs after':>14}")
    for arm in ARM_ORDER:
        group = df[df.strategy == arm]
        if group.empty:
            continue
        print(f"    {arm:<15} {len(group):>4} "
              f"{group.discarded_baseline.median():>11.4f} "
              f"{group.discarded_recovered.median():>16.6f} "
              f"{group.baseline_unique_kept.median():>15.0f} "
              f"{group.recovered_configurations.median():>14.0f}")

    print("\n  'configs' is the number of distinct in-sector configurations "
          "reaching the\n  solver. Recovery does not add shots; it converts "
          "discarded ones into\n  configurations, which is where the energy "
          "improvement comes from.")


def step_classical_arms(df):
    _head(3, "Does recovery do the same for arms with no device at all?")

    print("  If it does, the improvement in step 1 is a property of the repair\n"
          "  rule and the sector size, not of anything the QPU produced.\n")

    for instance in sorted(df.instance.unique()):
        print(f"\n  {instance}")
        print(f"    {'shots':>7} " + "".join(
            f"{arm:>26}" for arm in ARM_ORDER if arm in set(df.strategy)))
        print(f"    {'':>7} " + "".join(
            f"{'without':>13}{'with':>13}"
            for arm in ARM_ORDER if arm in set(df.strategy)))
        for shots in sorted(df[df.instance == instance].shots.unique()):
            cells = ""
            for arm in ARM_ORDER:
                if arm not in set(df.strategy):
                    continue
                group = df[(df.instance == instance) & (df.shots == shots)
                           & (df.strategy == arm)]
                if group.empty:
                    cells += f"{'-':>13}{'-':>13}"
                    continue
                cells += (f"{group.baseline_energy_error.median():>13.5f}"
                          f"{group.recovered_energy_error.median():>13.5f}")
            print(f"    {shots:>7} " + cells)


def step_separability(df):
    _head(4, "After recovery, can the arms still be told apart?")

    print("  Mann-Whitney on recovered energy error, device against each\n"
          "  classical arm, at matched budget. A device arm that is no longer\n"
          "  distinguishable from uniformly random bitstrings has had its\n"
          "  contribution erased by the postprocessing, not amplified by it.\n")

    for instance in sorted(df.instance.unique()):
        print(f"\n  {instance}")
        others = [a for a in (SECTOR_ARM, NAIVE_ARM, IDEAL_ARM)
                  if a in set(df.strategy)]
        header = f"    {'shots':>7} {'device':>10}"
        for arm in others:
            header += f" {arm[:12]:>12} {'p':>9}"
        print(header)

        for shots in sorted(df[df.instance == instance].shots.unique()):
            sel = df[(df.instance == instance) & (df.shots == shots)]
            device = sel[sel.strategy == DEVICE_ARM].recovered_energy_error.dropna()
            if device.empty:
                continue
            line = f"    {shots:>7} {device.median():>10.5f}"
            for arm in others:
                other = sel[sel.strategy == arm].recovered_energy_error.dropna()
                if other.empty:
                    line += f" {'-':>12} {'-':>9}"
                    continue
                try:
                    p = stats.mannwhitneyu(device, other).pvalue
                except ValueError:
                    p = float("nan")
                line += f" {other.median():>12.5f} {p:>9.2e}"
            print(line)


def step_chemical_accuracy(df):
    _head(5, "Runs reaching chemical accuracy (1.6 mHa)")

    print(f"    {'instance':<26} {'arm':<15} {'n':>4} {'without':>9} {'with':>7}")
    for instance in sorted(df.instance.unique()):
        for arm in ARM_ORDER:
            group = df[(df.instance == instance) & (df.strategy == arm)]
            if group.empty:
                continue
            base = int((group.baseline_energy_error.abs() < CHEMICAL_ACCURACY).sum())
            recov = int((group.recovered_energy_error.abs() < CHEMICAL_ACCURACY).sum())
            print(f"    {instance:<26} {arm:<15} {len(group):>4} "
                  f"{base:>9} {recov:>7}")


def step_saturation(df):
    _head(6, "Is recovery filling the sector?")

    print("  Recovered captured weight against subspace size. A subspace that\n"
          "  spans the whole sector returns exact FCI whatever produced it, so\n"
          "  this is the check on whether the energies above mean anything\n"
          "  beyond enumeration.\n")

    print(f"    {'instance':<26} {'arm':<15} {'shots':>7} "
          f"{'subspace':>12} {'captured':>10} {'sector':>10}")
    for instance in sorted(df.instance.unique()):
        for arm in ARM_ORDER:
            for shots in sorted(df[df.instance == instance].shots.unique()):
                group = df[(df.instance == instance) & (df.strategy == arm)
                           & (df.shots == shots)]
                if group.empty:
                    continue
                print(f"    {instance:<26} {arm:<15} {shots:>7} "
                      f"{group.recovered_subspace_dimension.median():>12.0f} "
                      f"{group.recovered_captured_weight.median():>10.6f} "
                      f"{group.baseline_subspace_dimension.median():>10.0f}")


def step_ablation(df):
    """Split recovery's gain into enumeration and the occupancy prior.

    Only runs when the study was given ``--ablate``. The flat arm repairs the
    Hamming weight at random instead of toward the emerging ground state, on
    the same shots with the same seed, so:

        baseline -> flat      what having more configurations is worth
        flat     -> recovered what *knowing which* configurations is worth

    If the second gap is small next to the first, recovery is enumeration with
    a prior bolted on, and the prior is not where the result lives.
    """
    if "flat_energy_error" not in df.columns:
        return

    _head(7, "Ablation: how much of the gain is the occupancy prior?")

    print("  Median energy error (Ha). 'flat' is the same loop with the prior\n"
          "  pinned at the naive filling ratio and never updated.\n")

    # Below this the solve has reached the sector and the energy is exact.
    # Decades computed across that floor are noise divided by noise - they
    # produced readings of +8.8 and -5.5 in an earlier version of this table -
    # so budgets where both repaired arms are exact report as such instead.
    EXACT = 1e-6

    print(f"    {'instance':<26} {'arm':<10} {'shots':>7} {'discard':>10} "
          f"{'flat':>10} {'S-CORE':>10} {'enum':>7} {'prior':>7}")

    for instance in sorted(df.instance.unique()):
        for arm in (DEVICE_ARM, NAIVE_ARM):
            group_all = df[(df.instance == instance) & (df.strategy == arm)]
            if group_all.empty or group_all.flat_energy_error.isna().all():
                continue
            for shots in sorted(group_all.shots.unique()):
                g = group_all[group_all.shots == shots]
                base = g.baseline_energy_error.abs().median()
                flat = g.flat_energy_error.abs().median()
                recov = g.recovered_energy_error.abs().median()

                line = (f"    {instance:<26} {arm:<10} {shots:>7} "
                        f"{base:>10.5f} {flat:>10.5f} {recov:>10.5f} ")
                if flat < EXACT and recov < EXACT:
                    # Both repaired arms have filled the sector. Enumeration
                    # took the error to exact on its own; there is nothing
                    # left for the prior to be credited with.
                    print(line + f"{'exact':>7} {'--':>7}")
                    continue
                # Decades, because the three span orders of magnitude and a
                # ratio of ratios is what "how much of the gain" means here.
                enum = np.log10(base / max(flat, EXACT))
                prior = np.log10(max(flat, EXACT) / max(recov, EXACT))
                print(line + f"{enum:>7.2f} {prior:>7.2f}")

    print("\n  'enum' and 'prior' are decades of energy error bought by having\n"
          "  more configurations and by knowing which ones, respectively. They\n"
          "  add to the total gain over plain postselection. 'exact' means both\n"
          "  repaired arms reached the full sector, where the prior cannot\n"
          "  matter because there is nothing left to select.")

    # Is the prior's contribution significant at all, arm by arm?
    print()
    for instance in sorted(df.instance.unique()):
        for arm in (DEVICE_ARM, NAIVE_ARM):
            g = df[(df.instance == instance) & (df.strategy == arm)].dropna(
                subset=["flat_energy_error", "recovered_energy_error"])
            if g.empty:
                continue
            n, flat, recov, p = _paired(
                g, "flat_energy_error", "recovered_energy_error")
            gain = g.prior_log_gain.dropna()
            print(f"  {instance:<26} {arm:<10} n={n:>3}  flat {flat:.5f} vs "
                  f"S-CORE {recov:.5f}  "
                  f"p={'n/a' if p is None else f'{p:.2e}'}  "
                  f"median prior gain {gain.median():.2f} decades")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path,
                        help="Output of sqd_recovery_study.py")
    parser.add_argument("--instances", type=str, nargs="*", default=None)
    args = parser.parse_args()

    df = load(args.csv)
    if args.instances:
        df = df[df.instance.isin(args.instances)]

    print(f"  {len(df)} runs, arms {sorted(df.strategy.unique())}, "
          f"budgets {sorted(df.shots.unique())}")

    step_device_energy(df)
    step_discards(df)
    step_classical_arms(df)
    step_separability(df)
    step_chemical_accuracy(df)
    step_saturation(df)
    step_ablation(df)
    print()


if __name__ == "__main__":
    main()
