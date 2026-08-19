#!/usr/bin/env python3
"""Extract the figure data behind the "400 of 4096" SQD sweep report.

Writes two JSON files that the report page embeds directly. Nothing here does
any statistics the report does not show - ``sqd_null_tests.py`` is where the
claims are tested; this script only reshapes the sweep into plot geometry.

    python scripts/experiments/analysis/sqd_report_data.py \
        out/sweep_20260819_123222 -o out/report_data

``chart.json`` feeds figures 2, 4 and 8:

    survival        mean and sd of survival per (arm, budget)
    unique/coupon   distinct determinants against kept samples, plus the
                    parameter-free coupon-collector curve
    errpts          energy error against both subspace-quality measures
    table           the end-to-end sweep table

``chart2.json`` feeds figures 1, 3, 5, 6 and 7:

    spread          worst/best ratio per quantity, hardware inputs vs outcomes
    z               per-run deviation from the maximally mixed null
    presence        collection rate of each alpha string against its weight
    lorenz/heat     concentration of the reference ground state
    alpha           distinct alpha strings against kept samples
"""

import argparse
import json

from pathlib import Path

import numpy as np

from scipy import stats

from sweep_data import (alpha_marginals, as_bits, augment, load_summary,
                        mixed_baseline, reference_weights)

ARMS = ["best", "default", "worst"]


def build_primary(df, baseline):
    """Figure data for survival, coupon collection and the error scatter."""

    sector = int(df.sector_dimension.iloc[0])
    out = {"mixed_baseline": baseline}

    survival = {}

    for arm, sub in df.groupby("strategy"):
        grouped = sub.groupby("shots").survival_fraction.agg(["mean", "std"])
        survival[arm] = [
            {"shots": int(shots), "mean": round(row["mean"], 5),
             "sd": round(0.0 if np.isnan(row["std"]) else row["std"], 5)}
            for shots, row in grouped.iterrows()]

    out["survival"] = survival

    out["unique"] = [{"kept": int(r.kept), "uniq": int(r.unique_kept),
                      "strat": r.strategy, "shots": int(r.shots)}
                     for r in df.itertuples()]

    out["coupon"] = [{"k": int(k), "u": round(sector * (1 - (1 - 1 / sector) ** k), 2)}
                     for k in range(0, int(df.kept.max()) + 20, 4)]

    unsaturated = df[df.energy_error > 1e-9]
    out["errpts"] = [{"cov": round(r.subspace_coverage, 4),
                      "wgt": round(r.captured_weight, 5),
                      "err": round(r.energy_error, 6), "strat": r.strategy,
                      "shots": int(r.shots), "hf": bool(r.has_dominant)}
                     for r in unsaturated.itertuples()]

    out["head"] = {"n_runs": len(df), "tot_kept": int(df.kept.sum()),
                   "tot_shots": int(df.shots.sum()),
                   "pooled_surv": round(df.kept.sum() / df.shots.sum(), 5)}
    out["head"].update({arm: round(sub.survival_fraction.mean(), 5)
                        for arm, sub in df.groupby("strategy")})

    table = []

    for shots, sub in df.groupby("shots"):
        row = {"shots": int(shots)}

        for arm, group in sub.groupby("strategy"):
            row[arm] = {"surv": round(group.survival_fraction.mean(), 4),
                        "kept": round(group.kept.mean(), 1),
                        "dim": int(round(group.subspace_dimension.mean())),
                        "err": float(group.energy_error.mean()),
                        "exact": int((group.energy_error < 1e-9).sum())}

        table.append(row)

    out["table"] = table
    return out


def build_secondary(df, sweep_dir, baseline):
    """Figure data for the spread collapse, the null, importance and concentration."""

    weights, ref_alpha, ref_beta = reference_weights(sweep_dir, df)
    marginals = alpha_marginals(weights, ref_alpha)
    norb = int(df.num_qubits.iloc[0]) // 2
    n_strings = len(ref_alpha)
    out = {}

    # --- worst / best, hardware inputs against measured outcomes ---
    grouped = df.groupby("strategy")
    settled = df[df.shots >= 750].groupby("strategy")

    def ratio(column, frame=grouped):
        means = frame[column].mean()
        return float(means["worst"] / means["best"])

    out["spread"] = [
        {"k": "Requested patch: mean 2-qubit error",
         "v": ratio("mean_two_qubit_error"), "grp": "in"},
        {"k": "Requested patch: max readout error",
         "v": ratio("max_readout_error"), "grp": "in"},
        {"k": "Requested patch: mean readout error",
         "v": ratio("mean_readout_error"), "grp": "in"},
        {"k": "Realized (post-routing): max readout error",
         "v": ratio("realized_max_readout_error"), "grp": "in"},
        {"k": "Realized (post-routing): mean 2-qubit error",
         "v": ratio("realized_mean_two_qubit_error"), "grp": "in"},
        {"k": "Realized (post-routing): mean readout error",
         "v": ratio("realized_mean_readout_error"), "grp": "in"},
        {"k": "Survival fraction", "v": ratio("survival_fraction"), "grp": "out"},
        {"k": "Distinct determinants collected (≥750 shots)",
         "v": ratio("unique_kept", settled), "grp": "out"},
        {"k": "Energy error (≥750 shots)",
         "v": ratio("energy_error", settled), "grp": "out"},
    ]

    # --- per-run deviation from the maximally mixed null ---
    z = (df.kept - df.shots * baseline) / np.sqrt(df.shots * baseline * (1 - baseline))
    out["z"] = [{"z": round(float(v), 3), "strat": s, "shots": int(n)}
                for v, s, n in zip(z, df.strategy, df.shots)]
    out["zstat"] = {"mean": round(float(z.mean()), 3), "sd": round(float(z.std(ddof=1)), 3)}

    # --- collection rate against importance, on the runs where it is informative ---
    unsaturated = df[df.n_alpha < n_strings]
    presence = [{"s": as_bits(s, norb), "w": marginals[s],
                 "rate": round(float(np.mean(
                     [s not in row for row in unsaturated.missing_alpha])), 4)}
                for s in ref_alpha]
    out["presence"] = sorted(presence, key=lambda r: -r["w"])
    out["presence_uniform"] = round(float(np.mean(
        [1 - (1 - 1 / n_strings) ** (2 * k) for k in unsaturated.kept])), 4)
    rho = stats.spearmanr([p["w"] for p in out["presence"]],
                          [p["rate"] for p in out["presence"]])
    out["presence_rho"] = {"rho": round(float(rho.statistic), 3),
                           "p": round(float(rho.pvalue), 3)}

    # --- concentration of the reference ground state ---
    ranked = np.sort(weights.ravel())[::-1]
    cumulative = np.cumsum(ranked)
    sample = list(range(0, 20)) + list(range(20, len(ranked), 10)) + [len(ranked) - 1]
    out["lorenz"] = [{"n": int(i + 1), "c": round(float(cumulative[i]), 5)}
                     for i in sorted(set(sample))]
    out["conc"] = {"d1": round(float(cumulative[0]), 4),
                   "d2": round(float(cumulative[1]), 4),
                   "d10": round(float(cumulative[9]), 4),
                   "d50": round(float(cumulative[49]), 4)}
    out["heat"] = {"a": [as_bits(s, norb) for s in ref_alpha],
                   "b": [as_bits(s, norb) for s in ref_beta],
                   "w": [[round(float(weights[i, j]), 6) for j in range(len(ref_beta))]
                         for i in range(len(ref_alpha))]}

    # --- alpha-string collection against kept samples ---
    out["alpha"] = [{"kept": int(r.kept), "n": int(r.n_alpha), "strat": r.strategy,
                     "shots": int(r.shots)} for r in df.itertuples()]
    out["alpha_model"] = [
        {"k": int(k), "n": round(n_strings * (1 - (1 - 1 / n_strings) ** (2 * k)), 3)}
        for k in range(0, 122, 2)]

    draws = n_strings * sum(1 / i for i in range(1, n_strings + 1))
    out["alpha_thresh"] = {"draws": round(draws, 1), "kept": round(draws / 2, 1),
                           "shots": round(draws / 2 / baseline)}

    return out


def main():
    parser = argparse.ArgumentParser(
        description="Extract figure data for the SQD sweep report.")
    parser.add_argument("sweep_dir", type=Path,
                        help="Sweep directory written by sqd_shot_sweep.sh.")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("report_data"),
                        help="Where to write chart.json and chart2.json.")
    args = parser.parse_args()

    df = load_summary(args.sweep_dir)
    df = df[df.status == "ok"].reset_index(drop=True)
    df = augment(df, args.sweep_dir)

    baseline = mixed_baseline(df)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for name, payload in [("chart.json", build_primary(df, baseline)),
                          ("chart2.json", build_secondary(df, args.sweep_dir, baseline))]:
        path = args.output_dir / name
        path.write_text(json.dumps(payload, separators=(",", ":")))
        print(f"wrote {path}  ({path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
