#!/usr/bin/env python3
"""Plot SQD result JSONs: postselection survival, subspace sampling, accuracy, timing.

Consumes the ``sqd_*result.json`` files written by the motivational experiment
runner (``out/<batch>/<backend>/<instance>/sqd_ibm_result.json``) and produces a
small set of figures aimed at the question "why does so little survive
postselection, and what does that cost us?".
"""

import argparse
import json
import math
import sys

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- Chart chrome ---------------------------------------------------------
# Categorical slots 1-3, validated all-pairs (CVD dE 9.2, normal-vision 24.0)
# against the #fcfcfb surface. Three slots is the cap for scatter forms, so a
# fourth-and-beyond group folds into OTHER rather than growing the palette.

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
OTHER = "#898781"

# Marker shape doubles as secondary encoding, so identity never rests on hue
# alone (slot 3 sits below 3:1 contrast on the light surface).

MARKERS = ["o", "s", "^", "D"]

# Chemical accuracy, in Hartree

CHEMICAL_ACCURACY = 1.6e-3

# Floor applied to |energy error| so exact-to-machine-precision runs stay on a
# log axis instead of vanishing

ERROR_FLOOR = 1e-14


def _apply_style(ax, xlabel, ylabel, title=None):
    """Apply the shared recessive-chrome styling to an axis."""

    ax.set_facecolor(SURFACE)
    ax.set_xlabel(xlabel, color=SECONDARY, fontsize=9)
    ax.set_ylabel(ylabel, color=SECONDARY, fontsize=9)

    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)

    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)


def _series_style(groups: list[str]) -> dict[str, tuple[str, str]]:
    """Map each group name to a (color, marker) pair, folding the tail to Other."""

    style = {}

    for i, name in enumerate(groups):
        if i < len(SERIES):
            style[name] = (SERIES[i], MARKERS[i])
        else:
            style[name] = (OTHER, MARKERS[-1])

    return style


def _scatter_groups(ax, df, xcol, ycol, group_col, style):
    """Scatter df split by group_col, one styled series per group."""

    for name, sub in df.groupby(group_col, sort=False):
        color, marker = style[name]
        ax.scatter(sub[xcol], sub[ycol], label=name, color=color, marker=marker,
                   s=55, edgecolors=SURFACE, linewidths=0.9, zorder=3)


# Rough pixel extents of a 7pt label at 100 dpi, used for collision testing

LABEL_CHAR_W = 4.4
LABEL_H = 11.0


def _label_points(ax, df, xcol, ycol, n=3, by="num_qubits"):
    """Directly label the n largest points by `by` - selective, never every point.

    Candidates are taken in descending order of `by` and placed only if their
    estimated text box clears every label already down, so sibling instances
    stacked at the same coordinates resolve to a single readable label and long
    names do not run into their neighbours.
    """

    picks = (df.dropna(subset=[xcol, ycol])
               .sort_values(by, ascending=False)
               .drop_duplicates(subset=["instance"]))

    # Leave room on the right so a label on the extreme point stays inside

    ax.margins(x=0.16)

    # Transforms are only meaningful once the axis has been laid out

    ax.figure.canvas.draw()

    placed = []

    for _, row in picks.iterrows():
        if len(placed) >= n:
            break

        label = str(row["instance"])
        px, py = ax.transData.transform((row[xcol], row[ycol]))

        # The annotation is drawn at a (7, 4) point offset from the mark

        box = (px + 7, py + 4, px + 7 + LABEL_CHAR_W * len(label), py + 4 + LABEL_H)

        if any(box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3]
               for o in placed):
            continue

        ax.annotate(label, (row[xcol], row[ycol]),
                    textcoords="offset points", xytext=(7, 4),
                    fontsize=7, color=SECONDARY, zorder=4,
                    annotation_clip=True)

        placed.append(box)


def _legend(ax, ngroups):
    """Attach a legend whenever two or more series share the axis."""

    if ngroups >= 2:
        leg = ax.legend(frameon=False, fontsize=8, labelcolor=SECONDARY)
        for text in leg.get_texts():
            text.set_color(SECONDARY)


def find_results(paths: list[Path]) -> list[Path]:
    """Expand the given paths into a list of SQD result JSON files."""

    found = []

    for p in paths:
        if p.is_dir():
            found.extend(sorted(p.rglob("sqd_*result.json")))
        elif p.is_file():
            found.append(p)

    # Deduplicate while preserving order

    seen = set()
    unique = []

    for f in found:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(f)

    return unique


def load_results(paths: list[Path]) -> pd.DataFrame:
    """Flatten SQD result JSONs into one row per run.

    Only runs that carry postselection statistics are kept - older result files
    predate that block and have nothing to say about survival.
    """

    rows = []
    skipped = 0

    for path in paths:
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: could not read {path}: {exc}", file=sys.stderr)
            continue

        eigen = data.get("eigen") or {}

        # Postselection lived under `eigen` before it was promoted to top level

        post = data.get("postselection") or eigen.get("postselection")

        if not post:
            skipped += 1
            continue

        chem = data.get("chemistry") or {}
        ansatz = data.get("ansatz") or {}
        ref = data.get("reference") or {}
        times = data.get("execution_time_milestones") or {}
        state = data.get("state") or {}

        # out/<batch>/<backend>/<instance>/sqd_ibm_result.json

        parents = path.resolve().parents
        backend = parents[1].name if len(parents) > 1 else "unknown"
        batch = parents[2].name if len(parents) > 2 else "unknown"

        n_orb = chem.get("num_spatial_orbitals")
        n_alpha = post.get("num_alpha", chem.get("num_alpha"))
        n_beta = post.get("num_beta", chem.get("num_beta"))

        # Probability that a uniformly random bitstring lands in the correct
        # particle sector - the survival fraction of a fully depolarized circuit

        if n_orb and n_alpha is not None and n_beta is not None:
            depol = (math.comb(n_orb, n_alpha) * math.comb(n_orb, n_beta)
                     / 2 ** (2 * n_orb))
        else:
            depol = float("nan")

        kept = post.get("kept")
        unique_kept = post.get("unique_kept")

        rows.append({
            "path": str(path),
            "batch": batch,
            "backend": backend,
            "instance": data.get("instance", path.parent.name),
            "family": chem.get("family"),
            "num_qubits": data.get("num_qubits"),
            "num_spatial_orbitals": n_orb,
            "num_alpha": n_alpha,
            "num_beta": n_beta,
            "shots": post.get("shots", data.get("shots")),
            "kept": kept,
            "unique_kept": unique_kept,
            "survival_fraction": post.get("survival_fraction"),
            "depolarized_survival": depol,
            # Fraction of surviving shots that are distinct configurations. Near
            # 1.0 means every shot brought a new configuration, i.e. the
            # subspace is being sampled far below saturation.
            "unique_ratio": (unique_kept / kept) if kept else float("nan"),
            "subspace_dimension": eigen.get("subspace_dimension"),
            "sector_dimension": ref.get("sector_dimension",
                                        chem.get("sector_dimension")),
            "sqd_energy": data.get("sqd_energy"),
            "reference_energy": data.get("reference_energy"),
            "energy_error": data.get("energy_error"),
            "abs_energy_error": abs(data.get("energy_error") or 0.0),
            "below_reference": data.get("below_reference"),
            "state_support": state.get("support"),
            "ansatz_type": ansatz.get("type"),
            "two_qubit_gates": ansatz.get("two_qubit_gates"),
            "depth_compiled": ansatz.get("depth_compiled"),
            "n_reps": ansatz.get("n_reps"),
            "quantum_time_s": times.get("quantum_execution_time"),
            "diagonalization_time_s": times.get("diagonalization_time"),
            "total_time_s": times.get("total"),
        })

    if skipped:
        print(f"Skipped {skipped} result(s) with no postselection block.")

    df = pd.DataFrame(rows)

    if not df.empty:
        # Coverage of the full particle sector actually reached by the samples

        df["subspace_coverage"] = df["subspace_dimension"] / df["sector_dimension"]
        df["plot_error"] = df["abs_energy_error"].clip(lower=ERROR_FLOOR)

        # Survival with the sector combinatorics divided out: 1.0 means the
        # shots survive no more often than uniformly random bitstrings would

        df["survival_ratio"] = df["survival_fraction"] / df["depolarized_survival"]

    return df


def fit_survival_decay(df: pd.DataFrame) -> tuple[float, float, float] | None:
    """Fit survival ~ exp(-eps * n_2q) and return (eps, intercept, r_squared)."""

    sub = df.dropna(subset=["two_qubit_gates", "survival_fraction"])
    sub = sub[(sub["survival_fraction"] > 0) & (sub["two_qubit_gates"] > 0)]

    if len(sub) < 3:
        return None

    x = sub["two_qubit_gates"].to_numpy(dtype=float)
    y = np.log(sub["survival_fraction"].to_numpy(dtype=float))

    slope, intercept = np.polyfit(x, y, 1)

    residual = y - (slope * x + intercept)
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return -slope, intercept, r_squared


def plot_survival(df: pd.DataFrame, group_col: str, style: dict, out_dir: Path | None):
    """Survival fraction against problem size, and against the random-sampler floor."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURFACE)

    # Panel A: survival vs qubit count. The floor is drawn per run rather than
    # as a connected line - systems at the same qubit count have different
    # fillings, so joining them would invent a trend that isn't there.

    _scatter_groups(ax1, df, "num_qubits", "survival_fraction", group_col, style)

    floor = df.dropna(subset=["depolarized_survival"])
    has_floor = not floor.empty

    if has_floor:
        ax1.scatter(floor["num_qubits"], floor["depolarized_survival"],
                    color=MUTED, marker="x", s=30, linewidths=1.1, zorder=2,
                    label="Fully depolarized floor")

    ax1.set_yscale("log")
    _apply_style(ax1, "Qubits", "Surviving shot fraction",
                 "Postselection survival shrinks with problem size")
    _label_points(ax1, df, "num_qubits", "survival_fraction")
    _legend(ax1, df[group_col].nunique() + (1 if has_floor else 0))

    # Panel B: survival normalised by that floor. Dividing out the sector
    # combinatorics leaves only the part attributable to the circuit, so 1.0
    # means the sampled distribution is no better than uniformly random.

    ratio = df.dropna(subset=["survival_ratio", "two_qubit_gates"])

    if not ratio.empty:
        _scatter_groups(ax2, ratio, "two_qubit_gates", "survival_ratio",
                        group_col, style)
        ax2.axhline(1.0, color=MUTED, linewidth=1.8, linestyle="--", zorder=2,
                    label="No better than uniform random")
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        _apply_style(ax2, "Two-qubit gates (compiled)",
                     "Survival / depolarized floor",
                     "Survival relative to a random sampler")
        _label_points(ax2, ratio, "two_qubit_gates", "survival_ratio")
        _legend(ax2, ratio[group_col].nunique() + 1)
    else:
        _apply_style(ax2, "Two-qubit gates (compiled)",
                     "Survival / depolarized floor",
                     "No filling information recorded")

    _finish(fig, out_dir, "sqd_survival.png")


def plot_sampling(df: pd.DataFrame, group_col: str, style: dict, out_dir: Path | None):
    """How much distinct configuration space the surviving shots actually buy."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURFACE)

    # Panel A: unique configurations vs surviving shots. Points hugging the
    # diagonal are undersampled - every shot is still a new configuration.

    _scatter_groups(ax1, df, "kept", "unique_kept", group_col, style)

    lo = max(1, df["kept"].min())
    hi = df["kept"].max()
    diag = np.array([lo, hi], dtype=float)
    ax1.plot(diag, diag, color=MUTED, linewidth=1.8, linestyle="--", zorder=2,
             label="All shots distinct")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    _apply_style(ax1, "Surviving shots", "Distinct configurations",
                 "Distinct configurations per surviving shot")
    _label_points(ax1, df, "kept", "unique_kept")
    _legend(ax1, df[group_col].nunique() + 1)

    # Panel B: fraction of the particle sector the subspace actually covers

    cov = df.dropna(subset=["subspace_coverage"])

    if not cov.empty:
        _scatter_groups(ax2, cov, "num_qubits", "subspace_coverage", group_col, style)
        ax2.set_yscale("log")
        _apply_style(ax2, "Qubits", "Subspace / particle sector dimension",
                     "Fraction of the sector the subspace spans")
        _label_points(ax2, cov, "num_qubits", "subspace_coverage")
        _legend(ax2, cov[group_col].nunique())
    else:
        _apply_style(ax2, "Qubits", "Subspace / particle sector dimension",
                     "No subspace dimension recorded")

    _finish(fig, out_dir, "sqd_sampling.png")


def plot_accuracy(df: pd.DataFrame, group_col: str, style: dict, out_dir: Path | None):
    """Energy error against problem size and against survival."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURFACE)

    for ax, xcol, xlabel, title in (
        (ax1, "num_qubits", "Qubits", "Energy error vs problem size"),
        (ax2, "survival_fraction", "Surviving shot fraction",
         "Energy error vs survival"),
    ):
        _scatter_groups(ax, df, xcol, "plot_error", group_col, style)
        ax.axhline(CHEMICAL_ACCURACY, color=MUTED, linewidth=1.8, linestyle="--",
                   zorder=2, label="Chemical accuracy (1.6 mHa)")
        ax.set_yscale("log")
        _apply_style(ax, xlabel, "|E_SQD - E_ref| (Hartree)", title)
        _legend(ax, df[group_col].nunique() + 1)

    ax2.set_xscale("log")
    _label_points(ax1, df, "num_qubits", "plot_error")

    _finish(fig, out_dir, "sqd_accuracy.png")


def plot_timing(df: pd.DataFrame, group_col: str, style: dict, out_dir: Path | None):
    """Where the wall clock goes, and what drives the classical half of it."""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURFACE)

    # Panel A: the two halves of the wall clock against problem size. Both are
    # seconds, so they share one axis; there are far too many runs for a
    # per-run bar chart to stay legible.

    timed = df.dropna(subset=["quantum_time_s", "diagonalization_time_s"])

    if not timed.empty:
        for i, (col, label) in enumerate((
            ("quantum_time_s", "Quantum execution"),
            ("diagonalization_time_s", "Diagonalization"),
        )):
            ax1.scatter(timed["num_qubits"], timed[col], label=label,
                        color=SERIES[i], marker=MARKERS[i], s=55,
                        edgecolors=SURFACE, linewidths=0.9, zorder=3)

        ax1.set_yscale("log")
        _apply_style(ax1, "Qubits", "Time (s)",
                     "Quantum vs classical time per run")
        _legend(ax1, 2)

    # Panel B: diagonalization cost against the subspace it has to diagonalize

    diag = df.dropna(subset=["subspace_dimension", "diagonalization_time_s"])
    diag = diag[diag["subspace_dimension"] > 0]

    if not diag.empty:
        _scatter_groups(ax2, diag, "subspace_dimension", "diagonalization_time_s",
                        group_col, style)
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        _apply_style(ax2, "Subspace dimension", "Diagonalization time (s)",
                     "Diagonalization cost vs subspace size")
        _label_points(ax2, diag, "subspace_dimension", "diagonalization_time_s")
        _legend(ax2, diag[group_col].nunique())
    else:
        _apply_style(ax2, "Subspace dimension", "Diagonalization time (s)",
                     "No subspace dimension recorded")

    _finish(fig, out_dir, "sqd_timing.png")


def _finish(fig, out_dir: Path | None, name: str):
    """Save the figure if an output directory was given, otherwise show it."""

    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()

    if out_dir:
        out_path = out_dir / name
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)
        print(f"Saved {out_path}")


def report_stats(df: pd.DataFrame, out_dir: Path | None):
    """Print a summary of the postselection behaviour across the loaded runs."""

    lines = [f"-== SQD summary over {len(df)} run(s) ==--"]
    lines.append(f"Batches:  {', '.join(sorted(df['batch'].unique()))}")
    lines.append(f"Backends: {', '.join(sorted(df['backend'].unique()))}")
    lines.append("")

    surv = df["survival_fraction"]
    lines.append(f"Survival fraction: min {surv.min():.4f}  "
                 f"median {surv.median():.4f}  max {surv.max():.4f}")

    worst = df.loc[surv.idxmin()]
    lines.append(f"  Worst: {worst['instance']} on {worst['backend']} "
                 f"({worst['num_qubits']}q) kept {worst['kept']}/{worst['shots']}")

    # Survival relative to the depolarized floor tells us how much of the
    # sampled distribution is still structured rather than noise

    ratio = df["survival_ratio"].dropna()
    lines.append(f"Survival / depolarized floor: min {ratio.min():.1f}x  "
                 f"median {ratio.median():.1f}x  max {ratio.max():.1f}x")

    at_floor = (ratio < 2.0).sum()
    lines.append(f"  Within 2x of the random-sampler floor: "
                 f"{at_floor}/{len(ratio)} run(s)")

    lines.append("")
    lines.append(f"Distinct-configuration ratio (unique/kept): "
                 f"min {df['unique_ratio'].min():.3f}  "
                 f"median {df['unique_ratio'].median():.3f}  "
                 f"max {df['unique_ratio'].max():.3f}")

    saturated = df[df["unique_ratio"] > 0.9]
    if not saturated.empty:
        names = ", ".join(sorted(saturated["instance"].unique()))
        lines.append(f"  Undersampled (>90% of surviving shots distinct): {names}")

    fit = fit_survival_decay(df)
    if fit:
        eps, _, r2 = fit
        lines.append("")
        lines.append(f"Log-linear trend vs two-qubit gate count: "
                     f"exp(-{eps:.3e} * n_2q), R² = {r2:.3f}")

        # Only a tight fit would license reading the slope as a per-gate error
        # rate; below that it is a descriptive trend and nothing more

        if r2 < 0.7:
            lines.append("  Weak fit - gate count alone does not explain survival; "
                         "compare against the depolarized floor above instead.")

    lines.append("")
    lines.append(f"Energy error: median {df['abs_energy_error'].median():.3e} Ha")
    within = (df["abs_energy_error"] < CHEMICAL_ACCURACY).sum()
    lines.append(f"  Within chemical accuracy: {within}/{len(df)}")

    stats_str = "\n".join(lines) + "\n"
    print(stats_str)

    if out_dir:
        out_path = out_dir / "sqd_stats.txt"
        out_path.write_text(stats_str)
        print(f"Saved stats to {out_path}")

        csv_path = out_dir / "sqd_summary.csv"
        df.to_csv(csv_path, index=False)
        print(f"Saved table to {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot SQD energy and postselection information.")
    parser.add_argument("paths", nargs="+", type=Path,
                        help="Result JSON files, or directories to scan for them.")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="Save each figure as a PNG in this directory.")
    parser.add_argument("-g", "--group-by", default="backend",
                        choices=["backend", "batch", "ansatz_type", "family"],
                        help="Column used to colour the series (default: backend).")
    parser.add_argument("--backend", action="append", default=None,
                        help="Only include these backends (repeatable).")
    parser.add_argument("--batch", action="append", default=None,
                        help="Only include these batch directories (repeatable).")
    parser.add_argument("--latest", action="store_true",
                        help="Keep only the newest batch per backend/instance pair.")
    args = parser.parse_args()

    for p in args.paths:
        if not p.exists():
            print(f"Error: {p} not found", file=sys.stderr)
            sys.exit(1)

    files = find_results(args.paths)

    if not files:
        print("Error: no sqd_*result.json files found", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(files)} result file(s).")

    df = load_results(files)

    if df.empty:
        print("Error: no runs with postselection data to plot", file=sys.stderr)
        sys.exit(1)

    if args.backend:
        df = df[df["backend"].isin(args.backend)]

    if args.batch:
        df = df[df["batch"].isin(args.batch)]

    if args.latest:
        # Batch directories are timestamped, so lexical order is chronological

        df = df.sort_values("batch").drop_duplicates(
            subset=["backend", "instance"], keep="last")

    if df.empty:
        print("Error: filters removed every run", file=sys.stderr)
        sys.exit(1)

    df = df.sort_values(["num_qubits", "instance"]).reset_index(drop=True)

    group_col = args.group_by
    groups = list(df[group_col].dropna().unique())

    if len(groups) > len(SERIES):
        print(f"Warning: {len(groups)} '{group_col}' values exceed the "
              f"{len(SERIES)}-series scatter cap; the tail shares one colour. "
              f"Consider filtering or --group-by.", file=sys.stderr)

    style = _series_style(groups)

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_survival(df, group_col, style, args.output_dir)
    plot_sampling(df, group_col, style, args.output_dir)
    plot_accuracy(df, group_col, style, args.output_dir)
    plot_timing(df, group_col, style, args.output_dir)

    if not args.output_dir:
        plt.show()

    report_stats(df, args.output_dir)


if __name__ == "__main__":
    main()
