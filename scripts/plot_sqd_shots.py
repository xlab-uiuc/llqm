#!/usr/bin/env python3
"""Plot an SQD shot-budget sweep: what more sampling actually buys.

Consumes the batches written by ``scripts/experiments/sqd_shot_sweep.sh`` (i.e.
``sqd_layout_exp.py`` run once per budget) and answers two different questions
with two kinds of figure:

  * **Across budgets** - ``sqd_shots_sweep.png`` puts the shot count on the x
    axis and tracks three quantities up it: the survival *fraction*, the
    surviving *count*, and the energy error. They behave differently on
    purpose. Survival fraction is a per-shot probability and should be flat in
    the budget - it is a property of the circuit and the qubits, not of how
    many times you run them, so a trend there means something is wrong (or
    that the noise is drifting). The kept count rises linearly and is what
    actually grows the subspace. The energy error falls with the count and
    then stops dead the moment the samples span the whole sector, because from
    there the diagonalization is exact and more shots buy nothing.

  * **Within one budget** - ``per_shot/sqd_shot_<N>shots.png``, one figure per
    configuration, showing that budget's runs by qubit patch. This is the
    layout comparison at a fixed sampling budget, with every repeat drawn.

Saturation is marked, not left to be inferred: the smallest budget whose
samples span the full electron-number sector is drawn as a rule on the energy
row, and everything to the right of it is exact by construction rather than
evidence about the layout.

Examples
--------
    python scripts/plot_sqd_shots.py out -o figures/
    python scripts/plot_sqd_shots.py out --instance h6_r1.00_n12 -o figures/
"""

import argparse
import sys

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator

# The loader, palette and chrome are shared with plot_sqd_layout so the two
# scripts' figures are the same figures, and a schema change lands in one file.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_sqd_layout import (   # noqa: E402
    AXIS, CHEMICAL_ACCURACY, INK, MARKERS, MUTED, SATURATION_THRESHOLD,
    SECONDARY, SERIES, SURFACE,
    _apply_style, _dot_series, _finish, _group_values, _log_scale_warranted,
    _series_style, find_results, load_results,
)

# The runs record their layout arms as "worst" and "best"; the figures call
# them "bad" and "good". Renamed once, on the strategy categorical itself, so
# the legend, the per-budget x ticks and the stats table all agree.

STRATEGY_LABELS = {"worst": "bad", "best": "good"}

# Fixed colours for the three arms, so a strategy is the same colour in every
# figure of every sweep. Slots are the validated categorical palette; the
# assignment is semantic (the arm we expect to be bad wears the warm hue) and
# marker shape carries the same identity for anyone who cannot use the hue.

# The two reference arms take the last two slots, and both are drawn dashed by
# the caller: neither is a device, and a reader scanning the figure should be
# able to tell the two bounds from the three measurements without reading the
# legend. "uniform" is the floor, "ideal" the ceiling.

STRATEGY_STYLE = {
    "default": (SERIES[0], MARKERS[0]),
    "bad": (SERIES[1], MARKERS[1]),
    "good": (SERIES[2], MARKERS[2]),
    "uniform": (SERIES[3], MARKERS[3]),
    "ideal": (SERIES[4], MARKERS[4]),
    "uniform-sector": (SERIES[5], MARKERS[5]),
}

# Arms that ran no device. Drawn dashed, and excluded from any statistic that
# describes hardware.

REFERENCE_ARMS = ("uniform", "uniform-sector", "ideal")

# The three quantities the sweep is about, in the order they explain each
# other: a rate, the count that rate produces, and what the count buys.
# (column, axis label, panel title, "log" | "linear" | "auto")

SWEEP_METRICS = [
    ("survival_fraction", "surviving shots",
     "Survival fraction", "linear"),
    ("kept", "configurations kept",
     "Surviving shots", "auto"),
    ("plot_error", "|energy error|  (Ha)",
     "Energy error", "log"),
]


def relabel_strategies(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the layout arms to their figure labels, keeping the ordering.

    ``rename_categories`` rather than a plain replace: the column is an ordered
    categorical (worst -> default -> best), and renaming in place keeps that
    order, so the axes still read bad -> default -> good.
    """

    present = {k: v for k, v in STRATEGY_LABELS.items()
               if k in df["strategy"].cat.categories}

    if present:
        df = df.assign(strategy=df["strategy"].cat.rename_categories(present))

    return df


def strategy_style(strategies: list[str]) -> dict[str, tuple[str, str]]:
    """Colour/marker per layout strategy, with a fallback for unknown names."""

    style = dict(STRATEGY_STYLE)
    unknown = [s for s in strategies if s not in style]

    if unknown:
        style.update(_series_style(unknown))

    return {s: style[s] for s in strategies}


def _shot_axis(ax, shots: list[int]):
    """Log x axis ticked at the budgets that were actually run.

    A sweep is a handful of specific budgets, not a continuum, so the ticks are
    those budgets. Log spacing keeps 100 and 3000 both legible.
    """

    ax.set_xscale("log")
    ax.set_xticks(shots)
    ax.set_xticklabels([str(s) for s in shots], fontsize=7)
    ax.minorticks_off()

    span = max(shots) / min(shots) if len(shots) > 1 and min(shots) else 1
    pad = span ** 0.06
    ax.set_xlim(min(shots) / pad, max(shots) * pad)


def _saturation_shots(sub: pd.DataFrame) -> int | None:
    """Smallest budget in ``sub`` whose runs all span the full sector."""

    coverage = (sub.dropna(subset=["subspace_coverage"])
                   .groupby("shots")["subspace_coverage"].min())
    spanned = coverage[coverage >= SATURATION_THRESHOLD]

    return int(spanned.index.min()) if not spanned.empty else None


def plot_sweep(df: pd.DataFrame, out_dir: Path | None):
    """Grid of metric x instance, tracing each layout strategy across budgets."""

    instances = sorted(df["instance"].unique())
    strategies = [s for s in df["strategy"].cat.categories if s in set(df["strategy"])]
    style = strategy_style(list(strategies))
    shots = sorted(df["shots"].dropna().unique().astype(int))

    nrows, ncols = len(SWEEP_METRICS), len(instances)

    # A lone column would otherwise come out as a tall ribbon; give it the
    # width a single panel wants.
    panel_w = 6.4 if ncols == 1 else 4.6
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(panel_w * ncols, 3.1 * nrows),
        squeeze=False, sharex=True,
    )

    for col, instance in enumerate(instances):
        panel = df[df["instance"] == instance]
        saturation = _saturation_shots(panel)

        for row, (metric, ylabel, title, scale) in enumerate(SWEEP_METRICS):
            ax = axes[row][col]

            for strategy in strategies:
                cell = panel[panel["strategy"] == strategy].dropna(subset=[metric])
                if cell.empty:
                    continue

                color, marker = style[strategy]

                # Dashed for the arms that ran no device, so the two bounds are
                # distinguishable from the three measurements without reading
                # the legend - and so identity never rests on hue alone, which
                # the palette check requires of the low-contrast slots.
                linestyle = "--" if strategy in REFERENCE_ARMS else "-"

                # Median across repeats on the log metrics, mean on the rate.
                agg = "median" if scale == "log" else "mean"
                curve = (cell.groupby("shots")[metric].agg(agg)
                             .sort_index())
                spread = cell.groupby("shots")[metric].agg(["min", "max"]).sort_index()

                # Every repeat, faintly, so the reader can see how much of a
                # difference between two curves is real.
                ax.scatter(cell["shots"], cell[metric], s=14, color=color,
                           alpha=0.45, linewidths=0, zorder=2)
                ax.fill_between(spread.index, spread["min"], spread["max"],
                                color=color, alpha=0.12, linewidth=0, zorder=1)
                ax.plot(curve.index, curve.values, color=color, linewidth=2,
                        linestyle=linestyle,
                        marker=marker, markersize=7, markeredgecolor=SURFACE,
                        markeredgewidth=0.9, label=strategy, zorder=3)

            if scale == "log" or (scale == "auto" and _log_scale_warranted(panel[metric])):
                ax.set_yscale("log")

                # Tick density has to follow the span. A sweep that covers
                # barely a decade needs sub-decade ticks or the axis ends up
                # with two labels on it; an energy error running from 1e-12 to
                # 1e-2 needs decades only, and asking for sub-decade ticks
                # there overruns the tick budget and yields *no* labels at all.
                positive = panel[metric].dropna()
                positive = positive[positive > 0]
                decades = (np.log10(positive.max() / positive.min())
                           if len(positive) > 1 else 0.0)
                ax.yaxis.set_major_locator(LogLocator(
                    base=10,
                    subs=(1.0, 2.0, 5.0) if decades < 2.5 else (1.0,),
                    numticks=10,
                ))
            else:
                ax.yaxis.set_major_locator(plt.MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))

            if metric == "survival_fraction":
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
                ax.set_ylim(bottom=0)

            if metric == "plot_error":
                ax.axhline(CHEMICAL_ACCURACY, color=MUTED, linewidth=1,
                           linestyle="--", zorder=1)
                ax.annotate("chemical accuracy", (0.99, CHEMICAL_ACCURACY),
                            xycoords=("axes fraction", "data"),
                            textcoords="offset points", xytext=(0, 3),
                            ha="right", fontsize=7, color=MUTED)

                # Past this budget the samples span the whole sector: the
                # energy is exact by construction and no longer a measurement
                # of anything the sweep varies.
                if saturation is not None:
                    ax.axvline(saturation, color=AXIS, linewidth=1,
                               linestyle=":", zorder=1)
                    # Low in the panel, where the chemical-accuracy rule and
                    # its label are not.
                    ax.annotate(f"sector spanned\nat {saturation} shots",
                                (saturation, 0.02), xycoords=("data", "axes fraction"),
                                textcoords="offset points", xytext=(4, 0),
                                va="bottom", fontsize=7, color=MUTED)

            # With several programs side by side the column belongs to the
            # program and the row to the metric, so the long "what this row
            # means" title only fits - and is only needed - in the single
            # program case. Elsewhere the y label names the metric.
            if ncols > 1:
                panel_title = instance if row == 0 else None
            else:
                panel_title = title

            _apply_style(ax, "shots" if row == nrows - 1 else "",
                         ylabel if col == 0 else "", panel_title)

            _shot_axis(ax, shots)

    handles = [
        plt.Line2D([], [], color=style[s][0], marker=style[s][1], linewidth=2,
                   linestyle="--" if s in REFERENCE_ARMS else "-",
                   markersize=7, markeredgecolor=SURFACE, markeredgewidth=0.9,
                   label=f"{s} (no device)" if s in REFERENCE_ARMS else s)
        for s in strategies
    ]
    if len(handles) >= 2:
        leg = fig.legend(handles=handles, frameon=False, fontsize=8,
                         loc="lower center", ncols=min(4, len(handles)),
                         bbox_to_anchor=(0.5, 0.005))
        for text in leg.get_texts():
            text.set_color(SECONDARY)
        bottom = 0.05
    else:
        bottom = 0.0

    fig.suptitle("SQD shot-budget sweep", color=INK, fontsize=12,
                 x=0.01, ha="left")

    _finish(fig, out_dir, "sqd_shots_sweep.png", bottom=bottom)


def plot_per_shot(df: pd.DataFrame, out_dir: Path | None, group: str = "instance"):
    """One figure per shot budget: that configuration's runs, by qubit patch."""

    strategies = [s for s in df["strategy"].cat.categories if s in set(df["strategy"])]
    groups = _group_values(df, group)
    style = _series_style(groups)

    written = []

    for shots in sorted(df["shots"].dropna().unique().astype(int)):
        sub = df[df["shots"] == shots]

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))

        _dot_series(axes[0], sub, "survival_fraction", group, style, strategies)
        axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        axes[0].yaxis.set_major_locator(plt.MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
        axes[0].set_ylim(bottom=0)
        _apply_style(axes[0], "qubit patch", "surviving shots",
                     "Survival by patch")

        energy = sub.dropna(subset=["plot_error"])
        if not energy.empty:
            _dot_series(axes[1], energy, "plot_error", group, style, strategies,
                        hollow=True, estimator="median")
            axes[1].set_yscale("log")
            # Room around the marks: without it a cell whose runs are all at
            # the error floor draws them on top of the bottom spine.
            axes[1].set_ylim(energy["plot_error"].min() / 12,
                             max(energy["plot_error"].max(), CHEMICAL_ACCURACY) * 8)
            axes[1].axhline(CHEMICAL_ACCURACY, color=MUTED, linewidth=1,
                            linestyle="--", zorder=1)
            axes[1].annotate("chemical accuracy",
                             (0.5 if len(strategies) > 1 else 0, CHEMICAL_ACCURACY),
                             textcoords="offset points", xytext=(0, 4),
                             ha="center", fontsize=7, color=MUTED, zorder=5,
                             bbox=dict(boxstyle="round,pad=0.15", facecolor=SURFACE,
                                       edgecolor="none", alpha=0.85))
        _apply_style(axes[1], "qubit patch", "|energy error|  (Ha)",
                     "Energy error by patch")

        handles = [
            plt.Line2D([], [], color=style[g][0], marker=style[g][1],
                       linestyle="none", markersize=8, markeredgecolor=SURFACE,
                       markeredgewidth=0.9, label=g)
            for g in _group_values(sub, group)
        ]
        # A run whose samples spanned the sector has an exact energy; the
        # hollow marker says so here exactly as it does in plot_sqd_layout.
        if sub["saturated"].any():
            handles.append(
                plt.Line2D([], [], color=SECONDARY, marker="o", linestyle="none",
                           markersize=8, markerfacecolor=SURFACE,
                           markeredgewidth=1.6,
                           label="full sector spanned (exact by construction)")
            )

        bottom = 0.0
        if len(handles) >= 2:
            leg = fig.legend(handles=handles, frameon=False, fontsize=8,
                             loc="lower center", ncols=min(3, len(handles)),
                             bbox_to_anchor=(0.5, 0.005))
            for text in leg.get_texts():
                text.set_color(SECONDARY)
            bottom = 0.10

        kept = int(sub["kept"].sum()) if sub["kept"].notna().any() else 0
        fig.suptitle(f"{shots} shots - {len(sub)} run(s), {kept} configurations kept",
                     color=INK, fontsize=12, x=0.01, ha="left")

        target = (out_dir / "per_shot") if out_dir else None
        if target:
            target.mkdir(parents=True, exist_ok=True)

        _finish(fig, target, f"sqd_shot_{shots}shots.png", bottom=bottom)
        written.append(shots)

    return written


def report_stats(df: pd.DataFrame, out_dir: Path | None):
    """Per-budget table, plus where each instance stops learning from shots."""

    lines = [f"-== SQD shot sweep: {len(df)} run(s) ==--"]
    lines.append(f"Budgets:   {', '.join(str(s) for s in sorted(df['shots'].dropna().unique().astype(int)))}")
    lines.append(f"Backends:  {', '.join(sorted(df['backend'].unique()))}")
    lines.append(f"Programs:  {', '.join(sorted(df['instance'].unique()))}")
    lines.append("")

    table = (df.groupby(["instance", "shots", "strategy"], observed=True)
               .agg(runs=("survival_fraction", "size"),
                    survival=("survival_fraction", "mean"),
                    kept=("kept", "mean"),
                    unique_kept=("unique_kept", "mean"),
                    coverage=("subspace_coverage", "mean"),
                    energy_error=("abs_energy_error", "median"))
               .reset_index())

    lines.append(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    lines.append("")

    for instance in sorted(df["instance"].unique()):
        sub = df[df["instance"] == instance]
        saturation = _saturation_shots(sub)
        sector = sub["sector_dimension"].dropna()
        sector = int(sector.iloc[0]) if not sector.empty else None

        if saturation is None:
            lines.append(
                f"{instance}: never spanned the full sector"
                + (f" ({sector} determinants)" if sector else "")
                + " in this sweep - the energy is still responding to shots, "
                  "so the budget is the binding constraint."
            )
        else:
            lines.append(
                f"{instance}: spans the full sector"
                + (f" ({sector} determinants)" if sector else "")
                + f" from {saturation} shots. Beyond that the energy is exact by "
                  "construction and only survival still carries information."
            )

        # Survival is a per-shot rate and should not depend on the budget, so a
        # trend across budgets means the device moved between runs. But the
        # small budgets are *counting* a handful of survivors, and the spread
        # that binomial noise alone produces at 64 shots is enormous - judging
        # this against a fixed ratio would flag every sweep. Compare it against
        # the sampling error the budgets themselves imply instead.
        #
        # Reference arms are excluded rather than averaged in. The ideal arm
        # survives 100% by construction and the uniform arm survives at the
        # sector's mixed-state rate, so a mean over all arms is a mean over two
        # different quantities: with both present it reported "survival across
        # budgets: 52.98% to 53.23%" on a sweep whose device arms sat at 6%.
        # Drift is a statement about the device, so only device arms count.
        device = sub[~sub["strategy"].isin(REFERENCE_ARMS)]
        by_shots = device.groupby("shots")["survival_fraction"].mean().dropna()

        if len(by_shots) > 1:
            spread = by_shots.max() - by_shots.min()
            noise = float(np.mean([
                np.sqrt(max(p * (1 - p), 0.0) / n)
                for n, p in by_shots.items() if n
            ]))
            lines.append(
                f"  survival across budgets: {by_shots.min():.2%} to "
                f"{by_shots.max():.2%} (spread {spread:.1%}, binomial noise "
                f"+/-{noise:.1%})"
            )
            if spread > 3 * noise:
                lines.append(
                    "    ^ more than 3x the sampling error: the rate is moving "
                    "with the budget, which it should not. Check for "
                    "calibration drift between runs."
                )

    stats_str = "\n".join(lines) + "\n"
    print(stats_str)

    if out_dir:
        (out_dir / "sqd_shots_stats.txt").write_text(stats_str)
        table.to_csv(out_dir / "sqd_shots_means.csv", index=False)
        df.to_csv(out_dir / "sqd_shots_runs.csv", index=False)
        print(f"Saved stats and tables to {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot an SQD shot-budget sweep.")
    parser.add_argument("paths", nargs="+", type=Path,
                        help="Result JSON files, or directories to scan for them.")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="Save the figures as PNGs in this directory.")
    parser.add_argument("-g", "--group-by", default="instance",
                        choices=["instance", "backend", "optimization_level", "batch"],
                        help="Series colouring for the per-budget figures "
                             "(default: instance). The sweep figure always "
                             "colours by layout strategy.")
    parser.add_argument("--backend", action="append", default=None,
                        help="Only include these backends (repeatable).")
    parser.add_argument("--instance", action="append", default=None,
                        help="Only include these programs (repeatable).")
    parser.add_argument("--no-per-shot", action="store_true",
                        help="Skip the one-figure-per-budget set.")
    parser.add_argument("--include-failed", action="store_true",
                        help="Keep runs where every shot leaked out of the sector.")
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
        print("Error: no layout-experiment runs to plot. These figures need "
              "results from scripts/experiments/sqd_layout_exp.py.",
              file=sys.stderr)
        sys.exit(1)

    if args.backend:
        df = df[df["backend"].isin(args.backend)]

    if args.instance:
        df = df[df["instance"].isin(args.instance)]

    if not args.include_failed:
        df = df[df["status"] == "ok"]

    df = df[df["shots"].notna()]
    df = relabel_strategies(df)

    if df.empty:
        print("Error: every run was filtered out", file=sys.stderr)
        sys.exit(1)

    budgets = sorted(df["shots"].dropna().unique().astype(int))
    print(f"Budgets: {', '.join(str(b) for b in budgets)}")

    if len(budgets) < 2:
        # Not fatal - the per-budget figures are still meaningful - but the
        # sweep figure is a single point per series, so say so.
        print("Warning: only one shot budget present; the sweep figure will "
              "have nothing to trace. Point this at a directory holding "
              "several budgets (see scripts/experiments/sqd_shot_sweep.sh).",
              file=sys.stderr)

    out_dir = args.output_dir
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    plot_sweep(df, out_dir)

    if not args.no_per_shot:
        written = plot_per_shot(df, out_dir, group=args.group_by)
        print(f"Wrote {len(written)} per-budget figure(s).")

    report_stats(df, out_dir)

    if not out_dir:
        plt.show()


if __name__ == "__main__":
    main()
