#!/usr/bin/env python3
"""Plot the SQD qubit-mapping experiment: survival and energy error by layout.

Consumes the ``sqd_ibm_result.json`` files written by
``scripts/experiments/sqd_layout_exp.py``
(``out/<batch>/<backend>/<instance>_<strategy>/sqd_ibm_result.json``) and shows
what changes when the *same* circuit is moved between the best- and
worst-calibrated patches of a device.

The x axis is always the layout strategy, ordered worst -> default -> best, so
a mapping effect reads as a slope: rising left-to-right means the calibration
data is picking real qubits, flat means the mapping is not what is costing us.
Everything else - device, program, transpiler optimization level - is a
comparison dimension: one is drawn as coloured series and one as small
multiples, so several backends or optimization levels can be laid over the same
axis and compared directly.

Three things this deliberately does that ``plot_sqd.py`` does not:

  * Energy error is drawn only where it can carry a signal. A run whose samples
    spanned the whole electron-number sector is exact FCI by construction and
    returns the identical eigenvalue in every arm, so those points are drawn
    hollow rather than silently read as "the mapping makes no difference".
  * Both layout metrics from ``compute_layout_error_metrics`` are shown side
    by side - ESP (expected success probability, the product over every
    operation) and CWA (circuit-weighted average error, the mean per
    operation). They answer different questions: a long circuit on good qubits
    has a dreadful ESP and a fine CWA.
  * Survival is plotted against the *predicted* layout quality, which is the
    check on whether either score means anything at all. ``--quality-metric``
    chooses which one that axis uses.

Examples
--------
    # everything under out/, small multiples per program, series per backend
    python scripts/plot_sqd_layout.py out -o figures/

    # compare transpiler optimization levels across several batches
    python scripts/plot_sqd_layout.py out/2026* -g optimization_level -o figures/
"""

import argparse
import json
import sys
import warnings

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- Chart chrome ---------------------------------------------------------
# Shared with plot_sqd.py so figures from the two scripts sit side by side in
# the same document. Categorical slots 1-3, validated all-pairs (CVD dE 9.2,
# normal-vision 27.6) against the #fcfcfb surface. A fourth-and-beyond group
# folds into OTHER rather than growing the palette.

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Five categorical slots, all-pairs validated on SURFACE with the dataviz
# skill's validate_palette.js: lightness band, chroma floor, CVD separation
# (worst adjacent pair 9.1 protan) and normal-vision floor (19.6) all pass.
#
# Slot 4 was #f2c500 and did not pass: at L 0.839 it sat outside the lightness
# band entirely and reached only 1.6:1 against the surface, i.e. yellow on
# near-white, which is the exact case the check exists to catch. #eda100 is the
# same hue re-stepped to a passing lightness.

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]
OTHER = "#898781"

# Marker shape doubles as secondary encoding, so identity never rests on hue
# alone (slots 3, 4 and 5 sit below 3:1 contrast on the light surface, which
# the validator flags as requiring relief - here, shape plus a legend).

MARKERS = ["o", "s", "^", "D", "v", "P"]

# Chemical accuracy, in Hartree

CHEMICAL_ACCURACY = 1.6e-3

# Floor applied to |energy error| so exact-to-machine-precision runs stay on a
# log axis instead of vanishing

ERROR_FLOOR = 1e-14

# Layout strategies in quality order, so the x axis reads as an axis rather
# than as an alphabetical accident. Unknown names sort alphabetically *after*
# these, so a name missing here does not vanish - it lands at the right-hand
# end, which is why the earlier list of three put "uniform" past "best" and
# made the axis read as a scale it was not.
#
# Both naming conventions are carried: the arms have been called worst/best and
# bad/good in different sweeps, and a plot script that only knows one silently
# mis-sorts the other. The two reference arms bracket the hardware ones - the
# uniform floor at the left, the ideal ceiling at the right - so the axis reads
# floor, hardware in quality order, ceiling.

STRATEGY_ORDER = ["uniform", "uniform-sector", "worst", "bad", "default",
                  "good", "best", "ideal"]

# Coverage at or above this means the sampled subspace spanned the entire
# electron-number sector: the diagonalization is exact FCI and the energy is
# identical in every arm regardless of the layout.

SATURATION_THRESHOLD = 0.999

# Horizontal spread of the series within one strategy tick.

SERIES_OFFSET = 0.17

# Rough pixel extents of an 8pt label at 100 dpi, used for collision testing.

LABEL_CHAR_W = 5.0
LABEL_H = 12.0

# The layout metrics a run carries, and how to say them on an axis. The first
# two are ESP and CWA from compute_layout_error_metrics, both walking the
# transpiled circuit against the device calibration; the last two are the
# patch-level score from qem_profiler.utils.qubit_selection, which scores the
# chosen qubits with no circuit involved and is a different quantity.

METRIC_LABELS = {
    "circuit_esp": "expected success probability (ESP)",
    "circuit_weighted_avg_error": "circuit-weighted average error (CWA)",
    "patch_esp": "requested patch ESP",
    "realized_patch_esp": "executed patch ESP",
}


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


def _group_values(frame: pd.DataFrame, group: str) -> list[str]:
    """The series names, in a stable and human order.

    Numeric dimensions - optimization level, shot count - sort numerically, so
    a legend reads 0, 1, 3 rather than in whatever order the batches happened
    to be found on disk. Everything else sorts alphabetically.
    """

    values = set(frame[group].dropna().astype(str))

    try:
        return sorted(values, key=float)
    except ValueError:
        return sorted(values)


def _series_style(groups: list[str]) -> dict[str, tuple[str, str]]:
    """Map each group name to a (color, marker) pair, folding the tail to Other."""

    style = {}

    for i, name in enumerate(groups):
        if i < len(SERIES):
            style[name] = (SERIES[i], MARKERS[i])
        else:
            style[name] = (OTHER, MARKERS[-1])

    return style


# --- Loading --------------------------------------------------------------


def find_results(paths: list[Path]) -> list[Path]:
    """Expand the given paths into a list of SQD result JSON files."""

    found = []

    for p in paths:
        if p.is_dir():
            found.extend(sorted(p.rglob("sqd_*result.json")))
        elif p.is_file():
            found.append(p)

    seen = set()
    unique = []

    for f in found:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(f)

    return unique


_RUN_CONFIG_CACHE: dict[Path, dict] = {}


def run_config_for(path: Path) -> dict:
    """The batch's ``run_config.json``, found by walking up from a result file.

    Runs made before the per-row ``optimization_level`` field existed only
    record it in the batch config, so the settings that decide what the numbers
    mean are recovered from there when the result file does not carry them.
    """

    for parent in path.resolve().parents:
        if parent in _RUN_CONFIG_CACHE:
            return _RUN_CONFIG_CACHE[parent]

        candidate = parent / "run_config.json"
        if candidate.is_file():
            try:
                config = json.loads(candidate.read_text())
            except (OSError, json.JSONDecodeError):
                config = {}
            _RUN_CONFIG_CACHE[parent] = config
            return config

    return {}


def load_results(paths: list[Path]) -> pd.DataFrame:
    """Flatten the layout-experiment result JSONs into one row per run.

    Results without a ``layout_strategy`` are skipped: they come from
    ``motivational_exp.py``, which runs a single unlabelled layout and so has
    nothing to place on this axis. Use ``plot_sqd.py`` for those.
    """

    rows = []
    skipped = 0

    for path in paths:
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Warning: could not read {path}: {exc}", file=sys.stderr)
            continue

        strategy = data.get("layout_strategy")
        if strategy is None:
            skipped += 1
            continue

        config = run_config_for(path)

        eigen = data.get("eigen") or {}
        post = data.get("postselection") or eigen.get("postselection") or {}
        layout = data.get("layout") or {}
        metrics = layout.get("metrics") or {}
        patch = data.get("patch") or {}
        realized = data.get("realized_patch") or {}
        ref = data.get("reference") or {}
        chem = data.get("chemistry") or {}
        ansatz = data.get("ansatz") or {}
        times = data.get("execution_time_milestones") or {}

        # <batch>/<backend>/<instance>_<strategy>/sqd_ibm_result.json
        parents = path.resolve().parents
        backend = parents[1].name if len(parents) > 1 else "unknown"
        batch = parents[2].name if len(parents) > 2 else "unknown"

        subspace = eigen.get("subspace_dimension")
        sector = ref.get("sector_dimension", chem.get("sector_dimension"))
        coverage = data.get("subspace_coverage")
        if coverage is None and subspace and sector:
            coverage = subspace / sector

        energy_error = data.get("energy_error")

        rows.append({
            "path": str(path),
            "batch": batch,
            "backend": backend,
            "instance": data.get("instance", path.parent.name),
            "strategy": strategy,
            "repeat": data.get("repeat", 0),
            "status": data.get("status", "ok"),
            # Per-row first, batch config second: a row written by a newer run
            # is self-describing, an older one is recovered from run_config.
            "optimization_level": data.get(
                "optimization_level", config.get("optimization_level")),
            "shots": data.get("shots", post.get("shots", config.get("sqd_shots"))),
            "num_qubits": data.get("num_qubits"),
            "family": chem.get("family"),
            "two_qubit_gates": ansatz.get("two_qubit_gates"),
            # What the run produced.
            "survival_fraction": post.get("survival_fraction"),
            "kept": post.get("kept"),
            "unique_kept": post.get("unique_kept"),
            "subspace_dimension": subspace,
            "sector_dimension": sector,
            "subspace_coverage": coverage,
            "energy_error": energy_error,
            "abs_energy_error": (
                abs(energy_error) if energy_error is not None else np.nan),
            "below_reference": data.get("below_reference"),
            # What the layout was, and what it was predicted to be worth. The
            # patch score is the a-priori pick; the circuit ESP is the same
            # device data applied to the circuit that actually ran, swaps
            # included, and is the honest predictor of the two.
            "requested_qubits": " ".join(
                str(q) for q in (layout.get("requested") or [])),
            "final_qubits": " ".join(str(q) for q in (layout.get("final") or [])),
            "patch_esp": patch.get("expected_success_probability"),
            "patch_score": patch.get("score"),
            "mean_readout_error": patch.get("mean_readout_error"),
            "mean_two_qubit_error": patch.get("mean_two_qubit_error"),
            # The patch metric applied to the qubits the circuit actually ran
            # on, so the transpiler's own layout is scored on the same scale as
            # the chosen ones. ESP and score are one quantity in two forms.
            "realized_patch_esp": realized.get("expected_success_probability"),
            "realized_patch_score": realized.get("score"),
            "realized_mean_readout_error": realized.get("mean_readout_error"),
            "realized_mean_two_qubit_error": realized.get("mean_two_qubit_error"),
            "circuit_esp": metrics.get("expected_success_probability"),
            "circuit_weighted_avg_error": metrics.get("circuit_weighted_avg_error"),
            "circuit_depth": layout.get("depth"),
            "quantum_time_s": times.get("quantum_execution_time"),
            "total_time_s": times.get("total"),
        })

    if skipped:
        print(f"Skipped {skipped} result(s) with no layout_strategy "
              "(from motivational_exp.py; plot those with plot_sqd.py).")

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    # A run that spanned the whole sector cannot say anything about the layout
    # through its energy - every arm returns the same exact eigenvalue.
    df["saturated"] = df["subspace_coverage"] >= SATURATION_THRESHOLD
    df["plot_error"] = df["abs_energy_error"].clip(lower=ERROR_FLOOR)

    # Ordered so every axis, group and table reads worst -> default -> best.
    present = [s for s in STRATEGY_ORDER if s in set(df["strategy"])]
    present += sorted(set(df["strategy"]) - set(STRATEGY_ORDER))
    df["strategy"] = pd.Categorical(df["strategy"], categories=present, ordered=True)

    df["optimization_level"] = df["optimization_level"].astype("object")

    return df


# --- Faceting -------------------------------------------------------------


def choose_dimensions(df: pd.DataFrame, group: str | None, facet: str | None):
    """Pick which column colours the series and which one splits the panels.

    Defaults follow what actually varies in the data: the comparison the runs
    were made for is whichever of backend / optimization level / batch has more
    than one value, and programs go to small multiples because there are
    usually more of them than the palette has slots.
    """

    candidates = ["backend", "optimization_level", "batch", "shots"]

    if group is None:
        varying = [c for c in candidates if df[c].nunique(dropna=True) > 1]
        group = varying[0] if varying else "backend"

    if facet is None:
        facet = "instance"

    if facet == group:
        alternatives = [c for c in ["instance"] + candidates
                        if c != group and df[c].nunique(dropna=True) > 1]
        facet = alternatives[0] if alternatives else "none"

    return group, facet


def _panel_grid(names: list[str], height: float = 3.4, width: float = 4.3):
    """A shared-y grid of panels, at most three across.

    Returns the column count alongside the axes so the caller can label only
    the leftmost column - a repeated y label on every panel of a shared axis is
    noise.
    """

    ncols = min(3, len(names))
    nrows = int(np.ceil(len(names) / ncols))

    # A lone panel gets more width: the figure legend runs the full width of
    # the figure, and a 4.3in panel is narrower than the legend it carries.
    if len(names) == 1:
        width = 6.0

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width * ncols, height * nrows),
        sharey=True, squeeze=False,
    )

    flat = [ax for row in axes for ax in row]

    for ax in flat[len(names):]:
        ax.set_visible(False)

    return fig, flat[:len(names)], ncols


def _panels(df: pd.DataFrame, facet: str):
    """Split the frame into (panel title, sub-frame) pairs."""

    if facet == "none":
        return [("all runs", df)]

    return [(f"{facet.replace('_', ' ')} {name}" if facet != "instance" else str(name),
             sub)
            for name, sub in df.groupby(facet, sort=True, observed=True)]


def _strategies_with(df: pd.DataFrame, column: str) -> list[str]:
    """The strategy categories that actually have data in ``column``.

    An axis should only reserve a tick for a category it can plot something in.
    ESP and CWA are properties of an executed circuit, so they are null on
    every arm that runs no circuit - `uniform`, `uniform-sector`, `ideal`. With
    the full category list those three became empty columns occupying 60% of
    the metrics figure, which reads as "the data is missing" rather than "the
    quantity does not apply here".

    Computed once per figure over the whole frame rather than per panel, so
    facets stay aligned with each other and remain comparable.

    Falls back to the full list when nothing matches, so an empty column can
    never produce an axis with no ticks at all.
    """

    present = [s for s in df["strategy"].cat.categories
               if df.loc[df["strategy"] == s, column].notna().any()]
    return present or list(df["strategy"].cat.categories)


def _dot_series(ax, sub: pd.DataFrame, ycol: str, group: str, style: dict,
                strategies: list[str], hollow: bool = False,
                estimator: str = "mean"):
    """Draw one panel: per-run points, a central value, and the min-max range.

    Every repeat is drawn, faintly, next to the summary it feeds. With three or
    four runs per cell a box plot would be a lie about how much is known, and
    the raw points show the spread that decides whether a difference between
    two strategies is worth believing.

    ``estimator`` is "mean" for quantities read on a linear axis and "median"
    for anything on a log axis, where an arithmetic mean over values spanning
    seven decades is just the largest value wearing a disguise.
    """

    groups = _group_values(sub, group)
    span = (len(groups) - 1) / 2

    for gi, name in enumerate(groups):
        color, marker = style[name]
        rows = sub[sub[group].astype(str) == name]

        for si, strategy in enumerate(strategies):
            cell = rows[rows["strategy"] == strategy].dropna(subset=[ycol])
            if cell.empty:
                continue

            x = si + (gi - span) * SERIES_OFFSET
            values = cell[ycol].to_numpy()
            centre = np.median(values) if estimator == "median" else values.mean()

            # Range first, so the mean marker sits on top of it.
            if len(values) > 1:
                ax.plot([x, x], [values.min(), values.max()],
                        color=color, linewidth=2, alpha=0.45,
                        solid_capstyle="round", zorder=2)
                ax.scatter(np.full(len(values), x), values, s=16, color=color,
                           alpha=0.5, linewidths=0, zorder=3)

            # A cell whose runs all spanned the full sector gets a hollow
            # marker: the value is exact by construction, not a measurement of
            # this layout.
            is_hollow = hollow and bool(cell["saturated"].all())

            ax.scatter(
                [x], [centre], s=70, marker=marker,
                facecolors=SURFACE if is_hollow else color,
                edgecolors=color if is_hollow else SURFACE,
                linewidths=1.6 if is_hollow else 0.9, zorder=4,
            )

    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels(strategies)
    ax.set_xlim(-0.5, len(strategies) - 0.5)


def _log_scale_warranted(values) -> bool:
    """True when the values span enough decades to earn a log axis.

    A layout metric can be anything from a probability clustered in 0.6-0.95 to
    an ESP spread over twenty decades, depending on the device and how bad the
    worst patch is. A log axis on the first case gives three unreadable ticks;
    a linear axis on the second collapses everything onto zero. Pick per figure
    from the data instead of hard-coding either.
    """
    values = pd.Series(values).dropna()
    values = values[values > 0]

    if len(values) < 2:
        return False

    return bool(values.max() / values.min() > 20)


def _label_clusters(ax, df: pd.DataFrame, xcol: str, ycol: str,
                    strategies: list[str], log_x: bool = True):
    """Name each strategy once, at the centre of where its runs landed.

    Direct labels instead of a third per-point encoding: in a scatter of
    outcome against predicted quality the strategies occupy regions, and saying
    where those regions are is the whole reading of the figure.

    ``log_x`` picks the centre that matches the axis. A geometric mean is right
    for ESP, which spans decades, and wrong for a coverage fraction - that one
    is linear and reaches exactly 0 on an arm that spanned nothing, where
    ``log`` would return -inf and place the label off the canvas.
    """

    # Transforms only mean anything once the axis has been laid out.
    ax.figure.canvas.draw()

    placed: list[tuple[float, float, float, float]] = []

    for strategy in strategies:
        sub = df[df["strategy"] == strategy].dropna(subset=[xcol, ycol])
        if sub.empty:
            continue

        positive = sub[sub[xcol] > 0]
        if log_x and not positive.empty:
            x = float(np.exp(np.log(positive[xcol]).mean()))
        else:
            x = float(sub[xcol].mean())
        y = float(sub[ycol].mean())

        # Two strategies whose runs land on top of each other would otherwise
        # print their labels on top of each other too, so a label that collides
        # with one already placed is lifted until it clears - the whole point of
        # these three labels is that they are legible.
        px, py = ax.transData.transform((x, y))
        offset = 16.0

        for _ in range(4):
            box = (px - LABEL_CHAR_W * len(strategy) / 2, py + offset,
                   px + LABEL_CHAR_W * len(strategy) / 2, py + offset + LABEL_H)
            if not any(box[0] < o[2] and o[0] < box[2]
                       and box[1] < o[3] and o[1] < box[3] for o in placed):
                break
            offset += LABEL_H + 4

        placed.append(box)

        ax.annotate(strategy, (x, y), textcoords="offset points",
                    xytext=(0, offset), ha="center", fontsize=8,
                    color=SECONDARY, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=SURFACE,
                              edgecolor="none", alpha=0.85))


def _series_legend(fig, groups: list[str], style: dict, group: str,
                   extra: list = None):
    """One figure-level legend for the whole grid of panels."""

    handles = [
        plt.Line2D([], [], color=style[name][0], marker=style[name][1],
                   linestyle="none", markersize=8,
                   markeredgecolor=SURFACE, markeredgewidth=0.9,
                   label=f"{group.replace('_', ' ')} {name}"
                         if group != "backend" else str(name))
        for name in groups
    ]

    handles += extra or []

    if len(handles) < 2:
        return 0.0

    # Entries are wide (they carry the dimension name), so the column count
    # follows the figure width rather than the entry count; a legend wider than
    # its figure is what pushes labels into the axes.
    ncols = max(1, min(len(handles), int(fig.get_figwidth() // 3.2)))
    rows = int(np.ceil(len(handles) / ncols))

    leg = fig.legend(handles=handles, frameon=False, fontsize=8,
                     loc="lower center", ncols=ncols,
                     bbox_to_anchor=(0.5, 0.005))

    for text in leg.get_texts():
        text.set_color(SECONDARY)

    # Space to reserve underneath the axes, in figure fractions.
    return min(0.30, 0.055 * rows + 0.035)


# --- Figures --------------------------------------------------------------


def plot_survival(df, group, facet, style, out_dir):
    """Survival fraction by layout strategy - the headline comparison."""

    panels = _panels(df, facet)
    fig, axes, ncols = _panel_grid([name for name, _ in panels])
    strategies = list(df["strategy"].cat.categories)
    groups = _group_values(df, group)

    for i, (ax, (name, sub)) in enumerate(zip(axes, panels)):
        _dot_series(ax, sub, "survival_fraction", group, style, strategies)
        _apply_style(ax, "qubit patch",
                     "surviving shots" if i % ncols == 0 else "", name)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.yaxis.set_major_locator(
            plt.MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))

    # Set the shared limits from the data rather than leaving them to whichever
    # panel autoscaled last; a shared axis that clips one panel's points is
    # worse than no sharing at all.
    top = df["survival_fraction"].max()
    if np.isfinite(top):
        axes[0].set_ylim(0, top * 1.18)

    reserve = _series_legend(fig, groups, style, group)
    fig.suptitle("Postselection survival by qubit patch",
                 color=INK, fontsize=12, x=0.01, ha="left")

    _finish(fig, out_dir, "sqd_layout_survival.png", bottom=reserve)


def plot_energy(df, group, facet, style, out_dir):
    """Energy error by layout strategy, with saturated runs marked hollow."""

    panels = _panels(df, facet)
    fig, axes, ncols = _panel_grid([name for name, _ in panels])
    strategies = list(df["strategy"].cat.categories)
    groups = _group_values(df, group)

    for i, (ax, (name, sub)) in enumerate(zip(axes, panels)):
        # Median, not mean: this axis is logarithmic and the repeats span
        # decades whenever the subspace is incomplete.
        _dot_series(ax, sub, "plot_error", group, style, strategies,
                    hollow=True, estimator="median")
        ax.set_yscale("log")
        ax.axhline(CHEMICAL_ACCURACY, color=MUTED, linewidth=1,
                   linestyle="--", zorder=1)
        # Parked in the gap between two strategy ticks: every mark sits on a
        # tick, so this is the one place a label cannot collide with data.
        ax.annotate("chemical accuracy",
                    (0.5 if len(strategies) > 1 else 0, CHEMICAL_ACCURACY),
                    textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=7, color=MUTED, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor=SURFACE,
                              edgecolor="none", alpha=0.85))
        _apply_style(ax, "qubit patch",
                     "|energy error|  (Ha), median of repeats"
                     if i % ncols == 0 else "", name)

    finite = df["plot_error"].dropna()
    if not finite.empty:
        axes[0].set_ylim(finite.min() / 12, max(finite.max(), CHEMICAL_ACCURACY) * 8)

    hollow = [
        plt.Line2D([], [], color=SECONDARY, marker="o", linestyle="none",
                   markersize=8, markerfacecolor=SURFACE, markeredgewidth=1.6,
                   label="full sector spanned (exact by construction)")
    ]
    reserve = _series_legend(fig, groups, style, group, extra=hollow)
    fig.suptitle("Energy error by qubit patch",
                 color=INK, fontsize=12, x=0.01, ha="left")

    _finish(fig, out_dir, "sqd_layout_energy.png", bottom=reserve)


def plot_quality(df, group, style, out_dir, metric="circuit_esp"):
    """Does the calibration score predict the outcome?

    Left: survival against the transpiled circuit's expected success
    probability - the device's own prediction of how well that mapping should
    run. A rising cloud means the qubit choice is doing what it claims.
    Right: energy error against how much of the sector the samples spanned,
    which is what the energy actually responds to.
    """

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    groups = _group_values(df, group)
    strategies = list(df["strategy"].cat.categories)

    left = df.dropna(subset=[metric, "survival_fraction"])
    left = left[left[metric] > 0]

    # Colour and shape both carry the comparison dimension, exactly as in the
    # other two figures - a mark must not mean one thing here and another
    # there. The strategy is not a third encoding but a *region* of the plot,
    # so it is called out once per cluster below.
    for name in groups:
        sub = left[left[group].astype(str) == name]
        if sub.empty:
            continue
        axes[0].scatter(sub[metric], sub["survival_fraction"],
                        color=style[name][0], marker=style[name][1],
                        s=55, edgecolors=SURFACE, linewidths=0.9, zorder=3)

    _label_clusters(axes[0], left, metric, "survival_fraction", strategies)

    log_x = _log_scale_warranted(left[metric])
    if log_x:
        axes[0].set_xscale("log")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].yaxis.set_major_locator(plt.MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
    _apply_style(axes[0], METRIC_LABELS[metric] + (" (log)" if log_x else ""),
                 "surviving shots", "Survival vs. predicted layout quality")

    dropped = len(df.dropna(subset=[metric, "survival_fraction"])) - len(left)
    if dropped:
        # ESP underflows to exactly 0 on a patch holding a dead coupling, which
        # a log axis cannot show. Say how many rather than dropping them mutely.
        axes[0].annotate(f"{dropped} run(s) at 0, off-scale",
                         (0.02, 0.02), xycoords="axes fraction",
                         fontsize=7, color=MUTED)

    right = df.dropna(subset=["subspace_coverage", "plot_error"])

    for name in groups:
        sub = right[right[group].astype(str) == name]
        if sub.empty:
            continue
        axes[1].scatter(sub["subspace_coverage"], sub["plot_error"],
                        color=style[name][0], marker=style[name][1],
                        s=55, edgecolors=SURFACE, linewidths=0.9, zorder=3)

    # Named here for the same reason as the left panel. Colour and shape carry
    # the shot budget on both panels, so without these labels the four arms are
    # indistinguishable in this scatter - and on this figure the arms are the
    # comparison. They separate along coverage, so the clusters are real.
    _label_clusters(axes[1], right, "subspace_coverage", "plot_error",
                    strategies, log_x=False)

    axes[1].set_yscale("log")
    axes[1].axhline(CHEMICAL_ACCURACY, color=MUTED, linewidth=1,
                    linestyle="--", zorder=1)
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    _apply_style(axes[1], "sector coverage of the sampled subspace",
                 "|energy error|  (Ha)", "Energy error vs. subspace coverage")

    reserve = _series_legend(fig, groups, style, group)

    _finish(fig, out_dir, "sqd_layout_quality.png", bottom=reserve)


def plot_layout_metrics(df, group, style, out_dir):
    """ESP and CWA of the layout each run actually used.

    Both come from :func:`qem_profiler.utils.helpers.compute_layout_error_metrics`,
    walking the transpiled circuit and looking up the calibrated error of the
    exact physical qubit or coupling every operation ran on:

      * **ESP**, the expected success probability - ``prod (1 - e_i)`` over
        every operation including measurement. The probability the whole
        circuit executes without a single error. Higher is better, and because
        it is a product over thousands of gates it falls off a cliff with
        circuit size, which is why it usually wants a log axis.
      * **CWA**, the circuit-weighted average error - the mean error per
        operation. Lower is better. It divides the depth back out, so it says
        how noisy the hardware under this circuit is rather than how long the
        circuit is, and a resource used many times weighs proportionally more.

    They disagree in a useful way: a long circuit on good qubits has a terrible
    ESP and a fine CWA, and reading only the first would blame the mapping for
    what is really the ansatz's gate count.

    The patch-level score from :mod:`qem_profiler.utils.qubit_selection` is a
    third, different thing - it scores the *qubits* with no circuit involved.
    It stays in the run CSV and is available on the correlation figure through
    ``--quality-metric realized_patch_esp``.
    """

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    groups = _group_values(df, group)

    panels = [
        ("circuit_esp",
         f"{METRIC_LABELS['circuit_esp']} - higher is better",
         "ESP: whole-circuit success probability"),
        ("circuit_weighted_avg_error",
         f"{METRIC_LABELS['circuit_weighted_avg_error']} - lower is better",
         "CWA: mean error per operation"),
    ]

    for ax, (col, ylabel, title) in zip(axes, panels):
        sub = df.dropna(subset=[col])

        if sub.empty:
            ax.set_visible(False)
            continue

        # Median, not mean: whenever these metrics do spread, they spread
        # multiplicatively.
        #
        # Ticks only for the arms this metric exists on - the reference arms
        # execute no circuit, so ESP and CWA are null there by construction
        # rather than by omission.
        _dot_series(ax, sub, col, group, style,
                    _strategies_with(df, col), estimator="median")

        if _log_scale_warranted(sub[col]):
            ax.set_yscale("log")

            # ESP underflows to exactly 0 on a patch holding a dead coupling.
            # A log axis simply omits those, so say how many rather than
            # letting the worst arm quietly lose its worst runs.
            zeros = int((sub[col] <= 0).sum())
            if zeros:
                ax.annotate(f"{zeros} run(s) at 0, off-scale",
                            (0.02, 0.02), xycoords="axes fraction",
                            fontsize=7, color=MUTED)
        else:
            ax.yaxis.set_major_locator(plt.MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))

        _apply_style(ax, "qubit patch", ylabel, title)

    reserve = _series_legend(fig, groups, style, group)
    fig.suptitle("Layout quality by qubit patch: ESP and CWA",
                 color=INK, fontsize=12, x=0.01, ha="left")

    _finish(fig, out_dir, "sqd_layout_metrics.png", bottom=reserve)


def _finish(fig, out_dir: Path | None, name: str, bottom: float = 0.0):
    """Save the figure if an output directory was given, otherwise show it.

    ``bottom`` is the figure fraction a legend below the axes needs; without it
    the legend lands on top of the x labels.
    """

    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(rect=(0, bottom, 1, 1) if bottom else None)

    if out_dir:
        out_path = out_dir / name
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)
        print(f"Saved {out_path}")


# --- Stats ----------------------------------------------------------------


def report_stats(df: pd.DataFrame, group: str, facet: str, out_dir: Path | None):
    """Print the numbers the figures are showing, including the best/worst gain."""

    lines = [f"-== SQD layout experiment: {len(df)} run(s) ==--"]
    lines.append(f"Backends:  {', '.join(sorted(df['backend'].unique()))}")
    lines.append(f"Programs:  {', '.join(sorted(df['instance'].unique()))}")
    lines.append(f"Opt levels: {', '.join(sorted(str(v) for v in df['optimization_level'].dropna().unique()))}")
    lines.append(f"Series: {group}   Panels: {facet}")
    lines.append("")

    # Every dimension that varies becomes a row key. `shots` belongs here as
    # much as the rest: a shot sweep varies it and nothing else, and leaving it
    # out would average a 100-shot run together with a 3000-shot one.
    keys = [k for k in ["backend", "instance", "optimization_level", "shots"]
            if df[k].nunique(dropna=True) > 1 or k in (group, facet)]
    keys = list(dict.fromkeys(keys)) or ["instance"]

    # An all-NaN cell is legitimate here: the default arm has no requested
    # patch score, and batches taken before the executed layout was scored have
    # none at all. numpy warns on the empty slice; the result is the NaN we want.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        table = (df.groupby(keys + ["strategy"], observed=True)
               .agg(runs=("survival_fraction", "size"),
                    survival=("survival_fraction", "mean"),
                    survival_sd=("survival_fraction", "std"),
                    coverage=("subspace_coverage", "mean"),
                    energy_error=("abs_energy_error", "mean"),
                    # Both layout metrics, side by side: the patch score of the
                    # qubits that ran, and the per-operation error of the
                    # circuit that ran on them.
                    patch_esp=("realized_patch_esp", "median"),
                    circuit_esp=("circuit_esp", "median"),
                    circuit_avg_error=("circuit_weighted_avg_error", "mean"))
               .reset_index())

    lines.append("Mean over repeats:")
    lines.append(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    lines.append("")

    # The one number the experiment exists to produce: how much survival the
    # qubit choice is worth, holding the circuit fixed.
    pivot = (df.pivot_table(index=keys, columns="strategy",
                            values="survival_fraction", aggfunc="mean",
                            observed=True))

    if {"best", "worst"} <= set(pivot.columns):
        pivot = pivot.assign(best_over_worst=pivot["best"] / pivot["worst"])
        if "default" in pivot.columns:
            pivot = pivot.assign(best_over_default=pivot["best"] / pivot["default"])

        lines.append("Survival gain from the qubit choice:")
        lines.append(pivot.to_string(float_format=lambda v: f"{v:.4g}"))

        gain = pivot["best_over_worst"].dropna()
        if not gain.empty:
            lines.append("")
            lines.append(f"  best/worst survival ratio: min {gain.min():.2f}x  "
                         f"median {gain.median():.2f}x  max {gain.max():.2f}x")
            if gain.median() < 1.2:
                lines.append("  Under 1.2x: the mapping is not the dominant "
                             "cost - look at circuit depth and 2q count.")

    saturated = df["saturated"].sum()
    if saturated:
        lines.append("")
        lines.append(f"{saturated}/{len(df)} run(s) spanned the full sector; "
                     "their energy is exact by construction and carries no "
                     "layout signal (drawn hollow).")

    stats_str = "\n".join(lines) + "\n"
    print(stats_str)

    if out_dir:
        (out_dir / "sqd_layout_stats.txt").write_text(stats_str)
        print(f"Saved stats to {out_dir / 'sqd_layout_stats.txt'}")

        # The table view the palette's contrast warning obliges, and the thing
        # to paste into a paper when a figure is not wanted.
        table.to_csv(out_dir / "sqd_layout_means.csv", index=False)
        df.to_csv(out_dir / "sqd_layout_runs.csv", index=False)
        print(f"Saved tables to {out_dir / 'sqd_layout_means.csv'} and "
              f"{out_dir / 'sqd_layout_runs.csv'}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot SQD survival and energy error by qubit layout.")
    parser.add_argument("paths", nargs="+", type=Path,
                        help="Result JSON files, or directories to scan for them.")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="Save each figure as a PNG in this directory.")
    parser.add_argument("-g", "--group-by", default=None,
                        choices=["backend", "optimization_level", "batch", "shots"],
                        help="Column used to colour the series "
                             "(default: whichever of these varies).")
    parser.add_argument("-f", "--facet-by", default=None,
                        choices=["instance", "backend", "optimization_level",
                                 "batch", "shots", "none"],
                        help="Column split into small multiples (default: instance).")
    parser.add_argument("--backend", action="append", default=None,
                        help="Only include these backends (repeatable).")
    parser.add_argument("--batch", action="append", default=None,
                        help="Only include these batch directories (repeatable).")
    parser.add_argument("--instance", action="append", default=None,
                        help="Only include these programs (repeatable).")
    parser.add_argument("--quality-metric", default="circuit_esp",
                        choices=list(METRIC_LABELS),
                        help="Layout metric survival is plotted against in the "
                             "correlation figure (default: circuit_esp, the "
                             "transpiled circuit's ESP). 'realized_patch_esp' "
                             "uses the qubit_selection patch score instead.")
    parser.add_argument("--include-failed", action="store_true",
                        help="Keep runs where every shot leaked out of the sector "
                             "(survival 0, no energy).")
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

    if args.batch:
        df = df[df["batch"].isin(args.batch)]

    if args.instance:
        df = df[df["instance"].isin(args.instance)]

    if not args.include_failed:
        df = df[df["status"] == "ok"]

    if df.empty:
        print("Error: every run was filtered out", file=sys.stderr)
        sys.exit(1)

    group, facet = choose_dimensions(df, args.group_by, args.facet_by)
    print(f"Series coloured by {group}; panels split by {facet}.")

    groups = _group_values(df, group)
    if len(groups) > len(SERIES):
        print(f"Warning: {len(groups)} values of {group}; everything past "
              f"{len(SERIES)} shares the 'other' colour. Filter, or facet by "
              f"{group} instead.", file=sys.stderr)

    style = _series_style(groups)

    out_dir = args.output_dir
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    metric = args.quality_metric
    if df[metric].notna().sum() == 0:
        fallback = next(
            (m for m in METRIC_LABELS if df[m].notna().any()), None)
        if fallback is None:
            print("Error: none of the runs carry a layout metric",
                  file=sys.stderr)
            sys.exit(1)
        print(f"No {metric} in these runs; using {fallback} instead.",
              file=sys.stderr)
        metric = fallback

    plot_survival(df, group, facet, style, out_dir)
    plot_energy(df, group, facet, style, out_dir)
    plot_layout_metrics(df, group, style, out_dir)
    plot_quality(df, group, style, out_dir, metric=metric)
    report_stats(df, group, facet, out_dir)

    if not out_dir:
        plt.show()


if __name__ == "__main__":
    main()
