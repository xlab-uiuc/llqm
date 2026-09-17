#!/usr/bin/env python3
"""Plot resource profiling CSV files with support for overlaying multiple runs.

CSVs are grouped by the directory they live in, so several experiments can be
processed in one invocation:

    plot_profiles.py pna/*.csv pec/*.csv -o figs

produces figs/pna/ and figs/pec/, each holding the full set of figures for the
runs in that directory. Directories may also be passed directly and are searched
recursively, so a whole log tree can be plotted at once:

    plot_profiles.py logs/20260916_135658 -o figs

produces figs/<backend>/<circuit>/ for every CSV under it. --flat restores the
old behavior of overlaying every run in a single set of figures, while
--seperate does the opposite and gives each run its own set of figures in a
subdirectory named after its CSV (e.g. figs/<backend>/<circuit>/motivational_exp_pna/).

--no-execution reads the result JSON written next to each CSV and removes the
samples taken while circuits were executing, closing up the gap they leave, so
the plots show only the classical pre/post-processing.

When a result JSON is found, each figure also gets a phase strip above the data
showing when each run entered each phase (transpilation, propagation,
executions, ...), with a dashed line on the data where each phase begins.

--split-stage instead plots each phase on its own, one subdirectory per phase
(e.g. figs/<backend>/<circuit>/propagation/), with time measured from the start
of that phase.
"""

import argparse
import json
import sys
import datetime

from pathlib import Path
from collections import deque

import matplotlib.pyplot as plt
import pandas as pd

from matplotlib.patches import Patch

# Columns to skip plotting (constant or non-informative as time series)
SKIP_COLS = {"timestamp", "elapsed_s", "cpu_count_logical", "cpu_count_physical",
             "ram_total_gb", "gpu0_mem_total_mib"}

# Friendly display names and y-axis labels for each column
COL_NAMES = {
    "cpu_util_pct":      ("CPU Utilization",          "%"),
    "cpu_freq_mhz":      ("CPU Frequency",            "MHz"),
    "ram_used_gb":        ("RAM Used",                 "GB"),
    "ram_util_pct":       ("RAM Utilization",          "%"),
    "ram_available_gb":   ("RAM Available",            "GB"),
    "swap_used_gb":       ("Swap Used",                "GB"),
    "swap_util_pct":      ("Swap Utilization",         "%"),
    "gpu0_util_pct":      ("GPU Utilization",          "%"),
    "gpu0_mem_util_pct":  ("GPU Memory Utilization",   "%"),
    "gpu0_enc_pct":       ("GPU Encoder Utilization",  "%"),
    "gpu0_dec_pct":       ("GPU Decoder Utilization",  "%"),
    "gpu0_power_w":       ("GPU Power Draw",           "W"),
    "gpu0_temp_c":        ("GPU Temperature",          "C"),
    "gpu0_mem_temp_c":    ("GPU Memory Temperature",   "C"),
    "gpu0_mem_used_mib":  ("GPU Memory Used",          "MiB"),
    "gpu0_bar1_used_mib": ("GPU BAR1 Memory Used",     "MiB"),
    "gpu0_pcie_rx_mbs":   ("GPU PCIe RX Bandwidth",   "MB/s"),
    "gpu0_pcie_tx_mbs":   ("GPU PCIe TX Bandwidth",   "MB/s"),
    "intel_mem_rd_mbs":    ("Memory Read Bandwidth",   "MB/s"),
    "intel_mem_wr_mbs":    ("Memory Write Bandwidth",  "MB/s"),
    "intel_mem_total_mbs": ("Memory Total Bandwidth",  "MB/s"),
}

# Number of values to consider in the running average

AVERAGE_PERIOD = 4

# Result JSON written by motivational_exp.py alongside each profiled technique's CSV.
# The technique is the last '_' token of the CSV name (motivational_exp_pna.csv -> pna)

RESULT_JSONS = {
    "pna": "pna_ibm_result.json",
    "pec": "pec_mitiq_result.json",
    "zne": "zne_mitiq_result.json",
}

def load_run(path: Path) -> tuple[str, pd.DataFrame]:
    """Load a CSV and return (label, dataframe)."""
    df = pd.read_csv(path)
    label = path.stem  # e.g. pna_run2_err10000_obs10000
    return label, df


# Colors for the phase strip, kept apart from the default line colors (tab10)
# so phases and runs can't be confused. Every phase gets its own color, the same
# in every figure, so PNA and PEC phases can be told apart when overlaid.
# Phases not listed here take the fallback colors in order

PHASE_COLORS = {
    "transpilation":                 "#8dd3c7",
    "transpilation_representations": "#bc80bd",
    "noise_model":                   "#ffed6f",
    "propagation":                   "#fdb462",
    "twirling":                      "#fccde5",
    "circuit_sampling":              "#fb8072",
    "folding":                       "#ccebc5",
    "executions":                    "#80b1d3",
    "estimation":                    "#b3de69",
    "extrapolation":                 "#d9d9d9",
}

FALLBACK_PHASE_COLORS = ["#bebada", "#ffffb3", "#e5c494", "#a6cee3", "#cab2d6"]

# Phases shorter than this are skipped when plotting; they are timer noise
# around phases that didn't run (e.g. twirling when disabled)

MIN_PHASE_S = 1e-3

# Phase start lines are only drawn after this, since the profiler samples once
# a second and a line at the very start would just sit on the y-axis

MIN_PHASE_LINE_S = 1.0


def load_milestones(csv_path: Path) -> dict[str, float] | None:
    """Load the execution time milestones from the result JSON next to the CSV.

    The milestones are seconds since the technique started, which lines up with
    the CSV's elapsed_s since the profiler is started right before it.

    Args:
        csv_path (Path): Profile CSV to find the milestones for

    Returns:
        dict[str, float] | None: milestone name -> seconds, or None if no
            result JSON with milestones could be found
    """

    technique = csv_path.stem.split("_")[-1]

    # Try the known result file first, then anything else for this technique

    candidates = []

    if technique in RESULT_JSONS:
        candidates.append(csv_path.parent / RESULT_JSONS[technique])

    candidates.extend(sorted(csv_path.parent.glob(f"{technique}_*result.json")))

    for json_path in candidates:

        if not json_path.is_file():
            continue

        with open(json_path) as f:
            milestones = json.load(f).get("execution_time_milestones")

        if milestones:
            return milestones

    return None


def find_phases(csv_path: Path) -> list[tuple[str, float, float]]:
    """Find the phases a technique went through, from its start_/end_ milestones.

    Args:
        csv_path (Path): Profile CSV to find the phases for

    Returns:
        list[tuple[str, float, float]]: (phase, start, end) in order of start
            time, e.g. ("propagation", 0.5, 158.5). Empty if none were recorded
    """

    milestones = load_milestones(csv_path) or {}

    phases = [(key[len("start_"):], start, milestones[f"end_{key[len('start_'):]}"])
              for key, start in milestones.items()
              if key.startswith("start_") and f"end_{key[len('start_'):]}" in milestones]

    return sorted(phases, key=lambda phase: phase[1])


def find_execution_window(csv_path: Path) -> tuple[float, float] | None:
    """Find when circuit execution ran, from the result JSON next to the CSV.

    Args:
        csv_path (Path): Profile CSV to find the execution window for

    Returns:
        tuple[float, float] | None: (start, end) in seconds, or None if no
            result JSON with execution milestones could be found
    """

    for name, start, end in find_phases(csv_path):
        if name == "executions":
            return start, end

    return None


def remove_window(t: float, window: tuple[float, float]) -> float:
    """Map a time onto the timeline with the given window cut out.

    Times before the window are unchanged, times after it move back by its
    length, and times inside it collapse onto its start.
    """

    start, end = window

    if t <= start:
        return t

    return start if t < end else t - (end - start)


def phase_label(name: str) -> str:
    """Turn a milestone phase name into a display name (noise_model -> Noise Model)."""
    return name.replace("_", " ").title()


def exclude_execution(df: pd.DataFrame, window: tuple[float, float]) -> pd.DataFrame:
    """Remove the samples taken during circuit execution.

    The rows are dropped and any samples after the window are shifted back by
    its length, so the plots show no gap where execution was.

    Args:
        df (pd.DataFrame): Profile data
        window (tuple[float, float]): (start, end) of execution in seconds

    Returns:
        pd.DataFrame: Copy of the data without the execution samples
    """

    start, end = window
    elapsed = df["elapsed_s"]

    df = df[~elapsed.between(start, end)].copy()
    df.loc[df["elapsed_s"] > end, "elapsed_s"] -= end - start

    return df


def collect_groups(inputs: list[Path]) -> dict[str, list[Path]]:
    """Expand the given paths into CSV files grouped by the directory holding them.

    Two forms are supported, and may be mixed:

    * CSV files, e.g. from a shell glob (``pna/*.csv pec/*.csv``). The shell
      flattens the globs, so the parent directory name tells the runs apart.
    * Directories, which are searched recursively. A log tree such as
      ``logs/<stamp>/<backend>/<circuit>/*.csv`` therefore groups by
      ``<backend>/<circuit>``, mirroring the input tree in the output.

    Args:
        inputs (list[Path]): CSV files and/or directories holding CSV files

    Returns:
        dict[str, list[Path]]: group name -> CSV files in that group
    """

    # (group name, csv path) pairs, built up in the order given

    found: list[tuple[str, Path]] = []

    for path in inputs:

        if path.is_dir():

            # Search recursively, since the profiler nests its CSVs a few
            # levels down under the timestamped run directory.
            # Files starting with '_' (e.g. _pcm_memory_raw.csv) are raw
            # collector output with a different schema, so skip them

            csvs = sorted(p for p in path.rglob("*.csv")
                          if not p.name.startswith("_"))

            if not csvs:
                print(f"Warning: no CSV files found under {path}", file=sys.stderr)

            for csv in csvs:

                # Name the group after the CSV's location within the directory
                # that was given, falling back to that directory's own name

                rel = csv.parent.relative_to(path)
                found.append((str(rel) if rel.parts else path.resolve().name, csv))

        else:
            found.append((path.resolve().parent.name or "runs", path))

    # Build the groups, dropping duplicates (e.g. a directory listed
    # alongside one of the files beneath it)

    groups: dict[str, list[Path]] = {}
    seen: set[Path] = set()

    for name, csv in found:

        key = csv.resolve()

        if key in seen:
            continue

        seen.add(key)
        groups.setdefault(name, []).append(csv)

    return groups


def plot_phases(phase_ax, data_ax, labels: list[str],
                run_phases: list[list[tuple[str, float, float]]],
                phase_colors: dict[str, str]):
    """Draw each run's phases as a strip of colored bars, and mark where each
    phase begins on the data axis.

    Args:
        phase_ax: Axis for the phase strip, sharing its x-axis with data_ax
        data_ax: Axis the profile data is plotted on
        labels (list[str]): Run labels, one strip row each
        run_phases (list[list[tuple[str, float, float]]]): (phase, start, end) per run
        phase_colors (dict[str, str]): phase -> color
    """

    rows = len(labels)

    for row, phases in enumerate(run_phases):

        # First run on the top row, matching the order of the data legend

        y = rows - 1 - row

        for name, start, end in phases:

            phase_ax.broken_barh([(start, end - start)], (y - 0.4, 0.8),
                                 facecolors=phase_colors[name],
                                 edgecolors="white", linewidth=0.5)

            # Mark the phase starting on the data itself

            if start >= MIN_PHASE_LINE_S:
                data_ax.axvline(start, color=phase_colors[name], linestyle="--",
                                linewidth=1.2, zorder=0)

    # A single run needs no name on its row

    phase_ax.set_yticks(range(rows))
    phase_ax.set_yticklabels(reversed(labels) if rows > 1 else ["Phases"], fontsize="small")
    phase_ax.set_ylim(-0.5, rows - 0.5)
    phase_ax.tick_params(axis="both", length=0)

    for side in ("top", "right", "left"):
        phase_ax.spines[side].set_visible(False)

    # Phase legend in a row beneath the figure, so it takes no width from the
    # data. It belongs to the figure rather than the strip axis, otherwise
    # tight_layout opens a gap between the strip and the data

    handles = [Patch(facecolor=color, label=phase_label(name))
               for name, color in phase_colors.items()]
    phase_ax.figure.legend(handles=handles, loc="upper center",
                           bbox_to_anchor=(0.5, 0), ncol=min(len(handles), 5),
                           frameon=False, fontsize="small")


def plot_stages(csv_paths: list[Path], output_dir: Path | None = None,
                no_execution: bool = False):
    """Plot each phase (stage) of execution as its own set of figures.

    Each stage lands in its own subdirectory named after the phase, e.g.
    <output_dir>/propagation/cpu_util_pct.png. Time is measured from the start
    of the stage, so runs that share a stage line up when overlaid.

    Args:
        csv_paths (list[Path]): Profile CSVs to plot
        output_dir (Path | None): Directory to save the stage subdirectories in
        no_execution (bool): Skip the executions stage
    """

    runs = [load_run(p) for p in csv_paths]

    # Slice every run into its stages, keeping the stages in the order they
    # first appear: stage -> [(label, data within the stage)]

    stages: dict[str, list[tuple[str, pd.DataFrame]]] = {}

    for csv_path, (label, df) in zip(csv_paths, runs):

        phases = [phase for phase in find_phases(csv_path)
                  if phase[2] - phase[1] >= MIN_PHASE_S]

        if not phases:
            print(f"Warning: no phase milestones found for {csv_path}, "
                  f"leaving it out of the stage figures", file=sys.stderr)
            continue

        for name, start, end in phases:

            if no_execution and name == "executions":
                continue

            stage = df[df["elapsed_s"].between(start, end)].copy()
            stage["elapsed_s"] -= start

            # A stage shorter than the sampling interval has nothing to plot

            if len(stage) < 2:
                print(f"Skipping stage [{name}] of [{label}]: only {len(stage)} "
                      f"sample(s) in {end - start:.3f}s")
                continue

            stages.setdefault(name, []).append((label, stage))

    # Determine columns to plot (numeric, not in skip list)
    sample_df = runs[0][1]
    plot_cols = [c for c in sample_df.columns
                 if c not in SKIP_COLS and pd.api.types.is_numeric_dtype(sample_df[c])]

    for name, stage_runs in stages.items():

        stage_dir = output_dir / name if output_dir else None

        if stage_dir:
            stage_dir.mkdir(parents=True, exist_ok=True)

        print(f"Stage [{name}]: " + ", ".join(f"{label} ({len(df)} samples)"
                                              for label, df in stage_runs))

        for col in plot_cols:
            title, unit = COL_NAMES.get(col, (col, ""))

            fig, ax = plt.subplots(figsize=(10, 4))
            for label, df in stage_runs:
                ax.plot(df["elapsed_s"], df[col], label=label, alpha=0.8)

            ax.set_title(f"{title}: {phase_label(name)}")
            ax.set_xlabel(f"Time Since Start of {phase_label(name)} (s)")
            ax.set_ylabel(f"{title} ({unit})" if unit else title)
            ax.grid(True, alpha=0.3)
            if len(stage_runs) > 1:
                ax.legend()
            fig.tight_layout()

            if stage_dir:
                out_path = stage_dir / f"{col}.png"
                fig.savefig(out_path, dpi=150, bbox_inches="tight")
                plt.close(fig)
                print(f"Saved {out_path}")


def plot_profiles(csv_paths: list[Path], output_dir: Path | None = None,
                  no_execution: bool = False, split_stage: bool = False):

    if split_stage:
        plot_stages(csv_paths, output_dir, no_execution)
        copy_csvs(csv_paths, output_dir)
        return

    runs = [load_run(p) for p in csv_paths]

    # Phases each run went through, e.g. transpilation -> propagation -> executions

    run_phases = [find_phases(p) for p in csv_paths]

    # Remove the circuit execution samples if asked

    trimmed = False

    if no_execution:

        for i, (csv_path, (label, df)) in enumerate(zip(csv_paths, runs)):

            window = find_execution_window(csv_path)

            if window is None:
                print(f"Warning: no execution milestones found for {csv_path}, "
                      f"plotting it untrimmed", file=sys.stderr)
                continue

            print(f"Excluding execution of [{label}]: "
                  f"{window[0]:.1f}s - {window[1]:.1f}s ({window[1] - window[0]:.1f}s)")

            runs[i] = (label, exclude_execution(df, window))
            trimmed = True

            # Move the remaining phases onto the trimmed timeline

            run_phases[i] = [(name, remove_window(start, window), remove_window(end, window))
                             for name, start, end in run_phases[i] if name != "executions"]

    # Zero-length phases (e.g. twirling when disabled) have nothing to show

    run_phases = [[phase for phase in phases if phase[2] - phase[1] >= MIN_PHASE_S]
                  for phases in run_phases]

    # Give each phase a color, in order of first appearance

    phase_colors: dict[str, str] = {}
    fallback = iter(FALLBACK_PHASE_COLORS * len(FALLBACK_PHASE_COLORS))

    for phases in run_phases:
        for name, _, _ in phases:
            if name not in phase_colors:
                phase_colors[name] = PHASE_COLORS.get(name) or next(fallback, "#d9d9d9")

    # Determine columns to plot (numeric, not in skip list)
    sample_df = runs[0][1]
    plot_cols = [c for c in sample_df.columns
                 if c not in SKIP_COLS and pd.api.types.is_numeric_dtype(sample_df[c])]

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    for col in plot_cols:
        title, unit = COL_NAMES.get(col, (col, ""))

        if phase_colors:

            # Phase strip above the data, one row per run, sharing its time axis

            fig, (phase_ax, ax) = plt.subplots(
                2, 1, sharex=True, figsize=(10, 4 + 0.3 * len(runs)),
                gridspec_kw={"height_ratios": [0.3 * len(runs), 4]})

            plot_phases(phase_ax, ax, [label for label, _ in runs], run_phases, phase_colors)
            phase_ax.set_title(title)

        else:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.set_title(title)

        for label, df in runs:
            ax.plot(df["elapsed_s"], df[col], label=label, alpha=0.8)

        ax.set_xlabel("Elapsed Time, Excluding Execution (s)" if trimmed
                      else "Elapsed Time (s)")
        ax.set_ylabel(f"{title} ({unit})" if unit else title)
        ax.grid(True, alpha=0.3)
        if len(runs) > 1:
            ax.legend()
        fig.tight_layout()

        if output_dir:
            out_path = output_dir / f"{col}.png"
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved {out_path}")

    copy_csvs(csv_paths, output_dir)


def copy_csvs(csv_paths: list[Path], output_dir: Path | None):
    """Copy the CSV file(s) to the output directory for reference."""

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        for csv_path in csv_paths:
            dest_path = output_dir / csv_path.name
            if not dest_path.exists():
                dest_path.write_bytes(csv_path.read_bytes())

def report_stats(csv_paths: list[Path], output_dir: Path | None = None):
    """
    Reports certain stats on the given CSV.
    These are printed to the terminal at the end of the plotting operation.

    Args:
        csv_paths (list[Path]): Path of CSV files to process
    """

    # Iterate over each CSV file to compute

    for cpath in csv_paths:

        # Load the CSV file

        label, data = load_run(cpath)

        # Get the first and last time value

        format_time = "%Y-%m-%dT%H:%M:%S.%f"

        ftime = datetime.datetime.strptime(data['timestamp'].iloc[0], format_time)
        ltime = datetime.datetime.strptime(data['timestamp'].iloc[-1], format_time)        

        # Compute the total number of seconds passed

        total_seconds = (ltime - ftime).total_seconds()

        # Get the maximum RAM usage

        max_ram = data['ram_used_gb'].max()

        # Compute the maximum running average

        max_ram_avg = -1

        # Initialize with all zeros

        vals = deque([0] * AVERAGE_PERIOD, AVERAGE_PERIOD)

        for val in data['ram_used_gb']:

            # Add the value to the deque

            vals.append(val)

            # Compute the average of the deque

            tsum = 0

            for tval in vals:

                tsum += tval

            tmax = tsum / AVERAGE_PERIOD

            # Determine if the maximum running average is larger than previous

            if tmax > max_ram_avg:
                max_ram_avg = tmax

        # Get the total number of instructions

        intst = data['perf_instructions'].sum()

        # Get total number of cache misses,
        # the meaning of this metric can vary depending on the CPU used

        cachm = data['perf_cache-misses'].sum()

        # Compute Misses per Kilo Instruction (MPKI)

        mpki = (cachm / intst) * 1000

        # Estimate total DRAM traffic (bytes).
        # Intel: use LLC-load-misses + LLC-store-misses for precise load/store breakdown.
        # AMD: LLC-* events are unavailable; fall back to generic cache-misses (= L3 misses).
        if 'perf_llc_load_misses' in data.columns and 'perf_llc_store_misses' in data.columns:
            llcl = data['perf_llc_load_misses'].sum()
            llcs = data['perf_llc_store_misses'].sum()
            llc_total = llcl + llcs
        else:
            llcl = None
            llcs = None
            llc_total = cachm

        total_bytes = llc_total * 64

        ai = intst / total_bytes if total_bytes > 0 else float('inf')

        # Create the string to be outputted

        stats_str = f"-== Stats for [{label}] ==--\n"
        stats_str += f"Total Time: {total_seconds} seconds\n"

        # Circuit execution time, from the result JSON next to the CSV
        window = find_execution_window(cpath)
        if window is not None:
            stats_str += (f"Execution Time: {window[1] - window[0]:.3f} seconds "
                          f"({window[0]:.3f}s - {window[1]:.3f}s)\n")

        # Time spent in each phase, from the same milestones
        phases = find_phases(cpath)
        if phases:
            stats_str += "Phases:\n"
            for name, start, end in phases:
                stats_str += (f"  {phase_label(name) + ':':32s} {end - start:10.3f} seconds "
                              f"({start:.3f}s - {end:.3f}s)\n")

        stats_str += f"Maximum RAM Usage: {max_ram} GB\n"
        stats_str += f"Running Maximum RAM Usage: {max_ram_avg} GB\n"
        stats_str += f"Total Instructions: {intst}\n"
        stats_str += f"Total Cache Misses (LLC): {cachm}\n"
        if llcl is not None:
            stats_str += f"  LLC Load Misses:  {llcl}\n"
            stats_str += f"  LLC Store Misses: {llcs}\n"
        stats_str += f"MPKI: {mpki:.2f}\n"
        stats_str += f"Estimated DRAM Traffic: {total_bytes} bytes ({total_bytes / 1e9:.3f} GB)\n"
        stats_str += f"Arithmetic Intensity: {ai:.4f} insn/byte\n"

        # Measured DRAM bandwidth (Intel memory-bandwidth collector)
        if 'intel_mem_total_mbs' in data.columns and data['intel_mem_total_mbs'].notna().any():
            bw = data['intel_mem_total_mbs']
            stats_str += f"Memory Bandwidth (mean / peak): {bw.mean():.1f} / {bw.max():.1f} MB/s\n"

        print(stats_str)

        if output_dir:
            out_path = output_dir / f"{label}_stats.txt"
            with open(out_path, 'w') as f:
                f.write(stats_str)
            print(f"Saved stats to {out_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Plot resource profiling CSVs.",
        epilog="CSVs are grouped by their parent directory, so "
               "'plot_profiles.py pna/*.csv pec/*.csv -o figs' writes figs/pna "
               "and figs/pec. Directories are searched recursively: "
               "'plot_profiles.py logs/<stamp> -o figs' writes "
               "figs/<backend>/<circuit>.")
    parser.add_argument("csvs", nargs="+", type=Path,
                        help="CSV profile files to plot, and/or directories "
                             "to search recursively for them.")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="Save each figure as a PNG in this directory. "
                             "Each group lands in its own subdirectory.")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--flat", action="store_true",
                        help="Overlay every run in a single set of figures "
                             "instead of grouping by directory.")
    layout.add_argument("--seperate", "--separate", dest="separate", action="store_true",
                        help="Give each run (method) its own set of figures, "
                             "in a subdirectory named after its CSV, instead "
                             "of overlaying the runs in a group.")
    parser.add_argument("--no-execution", action="store_true",
                        help="Exclude samples taken during circuit execution "
                             "from the plots, using the execution milestones in "
                             "the result JSON next to each CSV.")
    parser.add_argument("--split-stage", action="store_true",
                        help="Plot each stage (phase) of execution as its own "
                             "set of figures, in a subdirectory named after the "
                             "stage, with time measured from the stage's start.")
    args = parser.parse_args()

    for p in args.csvs:
        if not p.exists():
            print(f"Error: {p} not found", file=sys.stderr)
            sys.exit(1)

    groups = collect_groups(args.csvs)

    if not groups:
        print("Error: no CSV files to plot", file=sys.stderr)
        sys.exit(1)

    if args.flat:

        # Collapse everything back into a single set of figures

        groups = {"": [p for paths in groups.values() for p in paths]}

    # A single group keeps the figures directly in the output directory,
    # so existing single-experiment invocations are unchanged

    nest = len(groups) > 1

    for name, paths in groups.items():

        out_dir = args.output_dir

        if out_dir and nest:
            out_dir = out_dir / name

        if nest:
            print(f"-== Processing [{name}] ({len(paths)} run(s)) ==--")

        if args.separate:

            # One set of figures per run, e.g. <group>/motivational_exp_pna/

            for path in paths:
                plot_profiles([path], out_dir / path.stem if out_dir else None,
                              args.no_execution, args.split_stage)

            if out_dir:
                out_dir.mkdir(parents=True, exist_ok=True)

        else:
            plot_profiles(paths, out_dir, args.no_execution, args.split_stage)

        report_stats(paths, out_dir)


if __name__ == "__main__":
    main()
