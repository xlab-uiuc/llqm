#!/usr/bin/env python3
"""Plot resource profiling CSV files with support for overlaying multiple runs."""

import argparse
import sys
import datetime

from pathlib import Path
from collections import deque

import matplotlib.pyplot as plt
import pandas as pd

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

def load_run(path: Path) -> tuple[str, pd.DataFrame]:
    """Load a CSV and return (label, dataframe)."""
    df = pd.read_csv(path)
    label = path.stem  # e.g. pna_run2_err10000_obs10000
    return label, df


def plot_profiles(csv_paths: list[Path], output_dir: Path | None = None):
    runs = [load_run(p) for p in csv_paths]

    # Determine columns to plot (numeric, not in skip list)
    sample_df = runs[0][1]
    plot_cols = [c for c in sample_df.columns
                 if c not in SKIP_COLS and pd.api.types.is_numeric_dtype(sample_df[c])]

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    for col in plot_cols:
        title, unit = COL_NAMES.get(col, (col, ""))

        fig, ax = plt.subplots(figsize=(10, 4))
        for label, df in runs:
            ax.plot(df["elapsed_s"], df[col], label=label, alpha=0.8)

        ax.set_title(title)
        ax.set_xlabel("Elapsed Time (s)")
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

            # Copy the CSV file(s) to the output directory for reference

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
    parser = argparse.ArgumentParser(description="Plot resource profiling CSVs.")
    parser.add_argument("csvs", nargs="+", type=Path,
                        help="One or more CSV profile files to plot.")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="Save each figure as a PNG in this directory.")
    args = parser.parse_args()

    for p in args.csvs:
        if not p.exists():
            print(f"Error: {p} not found", file=sys.stderr)
            sys.exit(1)

    plot_profiles(args.csvs, args.output_dir)
    report_stats(args.csvs, args.output_dir)


if __name__ == "__main__":
    main()
