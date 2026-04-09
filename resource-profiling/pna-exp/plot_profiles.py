#!/usr/bin/env python3
"""Plot resource profiling CSV files with support for overlaying multiple runs."""

import argparse
import sys
from pathlib import Path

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
}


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
        else:
            plt.show(block=False)

    if not output_dir:
        plt.show()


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


if __name__ == "__main__":
    main()
