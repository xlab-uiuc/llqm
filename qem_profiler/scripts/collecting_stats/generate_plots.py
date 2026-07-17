#!/usr/bin/env python3
"""
Script to generate plots from IBM QPU statistics CSV files.

Plots generated
---------------
Core metrics (all files):
  - pending_jobs              : per-QPU line, log scale
  - 2q/readout/id error       : median, mean, std per QPU

Percentile plots (newer files that include p25/p75/p90/p95/p99):
  - individual percentile lines per QPU  (p25, p75, p90, p95, p99)
  - percentile fan chart per QPU         (p25–p99 band + median spine)

Insight plots:
  - error_ranking_heatmap     : latest-snapshot QPU × metric colour map
  - calibration_staleness     : hours since last_update per QPU over time
  - regional_comparison       : box plots of error medians by region
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import glob
import os

plt.style.use('seaborn-v0_8-darkgrid')

# ── percentile columns available in newer files ────────────────────────────
PERCENTILES = ['p25', 'p75', 'p90', 'p95', 'p99']
ERROR_TYPES = ['2q_error', 'readout_error', 'id_error']
ERROR_LABELS = {
    '2q_error':      '2-Qubit Gate Error',
    'readout_error': 'Readout Error',
    'id_error':      'Identity (ID) Error',
}

# ── helpers ────────────────────────────────────────────────────────────────

def load_all_csv_files(pattern='ibm_qpu_stats_*.csv'):
    """Load and combine all matching CSV files into a single DataFrame."""
    all_files = sorted(glob.glob(pattern))
    if not all_files:
        raise FileNotFoundError(f'No CSV files found matching: {pattern}')

    print(f'Found {len(all_files)} CSV files')
    df = pd.concat([pd.read_csv(f) for f in all_files], ignore_index=True)
    df['collected_at'] = pd.to_datetime(df['collected_at'])
    df['last_update']  = pd.to_datetime(df['last_update'],  utc=True)
    df = df.sort_values('collected_at').reset_index(drop=True)

    print(f'Total records : {len(df)}')
    print(f'QPUs          : {sorted(df["name"].unique())}')
    print(f'Time range    : {df["collected_at"].min()} → {df["collected_at"].max()}')
    return df


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f'Saved: {path}')
    plt.close(fig)


def _fmt_xaxis(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)


# ── plot functions ─────────────────────────────────────────────────────────

def plot_pending_jobs(df, out):
    fig, ax = plt.subplots(figsize=(14, 6))
    for qpu, grp in df.groupby('name'):
        d = grp.dropna(subset=['pending_jobs'])
        if not d.empty:
            ax.plot(d['collected_at'], d['pending_jobs'],
                    marker='o', markersize=3, linewidth=1.2, alpha=0.8, label=qpu)
    ax.set_yscale('symlog')
    ax.set_ylabel('Pending Jobs (symlog scale)', fontsize=11)
    ax.set_xlabel('Time', fontsize=11)
    ax.set_title('Pending Jobs Over Time by QPU', fontsize=13, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=9)
    _fmt_xaxis(ax)
    fig.tight_layout()
    _save(fig, out)


def plot_metric_per_qpu(df, metric, title, ylabel, out):
    """Generic per-QPU line chart; skips if column absent or all-NaN."""
    if metric not in df.columns or df[metric].isna().all():
        print(f'Skipped (no data): {out}')
        return
    fig, ax = plt.subplots(figsize=(14, 6))
    plotted = False
    for qpu, grp in df.groupby('name'):
        d = grp.dropna(subset=[metric])
        if not d.empty:
            ax.plot(d['collected_at'], d[metric],
                    marker='o', markersize=3, linewidth=1.2, alpha=0.8, label=qpu)
            plotted = True
    if not plotted:
        print(f'Skipped (no data): {out}')
        plt.close(fig)
        return
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlabel('Time', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=9)
    _fmt_xaxis(ax)
    fig.tight_layout()
    _save(fig, out)


def plot_percentile_fan(df, error_type, out_dir):
    """
    For each QPU, draw a band chart showing the full percentile envelope
    (p25 shaded to p99) with the median as a solid spine.
    One PNG per QPU, saved to out_dir/fan/<error_type>_fan_<qpu>.png
    """
    fan_dir = os.path.join(out_dir, 'fan')
    os.makedirs(fan_dir, exist_ok=True)

    median_col = f'{error_type}_median'
    p25_col    = f'{error_type}_p25'
    p75_col    = f'{error_type}_p75'
    p90_col    = f'{error_type}_p90'
    p99_col    = f'{error_type}_p99'

    required = [median_col, p25_col, p75_col, p90_col, p99_col]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        print(f'Skipped fan chart for {error_type} (missing columns: {missing})')
        return

    label = ERROR_LABELS[error_type]

    for qpu, grp in df.groupby('name'):
        d = grp.dropna(subset=required).sort_values('collected_at')
        if d.empty:
            continue
        t = d['collected_at']

        fig, ax = plt.subplots(figsize=(13, 5))
        ax.fill_between(t, d[p25_col], d[p99_col],
                        alpha=0.15, color='steelblue', label='P25–P99 band')
        ax.fill_between(t, d[p25_col], d[p75_col],
                        alpha=0.30, color='steelblue', label='P25–P75 band')
        ax.plot(t, d[median_col], color='steelblue', linewidth=1.8,
                label='Median', zorder=3)
        ax.plot(t, d[p90_col],   color='darkorange', linewidth=1.0,
                linestyle='--', alpha=0.8, label='P90')
        ax.plot(t, d[p99_col],   color='crimson',    linewidth=1.0,
                linestyle=':',  alpha=0.8, label='P99')

        ax.set_yscale('log')
        ax.set_title(f'{label} – Percentile Fan: {qpu}', fontsize=12, fontweight='bold')
        ax.set_ylabel(f'{label} (log scale)', fontsize=10)
        ax.set_xlabel('Time', fontsize=10)
        ax.legend(fontsize=9, loc='upper left')
        _fmt_xaxis(ax)
        fig.tight_layout()
        fname = os.path.join(fan_dir, f'{error_type}_fan_{qpu}.png')
        _save(fig, fname)


def plot_error_ranking_heatmap(df, out):
    """
    Heatmap of the most recent snapshot: QPU (rows) × error metric (columns).
    Values are the median error — good for instant QPU comparison.
    """
    metrics = [
        ('2q_error_median',      '2Q median'),
        ('2q_error_mean',        '2Q mean'),
        ('readout_error_median', 'Readout median'),
        ('readout_error_mean',   'Readout mean'),
        ('id_error_median',      'ID median'),
        ('id_error_mean',        'ID mean'),
    ]
    # Use the latest snapshot per QPU
    latest = df.sort_values('collected_at').groupby('name').last().reset_index()

    cols_present = [(c, lbl) for c, lbl in metrics if c in latest.columns]
    col_keys   = [c   for c, _ in cols_present]
    col_labels = [lbl for _, lbl in cols_present]

    mat = latest.set_index('name')[col_keys].astype(float)
    # Normalise each column to [0,1] so different error magnitudes are comparable
    mat_norm = (mat - mat.min()) / (mat.max() - mat.min() + 1e-15)

    fig, ax = plt.subplots(figsize=(max(10, len(col_keys) * 1.4), max(5, len(mat) * 0.7)))
    im = ax.imshow(mat_norm.values, aspect='auto', cmap='RdYlGn_r')

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=35, ha='right', fontsize=10)
    ax.set_yticks(range(len(mat)))
    ax.set_yticklabels(mat.index, fontsize=10)

    # Annotate each cell with the raw value
    for i in range(len(mat)):
        for j in range(len(col_keys)):
            val = mat.values[i, j]
            txt = f'{val:.4f}' if not np.isnan(val) else 'N/A'
            ax.text(j, i, txt, ha='center', va='center', fontsize=7.5,
                    color='black')

    cbar = fig.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label('Normalised error (low=green)', fontsize=9)
    ax.set_title('QPU Error Ranking — Latest Snapshot\n(colour = normalised across QPUs per metric)',
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    _save(fig, out)


def plot_calibration_staleness(df, out):
    """
    For each QPU, plot hours elapsed between collected_at and last_update.
    A rising value means IBM hasn't recalibrated — error stats may be stale.
    """
    df = df.copy()
    df['collected_at_utc'] = df['collected_at'].dt.tz_convert('UTC') \
        if df['collected_at'].dt.tz is not None \
        else df['collected_at'].dt.tz_localize('UTC')
    df['staleness_h'] = (df['collected_at_utc'] - df['last_update']).dt.total_seconds() / 3600

    fig, ax = plt.subplots(figsize=(14, 6))
    for qpu, grp in df.groupby('name'):
        d = grp.dropna(subset=['staleness_h'])
        if not d.empty:
            ax.plot(d['collected_at'], d['staleness_h'],
                    marker='o', markersize=3, linewidth=1.2, alpha=0.8, label=qpu)
    ax.set_ylabel('Hours since last calibration', fontsize=11)
    ax.set_xlabel('Time', fontsize=11)
    ax.set_title('Calibration Staleness per QPU\n(higher = more time since IBM last recalibrated)',
                 fontsize=13, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=9)
    _fmt_xaxis(ax)
    fig.tight_layout()
    _save(fig, out)


def plot_regional_comparison(df, out_dir):
    """
    Box plots comparing error distributions between regions (us-east vs eu-de).
    One figure per error type.
    """
    metrics_by_type = {
        et: [f'{et}_median', f'{et}_mean'] + [f'{et}_{p}' for p in PERCENTILES
                                               if f'{et}_{p}' in df.columns]
        for et in ERROR_TYPES
    }

    for et, cols in metrics_by_type.items():
        cols = [c for c in cols if c in df.columns and not df[c].isna().all()]
        if not cols:
            continue

        regions = sorted(df['region'].dropna().unique())
        n_cols = len(cols)
        fig, axes = plt.subplots(1, n_cols, figsize=(max(14, n_cols * 2.2), 6),
                                 sharey=False)
        if n_cols == 1:
            axes = [axes]

        for ax, col in zip(axes, cols):
            data = [df.loc[df['region'] == r, col].dropna().values for r in regions]
            bp = ax.boxplot(data, tick_labels=regions, patch_artist=True,
                            medianprops=dict(color='black', linewidth=1.5))
            colours = ['#4C72B0', '#DD8452']
            for patch, colour in zip(bp['boxes'], colours):
                patch.set_facecolor(colour)
                patch.set_alpha(0.65)
            ax.set_title(col.replace(f'{et}_', ''), fontsize=9)
            ax.tick_params(axis='x', labelsize=8)
            ax.tick_params(axis='y', labelsize=7)

        fig.suptitle(f'{ERROR_LABELS[et]} — Regional Comparison (us-east vs eu-de)',
                     fontsize=12, fontweight='bold', y=1.01)
        fig.tight_layout()
        _save(fig, os.path.join(out_dir, f'regional_{et}.png'))


# ── main ───────────────────────────────────────────────────────────────────

def main():
    print('=' * 65)
    print('IBM QPU Statistics Plot Generator')
    print('=' * 65)

    out = 'plots'
    os.makedirs(out, exist_ok=True)

    df = load_all_csv_files()
    print()

    # ── 1. Pending jobs ────────────────────────────────────────────────────
    print('── Pending jobs ──────────────────────────────────────────────')
    plot_pending_jobs(df, f'{out}/pending_jobs.png')

    # ── 2. Core error metrics (median / mean / std) ────────────────────────
    print('\n── Core error metrics ────────────────────────────────────────')
    for et, label in ERROR_LABELS.items():
        for stat, stat_label in [('median', 'Median'), ('mean', 'Mean'), ('std', 'Std Dev')]:
            col = f'{et}_{stat}'
            plot_metric_per_qpu(df, col,
                                f'{label} {stat_label} Over Time by QPU',
                                f'{label} {stat_label}',
                                f'{out}/{col}.png')

    # ── 3. All individual percentile lines ────────────────────────────────
    print('\n── Individual percentile plots ───────────────────────────────')
    pct_labels = {'p25': '25th Pctl', 'p75': '75th Pctl',
                  'p90': '90th Pctl', 'p95': '95th Pctl', 'p99': '99th Pctl'}
    for et, label in ERROR_LABELS.items():
        for p, plabel in pct_labels.items():
            col = f'{et}_{p}'
            plot_metric_per_qpu(df, col,
                                f'{label} {plabel} Over Time by QPU',
                                f'{label} {plabel}',
                                f'{out}/{col}.png')

    # ── 4. Percentile fan charts per QPU ──────────────────────────────────
    print('\n── Percentile fan charts ─────────────────────────────────────')
    for et in ERROR_TYPES:
        plot_percentile_fan(df, et, out)

    # ── 5. Error ranking heatmap ──────────────────────────────────────────
    print('\n── Error ranking heatmap ─────────────────────────────────────')
    plot_error_ranking_heatmap(df, f'{out}/error_ranking_heatmap.png')

    # ── 6. Calibration staleness ──────────────────────────────────────────
    print('\n── Calibration staleness ─────────────────────────────────────')
    plot_calibration_staleness(df, f'{out}/calibration_staleness.png')

    # ── 7. Regional comparison ────────────────────────────────────────────
    print('\n── Regional comparison ───────────────────────────────────────')
    plot_regional_comparison(df, out)

    print('\n' + '=' * 65)
    print(f'✓ All plots generated in "{out}/"')
    print('=' * 65)


if __name__ == '__main__':
    main()
