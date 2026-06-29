"""
Comparison script: vqe_n4 on ibm_fez (e2e_run_vqe) vs ibm_marrakesh (e2e_final_runs_without_profiler).

Key context:
  - ibm_fez had worse hardware state (lower unmitigated fidelity, lower layout_metrics ESP)
  - ibm_fez had extremely large wait times inside pec_mitiq execution (~85 min vs ~15 min)
  - ibm_marrakesh had no unmitigated_result.json (REM result used as baseline proxy)

Generates: outputs/plots/vqe_n4_fez_vs_marrakesh_*.png

Usage:
    python scripts/compare_vqe_n4_fez_vs_marrakesh.py
"""

import json
import os
import math
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore")

# ─── Paths & Config ───────────────────────────────────────────────────────────

FEZ_DIR  = "data/relevant_exp/e2e_run_vqe/ibm_fez/vqe_n4"
MRK_DIR  = "data/relevant_exp/e2e_final_runs_without_profiler/ibm_marrakesh/vqe_n4"
OUT_DIR  = "outputs/plots"
os.makedirs(OUT_DIR, exist_ok=True)

TECHNIQUE_PALETTE = {
    "unmitigated":             "#6b7280",
    "readout_error_mitigated": "#f59e0b",
    "zne_ibm":                 "#3b82f6",
    "zne_mitiq":               "#06b6d4",
    "pec_ibm":                 "#10b981",
    "pec_mitiq":               "#ef4444",
}

TECHNIQUE_LABELS = {
    "unmitigated":             "Unmitigated",
    "readout_error_mitigated": "Readout-EM",
    "zne_ibm":                 "ZNE (IBM)",
    "zne_mitiq":               "ZNE (Mitiq)",
    "pec_ibm":                 "PEC (IBM)",
    "pec_mitiq":               "PEC (Mitiq)",
}

TECHNIQUES = list(TECHNIQUE_LABELS.keys())

HARDWARE_COLORS = {
    "ibm_fez":       "#dc2626",   # red — bad hardware
    "ibm_marrakesh": "#2563eb",   # blue — good hardware
}

HARDWARE_LABELS = {
    "ibm_fez":       "ibm_fez (worse HW state)",
    "ibm_marrakesh": "ibm_marrakesh (better HW state)",
}

# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_json(path):
    with open(path) as f:
        return json.load(f)


def _layout_metrics(d):
    bd = d["backend_data"]
    if isinstance(bd, list):
        bd = bd[0]
    return bd["layout_metrics"]


def _num_shots(d):
    return d["quantum_usage_data"]["num_shots"]


def _exec_wait_s(d):
    """Return wall-clock seconds spent waiting on quantum execution, or None."""
    etm = d.get("execution_time_milestones", {})
    if "start_executions" in etm and "end_executions" in etm:
        return etm["end_executions"] - etm["start_executions"]
    return None


def _quantum_seconds_actual(d):
    return d["quantum_usage_data"]["actual"]["quantum_seconds"]


def _pec_ibm_noise_overhead(d):
    r = d["quantum_usage_data"]["metadata"]["resilience"]
    return r["layer_noise"]["noise_overhead"]


def _pec_ibm_per_layer_overheads(d):
    r = d["quantum_usage_data"]["metadata"]["resilience"]
    return r["layer_noise"]["unique_mitigated_layers_noise_overhead"]


def load_run(base_dir):
    """Load all available technique results from a directory."""
    results = {}
    for tech in TECHNIQUES:
        path = os.path.join(base_dir, f"{tech}_result.json")
        if os.path.exists(path):
            results[tech] = load_json(path)
    return results


fez = load_run(FEZ_DIR)
mrk = load_run(MRK_DIR)

# ibm_marrakesh has no unmitigated_result.json — use readout_error_mitigated raw_value
# as the unmitigated proxy (its raw_value field is the pre-mitigation expectation value)
# We note this explicitly in the plots.
MRK_NO_UNMIT = "unmitigated" not in mrk


def fidelity(run, tech):
    if tech not in run:
        return None
    return run[tech].get("mitigated_fidelity")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def savefig(name):
    path = os.path.join(OUT_DIR, f"vqe_n4_fez_vs_mrk_{name}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved → {path}")


def hw_legend_handles():
    return [
        mpatches.Patch(color=HARDWARE_COLORS["ibm_fez"],       label=HARDWARE_LABELS["ibm_fez"]),
        mpatches.Patch(color=HARDWARE_COLORS["ibm_marrakesh"], label=HARDWARE_LABELS["ibm_marrakesh"]),
    ]


# ─── Plot 1: Fidelity Comparison — side-by-side bars ──────────────────────────

def plot_fidelity_comparison():
    """Bar chart of mitigated_fidelity for every technique, both hardware runs."""
    techs = [t for t in TECHNIQUES if t in fez or t in mrk]

    fez_fids  = [fidelity(fez, t) for t in techs]
    mrk_fids  = [fidelity(mrk, t) for t in techs]

    x = np.arange(len(techs))
    w = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))

    bars_fez = ax.bar(x - w/2, fez_fids, w, color=HARDWARE_COLORS["ibm_fez"],
                      alpha=0.85, label=HARDWARE_LABELS["ibm_fez"])
    bars_mrk = ax.bar(x + w/2, [v if v is not None else 0 for v in mrk_fids], w,
                      color=HARDWARE_COLORS["ibm_marrakesh"], alpha=0.85,
                      label=HARDWARE_LABELS["ibm_marrakesh"])

    # Annotate values
    for bar, val in zip(bars_fez, fez_fids):
        if val is not None:
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.008, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8, color=HARDWARE_COLORS["ibm_fez"], fontweight="bold")

    for bar, val in zip(bars_mrk, mrk_fids):
        if val is not None:
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.008, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8, color=HARDWARE_COLORS["ibm_marrakesh"], fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width()/2, 0.02, "N/A",
                    ha="center", va="bottom", fontsize=8, color="#9ca3af")

    # Mark pec_mitiq < unmitigated on fez
    pec_mitiq_idx = techs.index("pec_mitiq")
    unmit_idx = techs.index("unmitigated")
    unmit_fez = fez_fids[unmit_idx]
    pec_mitiq_fez = fez_fids[pec_mitiq_idx]
    ax.annotate("worse than\nunmitigated!",
                xy=(x[pec_mitiq_idx] - w/2, pec_mitiq_fez),
                xytext=(x[pec_mitiq_idx] - w/2 - 0.6, pec_mitiq_fez - 0.15),
                arrowprops=dict(arrowstyle="->", color="#dc2626"),
                fontsize=8, color="#dc2626")

    ax.axhline(1.0, color="#9ca3af", linestyle="--", linewidth=0.8, label="Ideal fidelity = 1.0")
    ax.set_xticks(x)
    ax.set_xticklabels([TECHNIQUE_LABELS[t] for t in techs], rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Mitigated Fidelity", fontsize=11)
    ax.set_title("vqe_n4 — Fidelity by Technique: ibm_fez vs ibm_marrakesh", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    savefig("fidelity_comparison")


# ─── Plot 2: Fidelity gain over unmitigated ───────────────────────────────────

def plot_fidelity_gain():
    """
    Delta-fidelity relative to the unmitigated baseline for each technique.
    Negative means mitigation made things *worse*.
    ibm_marrakesh uses readout_error_mitigated raw_value as unmitigated proxy.
    """
    # Baselines
    fez_baseline  = fidelity(fez, "unmitigated")            # 0.4365
    mrk_baseline  = mrk["readout_error_mitigated"]["quantum_usage_data"]["metadata"]["shots"] and \
                    fez.get("unmitigated") and True  # just checking
    # marrakesh: use the raw_value of rem as unmitigated proxy
    mrk_baseline  = mrk["readout_error_mitigated"].get("raw_value", None)
    # raw_value of rem is the actual unmitigated EV before REM is applied
    # For marrakesh rem: raw=0.91, fidelity=0.91 → same (REM barely changed it)
    # use fidelity of unmitigated proxy from rem raw_value
    mrk_unmit_fidelity = mrk["readout_error_mitigated"].get("raw_value", None)  # 0.91

    mitigation_techs = [t for t in TECHNIQUES if t != "unmitigated"]

    fez_gains  = []
    mrk_gains  = []
    for t in mitigation_techs:
        fez_f = fidelity(fez, t)
        mrk_f = fidelity(mrk, t)
        fez_gains.append(fez_f - fez_baseline if fez_f is not None else None)
        mrk_gains.append(mrk_f - mrk_unmit_fidelity if mrk_f is not None else None)

    x = np.arange(len(mitigation_techs))
    w = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))

    def bar_color(val, hw):
        base = HARDWARE_COLORS[hw]
        if val is not None and val < 0:
            return "#fca5a5" if hw == "ibm_fez" else "#93c5fd"
        return HARDWARE_COLORS[hw]

    for i, (t, gf, gm) in enumerate(zip(mitigation_techs, fez_gains, mrk_gains)):
        ax.bar(i - w/2, gf if gf is not None else 0,
               w, color=bar_color(gf, "ibm_fez"), alpha=0.85,
               label=HARDWARE_LABELS["ibm_fez"] if i == 0 else "")
        ax.bar(i + w/2, gm if gm is not None else 0,
               w, color=bar_color(gm, "ibm_marrakesh"), alpha=0.85,
               label=HARDWARE_LABELS["ibm_marrakesh"] if i == 0 else "")
        if gf is not None:
            ax.text(i - w/2, gf + (0.005 if gf >= 0 else -0.025),
                    f"{gf:+.3f}", ha="center", va="bottom" if gf >= 0 else "top",
                    fontsize=8, fontweight="bold", color=HARDWARE_COLORS["ibm_fez"])
        if gm is not None:
            ax.text(i + w/2, gm + (0.005 if gm >= 0 else -0.025),
                    f"{gm:+.3f}", ha="center", va="bottom" if gm >= 0 else "top",
                    fontsize=8, fontweight="bold", color=HARDWARE_COLORS["ibm_marrakesh"])

    ax.axhline(0, color="#374151", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([TECHNIQUE_LABELS[t] for t in mitigation_techs], rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Δ Fidelity vs Unmitigated", fontsize=11)
    ax.set_title("vqe_n4 — Fidelity Gain over Unmitigated Baseline\n"
                 "(ibm_marrakesh baseline = REM raw_value = 0.91)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    # Annotate pec_mitiq regression on fez
    pm_idx = mitigation_techs.index("pec_mitiq")
    ax.annotate("PEC (Mitiq) regressed\non bad hardware!",
                xy=(pm_idx - w/2, fez_gains[pm_idx]),
                xytext=(pm_idx - w/2 - 1.0, fez_gains[pm_idx] - 0.08),
                arrowprops=dict(arrowstyle="->", color="#dc2626"),
                fontsize=8, color="#dc2626")
    fig.tight_layout()
    savefig("fidelity_gain")


# ─── Plot 3: Shot Count Comparison ────────────────────────────────────────────

def plot_shot_counts():
    """Compare num_shots used by each technique across both hardware runs."""
    techs = [t for t in TECHNIQUES if t in fez or t in mrk]

    fez_shots = [_num_shots(fez[t]) if t in fez else None for t in techs]
    mrk_shots = [_num_shots(mrk[t]) if t in mrk else None for t in techs]

    max_pec_shots = 100 * 4096  # 100 overhead × 4096 base shots

    x = np.arange(len(techs))
    w = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(x - w/2, fez_shots, w, color=HARDWARE_COLORS["ibm_fez"],
           alpha=0.85, label=HARDWARE_LABELS["ibm_fez"])
    ax.bar(x + w/2, [v if v is not None else 0 for v in mrk_shots], w,
           color=HARDWARE_COLORS["ibm_marrakesh"], alpha=0.85,
           label=HARDWARE_LABELS["ibm_marrakesh"])

    ax.axhline(max_pec_shots, color="#dc2626", linestyle="--", linewidth=1.2,
               label=f"PEC IBM max overhead cap ({max_pec_shots:,} shots)")

    for i, (sf, sm) in enumerate(zip(fez_shots, mrk_shots)):
        if sf is not None:
            ax.text(x[i] - w/2, sf + 2000, f"{sf:,}", ha="center", va="bottom",
                    fontsize=7.5, color=HARDWARE_COLORS["ibm_fez"], fontweight="bold", rotation=45)
        if sm is not None:
            ax.text(x[i] + w/2, sm + 2000, f"{sm:,}", ha="center", va="bottom",
                    fontsize=7.5, color=HARDWARE_COLORS["ibm_marrakesh"], fontweight="bold", rotation=45)

    ax.set_xticks(x)
    ax.set_xticklabels([TECHNIQUE_LABELS[t] for t in techs], rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Number of Shots", fontsize=11)
    ax.set_title("vqe_n4 — Shots Used per Technique\n"
                 "PEC (IBM) on fez used 15,744 vs 6,144 on marrakesh — but neither hit the max cap",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max_pec_shots * 1.15)
    fig.tight_layout()
    savefig("shot_counts")


# ─── Plot 4: PEC IBM — Noise Overhead Breakdown ───────────────────────────────

def plot_pec_noise_overhead():
    """
    Compare per-layer noise overheads for PEC (IBM) between the two runs.
    ibm_fez has much higher per-layer overheads, showing worse hardware noise.
    Also shows total noise overhead and resulting shots used vs cap.
    """
    fez_per_layer  = _pec_ibm_per_layer_overheads(fez["pec_ibm"])
    mrk_per_layer  = _pec_ibm_per_layer_overheads(mrk["pec_ibm"])
    fez_total      = _pec_ibm_noise_overhead(fez["pec_ibm"])
    mrk_total      = _pec_ibm_noise_overhead(mrk["pec_ibm"])
    fez_shots_used = _num_shots(fez["pec_ibm"])
    mrk_shots_used = _num_shots(mrk["pec_ibm"])
    max_shots      = 100 * 4096

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: per-layer overheads
    ax = axes[0]
    n_layers = max(len(fez_per_layer), len(mrk_per_layer))
    x = np.arange(n_layers)
    w = 0.35
    ax.bar(x - w/2, fez_per_layer, w, color=HARDWARE_COLORS["ibm_fez"],
           alpha=0.85, label="ibm_fez")
    ax.bar(x[:len(mrk_per_layer)] + w/2, mrk_per_layer, w,
           color=HARDWARE_COLORS["ibm_marrakesh"], alpha=0.85, label="ibm_marrakesh")
    for i, (vf, vm) in enumerate(zip(fez_per_layer, mrk_per_layer)):
        ax.text(i - w/2, vf + 0.001, f"{vf:.4f}", ha="center", va="bottom", fontsize=8,
                color=HARDWARE_COLORS["ibm_fez"])
        ax.text(i + w/2, vm + 0.001, f"{vm:.4f}", ha="center", va="bottom", fontsize=8,
                color=HARDWARE_COLORS["ibm_marrakesh"])
    ax.set_xlabel("Unique Layer Index", fontsize=10)
    ax.set_ylabel("Per-Layer Noise Overhead", fontsize=10)
    ax.set_title("PEC (IBM) — Per-Layer Noise Overhead\n(higher = noisier layer)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Layer {i}" for i in range(n_layers)])

    # Right: total overhead, shots used vs cap
    ax2 = axes[1]
    categories = ["Total\nNoise Overhead", "Shots Used\n(÷ 1000)", "Max Cap Shots\n(÷ 1000)"]
    fez_vals = [fez_total, fez_shots_used / 1000, max_shots / 1000]
    mrk_vals = [mrk_total, mrk_shots_used / 1000, max_shots / 1000]

    x2 = np.arange(len(categories))
    b_fez = ax2.bar(x2 - w/2, fez_vals, w, color=HARDWARE_COLORS["ibm_fez"], alpha=0.85, label="ibm_fez")
    b_mrk = ax2.bar(x2 + w/2, mrk_vals, w, color=HARDWARE_COLORS["ibm_marrakesh"], alpha=0.85, label="ibm_marrakesh")

    for bar, val in zip(b_fez, fez_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.2f}" if val < 50 else f"{val:.0f}k",
                 ha="center", va="bottom", fontsize=9, color=HARDWARE_COLORS["ibm_fez"], fontweight="bold")
    for bar, val in zip(b_mrk, mrk_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.2f}" if val < 50 else f"{val:.0f}k",
                 ha="center", va="bottom", fontsize=9, color=HARDWARE_COLORS["ibm_marrakesh"], fontweight="bold")

    ax2.axhline(max_shots / 1000, color="#9ca3af", linestyle="--", linewidth=0.8, label="Max cap")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(categories, fontsize=10)
    ax2.set_title("PEC (IBM) — Total Overhead & Shots\n(Neither run hit the max-overhead cap)", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("vqe_n4 — PEC (IBM) Noise Analysis: ibm_fez vs ibm_marrakesh", fontsize=13, fontweight="bold")
    fig.tight_layout()
    savefig("pec_ibm_noise_overhead")


# ─── Plot 5: Execution Wait Time (all techniques with milestones) ─────────────

def plot_execution_wait_times():
    """
    Wall-clock time spent inside the 'executions' phase for techniques that
    have start_executions / end_executions milestones.
    Only pec_mitiq and zne_mitiq (mitiq-based) have these milestones.
    """
    milestone_techs = ["zne_mitiq", "pec_mitiq"]

    fez_waits = [_exec_wait_s(fez[t]) if t in fez else None for t in milestone_techs]
    mrk_waits = [_exec_wait_s(mrk[t]) if t in mrk else None for t in milestone_techs]
    fez_total = [fez[t]["execution_time_milestones"]["total"] if t in fez else None for t in milestone_techs]
    mrk_total = [mrk[t]["execution_time_milestones"]["total"] if t in mrk else None for t in milestone_techs]

    x = np.arange(len(milestone_techs))
    w = 0.2

    fig, ax = plt.subplots(figsize=(9, 5))

    # Stacked: other time (total - wait) and wait time
    for i, t in enumerate(milestone_techs):
        fez_w = fez_waits[i] or 0
        fez_t = fez_total[i] or 0
        fez_other = fez_t - fez_w

        mrk_w = mrk_waits[i] or 0
        mrk_t = mrk_total[i] or 0
        mrk_other = mrk_t - mrk_w

        ax.bar(i - w*1.1, fez_other, w*2, color=HARDWARE_COLORS["ibm_fez"], alpha=0.4,
               label="ibm_fez overhead" if i == 0 else "")
        ax.bar(i - w*1.1, fez_w, w*2, bottom=fez_other, color=HARDWARE_COLORS["ibm_fez"], alpha=0.9,
               label="ibm_fez execution wait" if i == 0 else "")

        ax.bar(i + w*1.1, mrk_other, w*2, color=HARDWARE_COLORS["ibm_marrakesh"], alpha=0.4,
               label="ibm_marrakesh overhead" if i == 0 else "")
        ax.bar(i + w*1.1, mrk_w, w*2, bottom=mrk_other, color=HARDWARE_COLORS["ibm_marrakesh"], alpha=0.9,
               label="ibm_marrakesh execution wait" if i == 0 else "")

        ax.text(i - w*1.1, fez_t + 30, f"wait={fez_w:.0f}s\ntotal={fez_t:.0f}s",
                ha="center", va="bottom", fontsize=8, color=HARDWARE_COLORS["ibm_fez"])
        ax.text(i + w*1.1, mrk_t + 30, f"wait={mrk_w:.0f}s\ntotal={mrk_t:.0f}s",
                ha="center", va="bottom", fontsize=8, color=HARDWARE_COLORS["ibm_marrakesh"])

    ax.set_xticks(x)
    ax.set_xticklabels([TECHNIQUE_LABELS[t] for t in milestone_techs], fontsize=12)
    ax.set_ylabel("Time (seconds)", fontsize=11)
    ax.set_title("vqe_n4 — Execution Wait Time (Miliq-based techniques)\n"
                 "PEC (Mitiq) on ibm_fez waited ~85 min for jobs — ~5.5× longer than ibm_marrakesh",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    savefig("execution_wait_times")


# ─── Plot 6: Hardware State — Layout Metrics ──────────────────────────────────

def plot_hardware_state():
    """
    Compare backend layout metrics (Expected Success Probability, Circuit Weighted
    Avg Error) from the unmitigated / first available result for each hardware.
    All techniques on the same hardware share the same layout metrics snapshot.
    """
    # Use pec_ibm (available on both) for layout metrics
    fez_lm  = _layout_metrics(fez["pec_ibm"])
    mrk_lm  = _layout_metrics(mrk["pec_ibm"])

    metrics = {
        "Expected Success\nProbability (ESP)":        ("expected_success_probability",  "higher is better"),
        "Circuit Weighted\nAvg Error":                ("circuit_weighted_avg_error",     "lower is better"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    for ax, (label, (key, note)) in zip(axes, metrics.items()):
        fez_v = fez_lm[key]
        mrk_v = mrk_lm[key]
        bars = ax.bar(["ibm_fez\n(bad state)", "ibm_marrakesh\n(good state)"],
                      [fez_v, mrk_v],
                      color=[HARDWARE_COLORS["ibm_fez"], HARDWARE_COLORS["ibm_marrakesh"]],
                      alpha=0.85, width=0.4)
        for bar, val in zip(bars, [fez_v, mrk_v]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
                    f"{val:.5f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_title(f"{label}\n({note})", fontsize=11)
        ax.set_ylabel(key.replace("_", " ").title(), fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("vqe_n4 — Hardware Layout Metrics at Time of Execution",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    savefig("hardware_state")


# ─── Plot 7: ZNE Comparison — IBM vs Mitiq sensitivity to hardware state ───────

def plot_zne_hw_sensitivity():
    """
    ZNE (IBM) vs ZNE (Mitiq) fidelity on both hardware runs.
    The key insight: on bad hardware (fez), ZNE (Mitiq) gains far more than ZNE (IBM).
    ZNE (Mitiq) uses more scale factors and shot budget, ZNE (IBM) is more conservative.
    """
    techs = ["unmitigated", "zne_ibm", "zne_mitiq"]

    # marrakesh: use rem raw_value as unmitigated proxy
    mrk_unmit = mrk["readout_error_mitigated"].get("raw_value", None)

    fez_fids = [fidelity(fez, t) for t in techs]
    mrk_fids = [mrk_unmit if t == "unmitigated" else fidelity(mrk, t) for t in techs]

    x = np.arange(len(techs))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(x - w/2, fez_fids, w, color=HARDWARE_COLORS["ibm_fez"],
           alpha=0.85, label=HARDWARE_LABELS["ibm_fez"])
    ax.bar(x + w/2, mrk_fids, w, color=HARDWARE_COLORS["ibm_marrakesh"],
           alpha=0.85, label=HARDWARE_LABELS["ibm_marrakesh"])

    for xi, (ff, mf) in enumerate(zip(fez_fids, mrk_fids)):
        if ff is not None:
            ax.text(xi - w/2, ff + 0.01, f"{ff:.3f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color=HARDWARE_COLORS["ibm_fez"])
        if mf is not None:
            ax.text(xi + w/2, mf + 0.01, f"{mf:.3f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color=HARDWARE_COLORS["ibm_marrakesh"])

    # Annotate ZNE gains on fez
    fez_zne_ibm_gain   = fez_fids[1] - fez_fids[0]
    fez_zne_mitiq_gain = fez_fids[2] - fez_fids[0]
    mrk_zne_ibm_gain   = mrk_fids[1] - mrk_fids[0]
    mrk_zne_mitiq_gain = mrk_fids[2] - mrk_fids[0]

    ax.annotate(f"Δ={fez_zne_ibm_gain:+.3f}",
                xy=(1 - w/2, fez_fids[1]), xytext=(1 - w/2 - 0.4, fez_fids[1] + 0.05),
                arrowprops=dict(arrowstyle="->", color=HARDWARE_COLORS["ibm_fez"], lw=1.2),
                fontsize=8, color=HARDWARE_COLORS["ibm_fez"])
    ax.annotate(f"Δ={fez_zne_mitiq_gain:+.3f}",
                xy=(2 - w/2, fez_fids[2]), xytext=(2 - w/2 - 0.5, fez_fids[2] + 0.05),
                arrowprops=dict(arrowstyle="->", color=HARDWARE_COLORS["ibm_fez"], lw=1.2),
                fontsize=8, color=HARDWARE_COLORS["ibm_fez"])
    ax.annotate(f"Δ={mrk_zne_mitiq_gain:+.3f}",
                xy=(2 + w/2, mrk_fids[2]), xytext=(2 + w/2 + 0.1, mrk_fids[2] + 0.03),
                arrowprops=dict(arrowstyle="->", color=HARDWARE_COLORS["ibm_marrakesh"], lw=1.2),
                fontsize=8, color=HARDWARE_COLORS["ibm_marrakesh"])

    ax.axhline(1.0, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Unmitigated\n(baseline)", "ZNE (IBM)", "ZNE (Mitiq)"], fontsize=11)
    ax.set_ylabel("Fidelity", fontsize=11)
    ax.set_title("vqe_n4 — ZNE: IBM vs Mitiq on Good vs Bad Hardware\n"
                 "On bad hardware, ZNE (Mitiq) gains much more than ZNE (IBM)",
                 fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.2)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    savefig("zne_hw_sensitivity")


# ─── Plot 8: Total Wall-Clock Time per Technique ──────────────────────────────

def plot_total_runtime():
    """Total wall-clock time for each technique on both hardware runs."""
    techs = [t for t in TECHNIQUES if t in fez or t in mrk]

    fez_times = [fez[t]["execution_time_milestones"]["total"] if t in fez else None for t in techs]
    mrk_times = [mrk[t]["execution_time_milestones"]["total"] if t in mrk else None for t in techs]

    x = np.arange(len(techs))
    w = 0.35

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(x - w/2, fez_times, w, color=HARDWARE_COLORS["ibm_fez"],
           alpha=0.85, label=HARDWARE_LABELS["ibm_fez"])
    ax.bar(x + w/2, [v or 0 for v in mrk_times], w,
           color=HARDWARE_COLORS["ibm_marrakesh"], alpha=0.85,
           label=HARDWARE_LABELS["ibm_marrakesh"])

    for i, (tf, tm) in enumerate(zip(fez_times, mrk_times)):
        if tf is not None:
            ax.text(x[i] - w/2, tf + 20, f"{tf:.0f}s", ha="center", va="bottom",
                    fontsize=8, color=HARDWARE_COLORS["ibm_fez"], fontweight="bold", rotation=45)
        if tm is not None:
            ax.text(x[i] + w/2, tm + 20, f"{tm:.0f}s", ha="center", va="bottom",
                    fontsize=8, color=HARDWARE_COLORS["ibm_marrakesh"], fontweight="bold", rotation=45)

    # Annotate PEC IBM on fez
    pec_ibm_idx = techs.index("pec_ibm")
    ax.annotate("PEC (IBM) on fez took\n37 min (vs 5 min on mrk)\nfor same max_overhead cap",
                xy=(x[pec_ibm_idx] - w/2, fez_times[pec_ibm_idx]),
                xytext=(x[pec_ibm_idx] - 1.2, fez_times[pec_ibm_idx] - 600),
                arrowprops=dict(arrowstyle="->", color="#dc2626"),
                fontsize=8, color="#dc2626")

    ax.set_xticks(x)
    ax.set_xticklabels([TECHNIQUE_LABELS[t] for t in techs], rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Total Wall-Clock Time (seconds)", fontsize=11)
    ax.set_title("vqe_n4 — Total Runtime per Technique", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    savefig("total_runtime")


# ─── Plot 9: Quantum Seconds — Estimated vs Actual ────────────────────────────

def plot_quantum_seconds():
    """
    Estimated vs actual quantum seconds for each technique.
    Highlights large discrepancies (estimation quality) and compares across hardware.
    """
    def get_qs(run, tech):
        if tech not in run:
            return None, None
        d = run[tech]
        est = d["quantum_usage_data"]["estimation"]["quantum_seconds"]
        act = d["quantum_usage_data"]["actual"]["quantum_seconds"]
        return est, act

    techs = [t for t in TECHNIQUES if t in fez or t in mrk]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    for ax, (label, run) in zip(axes, [("ibm_fez", fez), ("ibm_marrakesh", mrk)]):
        est_vals = []
        act_vals = []
        valid_techs = []
        for t in techs:
            if t not in run:
                continue
            e, a = get_qs(run, t)
            if e is not None:
                est_vals.append(e)
                act_vals.append(float(a) if a is not None else 0)
                valid_techs.append(t)

        x = np.arange(len(valid_techs))
        w = 0.35
        b_est = ax.bar(x - w/2, est_vals, w, color="#93c5fd", alpha=0.85, label="Estimated")
        b_act = ax.bar(x + w/2, act_vals, w, color=HARDWARE_COLORS[f"ibm_{label.split('_')[1]}"],
                       alpha=0.85, label="Actual")

        for xi, (e, a) in enumerate(zip(est_vals, act_vals)):
            ax.text(xi - w/2, e + 1, f"{e:.1f}", ha="center", va="bottom", fontsize=7.5, color="#1d4ed8")
            ax.text(xi + w/2, a + 1, f"{a:.0f}", ha="center", va="bottom", fontsize=7.5,
                    color=HARDWARE_COLORS[f"ibm_{label.split('_')[1]}"])

        ax.set_xticks(x)
        ax.set_xticklabels([TECHNIQUE_LABELS[t] for t in valid_techs], rotation=20, ha="right", fontsize=9)
        ax.set_ylabel("Quantum Seconds", fontsize=10)
        ax.set_title(f"{label}\n(Estimated vs Actual Quantum Seconds)", fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("vqe_n4 — Quantum Seconds: Estimated vs Actual", fontsize=13, fontweight="bold")
    fig.tight_layout()
    savefig("quantum_seconds")


# ─── Plot 10: Summary — Fidelity vs Cost (shots) scatter ──────────────────────

def plot_fidelity_vs_cost():
    """
    Scatter: mitigated_fidelity vs num_shots used.
    Each technique is a point; hardware runs are differentiated by marker.
    Ideal: top-left (high fidelity, low shots).
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    markers = {"ibm_fez": "^", "ibm_marrakesh": "o"}

    for hw_label, run in [("ibm_fez", fez), ("ibm_marrakesh", mrk)]:
        for tech in TECHNIQUES:
            if tech not in run:
                continue
            fid   = fidelity(run, tech)
            shots = _num_shots(run[tech])
            if fid is None:
                continue
            ax.scatter(shots, fid,
                       color=TECHNIQUE_PALETTE.get(tech, "#9ca3af"),
                       marker=markers[hw_label],
                       s=140, zorder=5,
                       edgecolors=HARDWARE_COLORS[hw_label], linewidths=1.5)
            offset_y = 0.012 if hw_label == "ibm_fez" else -0.022
            ax.annotate(f"{TECHNIQUE_LABELS[tech]}\n({hw_label.split('_')[1]})",
                        xy=(shots, fid),
                        xytext=(shots * 1.05, fid + offset_y),
                        fontsize=7.5, color=TECHNIQUE_PALETTE.get(tech, "#9ca3af"),
                        arrowprops=dict(arrowstyle="-", color="#d1d5db", lw=0.5))

    # Legend for hardware
    for hw_label in ["ibm_fez", "ibm_marrakesh"]:
        ax.scatter([], [], marker=markers[hw_label], color="#9ca3af", s=100,
                   edgecolors=HARDWARE_COLORS[hw_label], linewidths=1.5,
                   label=HARDWARE_LABELS[hw_label])
    # Legend for techniques
    for tech in TECHNIQUES:
        ax.scatter([], [], color=TECHNIQUE_PALETTE.get(tech, "#9ca3af"),
                   marker="s", s=80, label=TECHNIQUE_LABELS[tech])

    ax.set_xscale("log")
    ax.set_xlabel("Shots Used (log scale)", fontsize=11)
    ax.set_ylabel("Mitigated Fidelity", fontsize=11)
    ax.set_title("vqe_n4 — Fidelity vs Shot Cost\n"
                 "Top-left is ideal: high fidelity at low shot cost",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2, loc="lower right")
    ax.set_ylim(0.35, 1.15)
    ax.axhline(1.0, color="#9ca3af", linestyle="--", linewidth=0.8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    savefig("fidelity_vs_cost")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Generating vqe_n4 ibm_fez vs ibm_marrakesh comparison plots...")
    print()

    # Summarise key numbers
    print("─── Key Data Summary ──────────────────────────────────────────────")
    print(f"{'Metric':<45} {'ibm_fez':>12} {'ibm_marrakesh':>15}")
    print("─" * 75)

    fez_lm = _layout_metrics(fez["pec_ibm"])
    mrk_lm = _layout_metrics(mrk["pec_ibm"])
    print(f"{'Expected Success Probability (ESP)':<45} {fez_lm['expected_success_probability']:>12.4f} {mrk_lm['expected_success_probability']:>15.4f}")
    print(f"{'Circuit Weighted Avg Error':<45} {fez_lm['circuit_weighted_avg_error']:>12.6f} {mrk_lm['circuit_weighted_avg_error']:>15.6f}")
    print()

    for tech in TECHNIQUES:
        if tech not in fez and tech not in mrk:
            continue
        ff = fidelity(fez, tech)
        mf = fidelity(mrk, tech)
        fs = _num_shots(fez[tech]) if tech in fez else None
        ms = _num_shots(mrk[tech]) if tech in mrk else None
        ff_s = f"{ff:.4f}" if ff is not None else "N/A"
        mf_s = f"{mf:.4f}" if mf is not None else "N/A"
        fs_s = f"{fs:,}" if fs is not None else "N/A"
        ms_s = f"{ms:,}" if ms is not None else "N/A"
        print(f"{'[' + TECHNIQUE_LABELS.get(tech, tech) + '] fidelity':<45} {ff_s:>12} {mf_s:>15}")
        print(f"{'[' + TECHNIQUE_LABELS.get(tech, tech) + '] shots':<45} {fs_s:>12} {ms_s:>15}")

    print()
    print(f"{'PEC (IBM) noise overhead (total)':<45} {_pec_ibm_noise_overhead(fez['pec_ibm']):>12.4f} {_pec_ibm_noise_overhead(mrk['pec_ibm']):>15.4f}")
    print(f"{'PEC (Mitiq) execution wait (s)':<45} {_exec_wait_s(fez['pec_mitiq']):>12.0f} {_exec_wait_s(mrk['pec_mitiq']):>15.0f}")
    print(f"{'ZNE (Mitiq) execution wait (s)':<45} {_exec_wait_s(fez['zne_mitiq']):>12.0f} {_exec_wait_s(mrk['zne_mitiq']):>15.0f}")
    print()

    print("─── Inferences ────────────────────────────────────────────────────")
    fez_unmit = fidelity(fez, "unmitigated")
    mrk_unmit_proxy = mrk["readout_error_mitigated"]["raw_value"]

    pec_ibm_gain_fez = fidelity(fez, "pec_ibm") - fez_unmit
    pec_ibm_gain_mrk = fidelity(mrk, "pec_ibm") - mrk_unmit_proxy
    zne_ibm_gain_fez = fidelity(fez, "zne_ibm") - fez_unmit
    zne_mit_gain_fez = fidelity(fez, "zne_mitiq") - fez_unmit
    zne_ibm_gain_mrk = fidelity(mrk, "zne_ibm") - mrk_unmit_proxy
    zne_mit_gain_mrk = fidelity(mrk, "zne_mitiq") - mrk_unmit_proxy
    pec_mit_regress  = fidelity(fez, "pec_mitiq") - fez_unmit

    print(f"[1] PEC (Mitiq) regressed on fez by {pec_mit_regress:+.4f} fidelity points — WORSE than unmitigated.")
    print(f"    Execution wait was {_exec_wait_s(fez['pec_mitiq']):.0f}s; hardware drift likely invalidated sampled circuits.")
    print(f"[2] PEC (IBM) still gained {pec_ibm_gain_fez:+.4f} on fez (vs {pec_ibm_gain_mrk:+.4f} on marrakesh),")
    print(f"    suggesting the hardware being bad was NOT the main cause of PEC (Mitiq) failure.")
    print(f"[3] PEC (IBM) used {_num_shots(fez['pec_ibm']):,} shots on fez vs {_num_shots(mrk['pec_ibm']):,} on marrakesh,")
    print(f"    well below the max cap of {100*4096:,} — yet fidelity was similar/plateaued.")
    print(f"[4] ZNE (Mitiq) gained {zne_mit_gain_fez:+.4f} on fez vs {zne_mit_gain_mrk:+.4f} on marrakesh.")
    print(f"    ZNE (IBM) gained only {zne_ibm_gain_fez:+.4f} on fez vs {zne_ibm_gain_mrk:+.4f} on marrakesh.")
    print(f"    On bad hardware, ZNE (Mitiq) extrapolation provides much greater benefit ({zne_mit_gain_fez/zne_ibm_gain_fez:.1f}x more gain than IBM).")
    print(f"[5] PEC (IBM) noise overhead was {_pec_ibm_noise_overhead(fez['pec_ibm']):.4f} on fez vs {_pec_ibm_noise_overhead(mrk['pec_ibm']):.4f} on marrakesh")
    print(f"    — 2.55x higher overhead on bad hardware, confirming significant difference in noise level.")
    print(f"[6] ZNE (Mitiq) execution wait: {_exec_wait_s(fez['zne_mitiq']):.0f}s (fez) vs {_exec_wait_s(mrk['zne_mitiq']):.0f}s (marrakesh).")
    print(f"    ZNE is much less sensitive to wait times since it does not require stationary noise sampling.")
    print()

    print("Generating plots:")
    plot_fidelity_comparison()
    plot_fidelity_gain()
    plot_shot_counts()
    plot_pec_noise_overhead()
    plot_execution_wait_times()
    plot_hardware_state()
    plot_zne_hw_sensitivity()
    plot_total_runtime()
    plot_quantum_seconds()
    plot_fidelity_vs_cost()

    print()
    print("Done. All plots saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
