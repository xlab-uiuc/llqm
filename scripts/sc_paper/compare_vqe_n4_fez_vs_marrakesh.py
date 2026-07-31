"""
Comparison script: vqe_n4 on ibm_fez (e2e_run_vqe) vs ibm_marrakesh (e2e_final_runs_without_profiler).

Key context:
  - ibm_fez had worse hardware state (lower unmitigated fidelity, lower layout_metrics ESP)
  - ibm_fez had extremely large wait times inside pec_mitiq execution (~85 min vs ~15 min)
  - ibm_marrakesh mitigated runs (e2e_final_runs_without_profiler) have no unmitigated_result.json;
    the unmitigated baseline is loaded from the dedicated fallback folder:
      data/relevant_exp/unmitigated_runs_on_marrakesh/ibm_marrakesh/vqe_n4/

Generates: outputs/plots/vqe_n4_fez_vs_marrakesh_*.png

Usage:
    python scripts/compare_vqe_n4_fez_vs_marrakesh.py
"""

import json
import os
import math
import warnings
import glob as _glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore")

# ─── Paths & Config ───────────────────────────────────────────────────────────

FEZ_DIR       = "data/relevant_exp/e2e_run_vqe/ibm_fez/vqe_n4"
MRK_DIR       = "data/relevant_exp/e2e_final_runs_without_profiler/ibm_marrakesh/vqe_n4"
# Unmitigated baseline for ibm_marrakesh lives in a separate dedicated folder.
MRK_UNMIT_DIR = "data/relevant_exp/unmitigated_runs_on_marrakesh/ibm_marrakesh/vqe_n4"
# Resource profiler CSVs (only collected for the ibm_fez run)
PEC_CSV       = "data/relevant_exp/e2e_run_vqe/ibm_fez/vqe_n4/motivational_exp_pec.csv"
ZNE_CSV       = "data/relevant_exp/e2e_run_vqe/ibm_fez/vqe_n4/motivational_exp_zne.csv"
OUT_DIR  = "sc_paper_outputs/plots"
os.makedirs(OUT_DIR, exist_ok=True)

TECHNIQUE_PALETTE = {
    "unmitigated":             "#6b7280",
    "readout_error_mitigated": "#f59e0b",
#    "zne_ibm":                 "#3b82f6",
    "zne_mitiq":               "#06b6d4",
#    "pec_ibm":                 "#10b981",
    "pec_mitiq":               "#ef4444",
}

TECHNIQUE_LABELS = {
    "unmitigated":             "Unmitigated",
    "readout_error_mitigated": "Readout-EM",
#    "zne_ibm":                 "ZNE (IBM)",
    "zne_mitiq":               "ZNE (Mitiq)",
#    "pec_ibm":                 "PEC (IBM)",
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


def load_run(base_dir, fallback_dirs=None):
    """Load all available technique results from base_dir.

    For any technique not found in base_dir, the fallback_dirs (list of paths)
    are searched in order. This is used to pull ibm_marrakesh unmitigated data
    from unmitigated_runs_on_marrakesh when it is absent from the main run folder.
    """
    results = {}
    for tech in TECHNIQUES:
        path = os.path.join(base_dir, f"{tech}_result.json")
        if os.path.exists(path):
            results[tech] = load_json(path)
        elif fallback_dirs:
            for fb in fallback_dirs:
                fb_path = os.path.join(fb, f"{tech}_result.json")
                if os.path.exists(fb_path):
                    results[tech] = load_json(fb_path)
                    break
    return results


fez = load_run(FEZ_DIR)
# ibm_marrakesh mitigated runs have no unmitigated_result.json in their main folder.
# Load it from the dedicated fallback folder so all plots use the real baseline.
mrk = load_run(MRK_DIR, fallback_dirs=[MRK_UNMIT_DIR])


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

    # Mark pec_mitiq < readout-EM on fez
    pec_mitiq_idx = techs.index("pec_mitiq")
    pec_mitiq_fez = fez_fids[pec_mitiq_idx]
    ax.annotate("worse than\nreadout-EM!",
                xy=(x[pec_mitiq_idx] - w/2, pec_mitiq_fez),
                xytext=(x[pec_mitiq_idx] - w/2 - 0.6, pec_mitiq_fez - 0.15),
                arrowprops=dict(arrowstyle="->", color="#000000"),
                fontsize=8, color="#000000")

    # Mark zne_ibm < readout-EM on fez
    #zne_ibm_idx = techs.index("zne_ibm")
    #zne_ibm_fez = fez_fids[zne_ibm_idx]
    #ax.annotate("worse than\nreadout-EM!",
    #            xy=(x[zne_ibm_idx] - w/2, zne_ibm_fez),
    #            xytext=(x[zne_ibm_idx] - w/2 - 0.6, zne_ibm_fez - 0.15),
    #            arrowprops=dict(arrowstyle="->", color="#000000"),
    #            fontsize=8, color="#000000")

    ax.axhline(1.0, color="#9ca3af", linestyle="--", linewidth=0.8, label="Ideal fidelity = 1.0")
    ax.set_xticks(x)
    ax.set_xticklabels([TECHNIQUE_LABELS[t] for t in techs], rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Mitigated Fidelity", fontsize=11)
    ax.set_title("vqe_n4 — Fidelity by Technique: good vs bad hardware", fontsize=13, fontweight="bold")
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
    """
    # Baselines — both hardware runs now have a real unmitigated row.
    fez_baseline       = fidelity(fez, "unmitigated")
    mrk_unmit_fidelity = fidelity(mrk, "unmitigated")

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
    ax.set_title("vqe_n4 — Fidelity Gain over Unmitigated Baseline", fontsize=12, fontweight="bold")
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

#def plot_pec_noise_overhead():
#    """
#    Compare per-layer noise overheads for PEC (IBM) between the two runs.
#    ibm_fez has much higher per-layer overheads, showing worse hardware noise.
#    Also shows total noise overhead and resulting shots used vs cap.
#    """
#    fez_per_layer  = _pec_ibm_per_layer_overheads(fez["pec_ibm"])
#    mrk_per_layer  = _pec_ibm_per_layer_overheads(mrk["pec_ibm"])
#    fez_total      = _pec_ibm_noise_overhead(fez["pec_ibm"])
#    mrk_total      = _pec_ibm_noise_overhead(mrk["pec_ibm"])
#    fez_shots_used = _num_shots(fez["pec_ibm"])
#    mrk_shots_used = _num_shots(mrk["pec_ibm"])
#    max_shots      = 100 * 4096
#
#    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
#
#    # Left: per-layer overheads
#    ax = axes[0]
#    n_layers = max(len(fez_per_layer), len(mrk_per_layer))
#    x = np.arange(n_layers)
#    w = 0.35
#    ax.bar(x - w/2, fez_per_layer, w, color=HARDWARE_COLORS["ibm_fez"],
#           alpha=0.85, label="ibm_fez")
#    ax.bar(x[:len(mrk_per_layer)] + w/2, mrk_per_layer, w,
#           color=HARDWARE_COLORS["ibm_marrakesh"], alpha=0.85, label="ibm_marrakesh")
#    for i, (vf, vm) in enumerate(zip(fez_per_layer, mrk_per_layer)):
#        ax.text(i - w/2, vf + 0.001, f"{vf:.4f}", ha="center", va="bottom", fontsize=8,
#                color=HARDWARE_COLORS["ibm_fez"])
#        ax.text(i + w/2, vm + 0.001, f"{vm:.4f}", ha="center", va="bottom", fontsize=8,
#                color=HARDWARE_COLORS["ibm_marrakesh"])
#    ax.set_xlabel("Unique Layer Index", fontsize=10)
#    ax.set_ylabel("Per-Layer Noise Overhead", fontsize=10)
#    ax.set_title("PEC (IBM) — Per-Layer Noise Overhead\n(higher = noisier layer)", fontsize=11, fontweight="bold")
#    ax.legend(fontsize=9)
#    ax.grid(axis="y", alpha=0.3)
#    ax.set_xticks(x)
#    ax.set_xticklabels([f"Layer {i}" for i in range(n_layers)])
#
#    # Right: total overhead, shots used vs cap
#    ax2 = axes[1]
#    categories = ["Total\nNoise Overhead", "Shots Used\n(÷ 1000)", "Max Cap Shots\n(÷ 1000)"]
#    fez_vals = [fez_total, fez_shots_used / 1000, max_shots / 1000]
#    mrk_vals = [mrk_total, mrk_shots_used / 1000, max_shots / 1000]
#
#    x2 = np.arange(len(categories))
#    b_fez = ax2.bar(x2 - w/2, fez_vals, w, color=HARDWARE_COLORS["ibm_fez"], alpha=0.85, label="ibm_fez")
#    b_mrk = ax2.bar(x2 + w/2, mrk_vals, w, color=HARDWARE_COLORS["ibm_marrakesh"], alpha=0.85, label="ibm_marrakesh")
#
#    for bar, val in zip(b_fez, fez_vals):
#        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
#                 f"{val:.2f}" if val < 50 else f"{val:.0f}k",
#                 ha="center", va="bottom", fontsize=9, color=HARDWARE_COLORS["ibm_fez"], fontweight="bold")
#    for bar, val in zip(b_mrk, mrk_vals):
#        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
#                 f"{val:.2f}" if val < 50 else f"{val:.0f}k",
#                 ha="center", va="bottom", fontsize=9, color=HARDWARE_COLORS["ibm_marrakesh"], fontweight="bold")
#
#    ax2.axhline(max_shots / 1000, color="#9ca3af", linestyle="--", linewidth=0.8, label="Max cap")
#    ax2.set_xticks(x2)
#    ax2.set_xticklabels(categories, fontsize=10)
#    ax2.set_title("PEC (IBM) — Total Overhead & Shots\n(Neither run hit the max-overhead cap)", fontsize=11, fontweight="bold")
#    ax2.legend(fontsize=9)
#    ax2.grid(axis="y", alpha=0.3)
#
#    fig.suptitle("vqe_n4 — PEC (IBM) Noise Analysis: ibm_fez vs ibm_marrakesh", fontsize=13, fontweight="bold")
#    fig.tight_layout()
#    savefig("pec_ibm_noise_overhead")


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

#def plot_hardware_state():
#    """
#    Compare backend layout metrics (Expected Success Probability, Circuit Weighted
#    Avg Error) from the unmitigated / first available result for each hardware.
#    All techniques on the same hardware share the same layout metrics snapshot.
#    """
#    # Use pec_ibm (available on both) for layout metrics
#    fez_lm  = _layout_metrics(fez["pec_ibm"])
#    mrk_lm  = _layout_metrics(mrk["pec_ibm"])
#
#    metrics = {
#        "Expected Success\nProbability (ESP)":        ("expected_success_probability",  "higher is better"),
#        "Circuit Weighted\nAvg Error":                ("circuit_weighted_avg_error",     "lower is better"),
#    }
#
#    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
#
#    for ax, (label, (key, note)) in zip(axes, metrics.items()):
#        fez_v = fez_lm[key]
#        mrk_v = mrk_lm[key]
#        bars = ax.bar(["ibm_fez\n(bad state)", "ibm_marrakesh\n(good state)"],
#                      [fez_v, mrk_v],
#                      color=[HARDWARE_COLORS["ibm_fez"], HARDWARE_COLORS["ibm_marrakesh"]],
#                      alpha=0.85, width=0.4)
#        for bar, val in zip(bars, [fez_v, mrk_v]):
#            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
#                    f"{val:.5f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
#        ax.set_title(f"{label}\n({note})", fontsize=11)
#        ax.set_ylabel(key.replace("_", " ").title(), fontsize=10)
#        ax.grid(axis="y", alpha=0.3)
#
#    fig.suptitle("vqe_n4 — Hardware Layout Metrics at Time of Execution",
#                 fontsize=13, fontweight="bold")
#    fig.tight_layout()
#    savefig("hardware_state")


# ─── Plot 7: ZNE Comparison — IBM vs Mitiq sensitivity to hardware state ───────

#def plot_zne_hw_sensitivity():
#    """
#    ZNE (IBM) vs ZNE (Mitiq) fidelity on both hardware runs.
#    The key insight: on bad hardware (fez), ZNE (Mitiq) gains far more than ZNE (IBM).
#    ZNE (Mitiq) uses more scale factors and shot budget, ZNE (IBM) is more conservative.
#    """
#    techs = ["unmitigated", "zne_ibm", "zne_mitiq"]
#
#    fez_fids = [fidelity(fez, t) for t in techs]
#    mrk_fids = [fidelity(mrk, t) for t in techs]
#
#    x = np.arange(len(techs))
#    w = 0.35
#
#    fig, ax = plt.subplots(figsize=(9, 5))
#
#    ax.bar(x - w/2, fez_fids, w, color=HARDWARE_COLORS["ibm_fez"],
#           alpha=0.85, label=HARDWARE_LABELS["ibm_fez"])
#    ax.bar(x + w/2, mrk_fids, w, color=HARDWARE_COLORS["ibm_marrakesh"],
#           alpha=0.85, label=HARDWARE_LABELS["ibm_marrakesh"])
#
#    for xi, (ff, mf) in enumerate(zip(fez_fids, mrk_fids)):
#        if ff is not None:
#            ax.text(xi - w/2, ff + 0.01, f"{ff:.3f}", ha="center", va="bottom",
#                    fontsize=9, fontweight="bold", color=HARDWARE_COLORS["ibm_fez"])
#        if mf is not None:
#            ax.text(xi + w/2, mf + 0.01, f"{mf:.3f}", ha="center", va="bottom",
#                    fontsize=9, fontweight="bold", color=HARDWARE_COLORS["ibm_marrakesh"])
#
#    # Annotate ZNE gains on fez
#    fez_zne_ibm_gain   = fez_fids[1] - fez_fids[0]
#    fez_zne_mitiq_gain = fez_fids[2] - fez_fids[0]
#    mrk_zne_ibm_gain   = mrk_fids[1] - mrk_fids[0]
#    mrk_zne_mitiq_gain = mrk_fids[2] - mrk_fids[0]
#
#    ax.annotate(f"Δ={fez_zne_ibm_gain:+.3f}",
#                xy=(1 - w/2, fez_fids[1]), xytext=(1 - w/2 - 0.4, fez_fids[1] + 0.05),
#                arrowprops=dict(arrowstyle="->", color=HARDWARE_COLORS["ibm_fez"], lw=1.2),
#                fontsize=8, color=HARDWARE_COLORS["ibm_fez"])
#    ax.annotate(f"Δ={fez_zne_mitiq_gain:+.3f}",
#                xy=(2 - w/2, fez_fids[2]), xytext=(2 - w/2 - 0.5, fez_fids[2] + 0.05),
#                arrowprops=dict(arrowstyle="->", color=HARDWARE_COLORS["ibm_fez"], lw=1.2),
#                fontsize=8, color=HARDWARE_COLORS["ibm_fez"])
#    ax.annotate(f"Δ={mrk_zne_mitiq_gain:+.3f}",
#                xy=(2 + w/2, mrk_fids[2]), xytext=(2 + w/2 + 0.1, mrk_fids[2] + 0.03),
#                arrowprops=dict(arrowstyle="->", color=HARDWARE_COLORS["ibm_marrakesh"], lw=1.2),
#                fontsize=8, color=HARDWARE_COLORS["ibm_marrakesh"])
#
#    ax.axhline(1.0, color="#9ca3af", linestyle="--", linewidth=0.8)
#    ax.set_xticks(x)
#    ax.set_xticklabels(["Unmitigated\n(baseline)", "ZNE (IBM)", "ZNE (Mitiq)"], fontsize=11)
#    ax.set_ylabel("Fidelity", fontsize=11)
#    ax.set_title("vqe_n4 — ZNE: IBM vs Mitiq on Good vs Bad Hardware\n"
#                 "On bad hardware, ZNE (Mitiq) gains much more than ZNE (IBM)",
#                 fontsize=11, fontweight="bold")
#    ax.set_ylim(0, 1.2)
#    ax.legend(fontsize=9)
#    ax.grid(axis="y", alpha=0.3)
#    fig.tight_layout()
#    savefig("zne_hw_sensitivity")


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
    #pec_ibm_idx = techs.index("pec_ibm")
    #ax.annotate("PEC (IBM) on fez took\n37 min (vs 5 min on mrk)\nfor same max_overhead cap",
    #            xy=(x[pec_ibm_idx] - w/2, fez_times[pec_ibm_idx]),
    #            xytext=(x[pec_ibm_idx] - 1.2, fez_times[pec_ibm_idx] - 600),
    #            arrowprops=dict(arrowstyle="->", color="#dc2626"),
    #            fontsize=8, color="#dc2626")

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


# ─── Resource-utilisation plots (perf + PCM data, ibm_fez run only) ──────────

def _load_profiler_csvs():
    """Load ZNE and PEC perf/PCM CSVs. Returns (zne_df, pec_df) or (None, None)."""
    try:
        import pandas as pd
        zne_df = pd.read_csv(ZNE_CSV)
        pec_df = pd.read_csv(PEC_CSV)
        return zne_df, pec_df
    except Exception:
        return None, None


def plot_pec_phase_timeline():
    """
    Plot 11a/11b — PEC (Mitiq) on ibm_fez: DRAM + IPC over time, split into two
    separate plots:
      11a: classical compute phases only (repr gen + job setup + circuit sampling, ~0–450s)
      11b: executions phase only (QPU queue wait, no classical work, ~450–5550s)

    Phase boundaries (exact ETM values):
      repr gen       : ~0 → ~18.68s
      job setup      : ~18.68 → ~26.71s
      circuit sampling: ~26.71 → ~450.13s
      executions     : ~450.13 → ~5550.07s  ← no classical work
    """
    import pandas as pd

    zne_df, pec_df = _load_profiler_csvs()
    if pec_df is None:
        print("  [skip] plot_pec_phase_timeline: profiler CSVs not found")
        return

    etm   = fez["pec_mitiq"].get("execution_time_milestones", {})
    total = etm["total"]

    classical_phases = [
        ("Repr. gen.\n(~19s)",
         etm["start_transpilation_representations"], etm["end_transpilation_representations"], "#3b82f6"),
        ("Job setup\n(~8s)",
         etm["end_transpilation_representations"],   etm["start_circuit_sampling"],            "#f59e0b"),
        ("Circuit sampling\n(~423s)",
         etm["start_circuit_sampling"],              etm["end_circuit_sampling"],              "#10b981"),
    ]
    exec_phase = ("Executions — QPU queue wait\n(~5100s, no classical work)",
                  etm["start_executions"], etm["end_executions"], "#ef4444")

    t   = pec_df["elapsed_s"].values
    bw  = pec_df["pcm_System_READ"].values
    ipc = pec_df["pcm_System_PhysIPC%"].values

    # ── Helper: draw phase spans + phase labels on (ax_bw, ax_ipc) ──
    def _draw_phases(ax_bw, ax_ipc, phases, t_mask):
        tt, bbw, iipc = t[t_mask], bw[t_mask], ipc[t_mask]
        for lb, t0, t1, color in phases:
            for ax in (ax_bw, ax_ipc):
                ax.axvspan(t0, t1, alpha=0.13, color=color, lw=0)
        ax_bw.plot(tt, bbw, color="#3b82f6", lw=0.9)
        ax_bw.fill_between(tt, bbw, alpha=0.15, color="#3b82f6")
        ax_bw.set_ylabel("DRAM READ\n(GB/s)", fontsize=10)
        ax_bw.set_ylim(0, max(bbw) * 1.35 if len(bbw) else 2)
        ax_bw.grid(axis="y", alpha=0.3)
        ax_ipc.plot(tt, iipc, color="#ef4444", lw=0.9)
        ax_ipc.fill_between(tt, iipc, alpha=0.15, color="#ef4444")
        ax_ipc.axhline(50, color="#9ca3af", lw=0.8, ls="--", label="50% IPC threshold")
        ax_ipc.set_ylabel("Physical IPC\nUtilisation (%)", fontsize=10)
        ax_ipc.set_xlabel("Elapsed Time (s)", fontsize=10)
        ax_ipc.set_ylim(0, 80)
        ax_ipc.grid(axis="y", alpha=0.3)
        ylim_bw  = ax_bw.get_ylim()
        ylim_ipc = ax_ipc.get_ylim()
        for lb, t0, t1, color in phases:
            mid = (t0 + t1) / 2
            ax_bw.text(mid,  ylim_bw[1]  * 0.96, lb, ha="center", va="top",
                       fontsize=8, color=color, fontweight="bold")
            ax_ipc.text(mid, ylim_ipc[1] * 0.97,
                        f"{(t1-t0)/total*100:.1f}%", ha="center", va="top",
                        fontsize=8, color=color)

    import matplotlib.patches as mpatches

    # ── Plot 11a: Classical compute phases (0 → end_circuit_sampling + small margin) ──
    t_end_classical = etm["end_circuit_sampling"] + 10
    mask_a = t <= t_end_classical

    fig_a, (a_bw, a_ipc) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    _draw_phases(a_bw, a_ipc, classical_phases, mask_a)
    a_bw.set_xlim(0, t_end_classical)
    a_ipc.set_xlim(0, t_end_classical)

    # Avg stats per classical phase
    for lb, t0, t1, color in classical_phases:
        avg_bw  = pec_df[(pec_df["elapsed_s"]>=t0)&(pec_df["elapsed_s"]<t1)]["pcm_System_READ"].mean()
        avg_ipc = pec_df[(pec_df["elapsed_s"]>=t0)&(pec_df["elapsed_s"]<t1)]["pcm_System_PhysIPC%"].mean()
        mid = (t0+t1)/2
        if not np.isnan(avg_bw):
            a_bw.annotate(f"avg {avg_bw:.2f} GB/s\nIPC {avg_ipc:.0f}%",
                          xy=(mid, avg_bw), xytext=(mid, avg_bw + a_bw.get_ylim()[1]*0.18),
                          ha="center", fontsize=8, color=color,
                          arrowprops=dict(arrowstyle="->", color=color, lw=0.8),
                          bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.85))

    legend_a = [mpatches.Patch(color=c, alpha=0.5, label=lb.split("\n")[0])
                for lb, _, _, c in classical_phases]
    a_bw.legend(handles=legend_a, fontsize=8.5, ncol=3)
    a_ipc.legend(fontsize=8.5)
    fig_a.suptitle(
        "PEC (Mitiq) — Classical Compute Phases  (ibm_fez, vqe_n4)\n"
        "Repr. gen (19s) → Job setup (8s) → Circuit sampling (423s)  |  Total classical: ~450s",
        fontsize=11, fontweight="bold",
    )
    fig_a.tight_layout(rect=[0, 0, 1, 0.95])
    savefig("11a_pec_classical_phases")

    # ── Plot 11b: Executions phase only (start_executions → end_executions) ──
    lb_exec, exec_t0, exec_t1, exec_color = exec_phase
    mask_b = (t >= exec_t0) & (t <= exec_t1 + 5)

    fig_b, (b_bw, b_ipc) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    tt, bbw, iipc = t[mask_b], bw[mask_b], ipc[mask_b]

    for ax in (b_bw, b_ipc):
        ax.axvspan(exec_t0, exec_t1, alpha=0.10, color=exec_color, lw=0)

    b_bw.plot(tt, bbw, color="#3b82f6", lw=0.9, label="DRAM READ (GB/s)")
    b_bw.fill_between(tt, bbw, alpha=0.15, color="#3b82f6")
    b_bw.set_ylabel("DRAM READ\n(GB/s)", fontsize=10)
    b_bw.set_ylim(0, max(bbw) * 1.35 if len(bbw) else 2)
    b_bw.grid(axis="y", alpha=0.3)

    b_ipc.plot(tt, iipc, color="#ef4444", lw=0.9, label="Physical IPC util. (%)")
    b_ipc.fill_between(tt, iipc, alpha=0.15, color="#ef4444")
    b_ipc.axhline(50, color="#9ca3af", lw=0.8, ls="--", label="50% IPC threshold")
    b_ipc.set_ylabel("Physical IPC\nUtilisation (%)", fontsize=10)
    b_ipc.set_xlabel("Elapsed Time (s)", fontsize=10)
    b_ipc.set_ylim(0, 80)
    b_ipc.grid(axis="y", alpha=0.3)
    b_bw.set_xlim(exec_t0, exec_t1 + 5)
    b_ipc.set_xlim(exec_t0, exec_t1 + 5)

    exec_bw  = np.nanmean(bbw)
    exec_ipc = np.nanmean(iipc)
    exec_dur = exec_t1 - exec_t0
    mid_exec = exec_t0 + exec_dur * 0.45
    b_bw.annotate(
        f"No classical work — polling QPU job queue\n"
        f"Avg DRAM READ: {exec_bw:.2f} GB/s  ×  {exec_dur/60:.0f} min\n"
        f"(409,600 sampled circuits resident in RAM)",
        xy=(mid_exec, exec_bw + 0.04),
        xytext=(mid_exec, b_bw.get_ylim()[1] * 0.55),
        ha="center", va="center", fontsize=9, color="#ef4444", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ef4444", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#ef4444"),
    )
    b_ipc.annotate(
        f"Avg IPC: {exec_ipc:.0f}%\n(CPU polling, not computing)",
        xy=(mid_exec, exec_ipc + 1),
        xytext=(mid_exec, 65),
        ha="center", fontsize=9, color="#ef4444",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ef4444", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color="#ef4444"),
    )
    b_bw.legend(fontsize=8.5)
    b_ipc.legend(fontsize=8.5)
    fig_b.suptitle(
        "PEC (Mitiq) — Executions Phase: No Classical Work  (ibm_fez, vqe_n4)\n"
        f"CPU polls QPU job queue for {exec_dur/60:.0f} min  |  "
        f"Sustained DRAM load from in-memory circuit store  |  "
        f"{exec_dur/total*100:.0f}% of total wall time",
        fontsize=11, fontweight="bold",
    )
    fig_b.tight_layout(rect=[0, 0, 1, 0.94])
    savefig("11b_pec_executions_phase")


def plot_zne_vs_pec_resource_profile():
    """
    Plot 12 — Classical-compute phases vs executions phase, side by side for
    ZNE and PEC Mitiq.  2×3 grid: top row = classical phases, bottom = executions.

    Classical phases (top row):
      ZNE: folding only (33.60→34.14s, 0.54s) — pre-fold setup excluded
      PEC: repr gen (0→18.68s) + circuit sampling (26.71→450.13s)
    Executions phase (bottom row — no classical work, QPU queue wait):
      ZNE: 34.14→170.71s  (136.6s, 80% of total)
      PEC: 450.13→5550.07s (5100s, 91.8% of total)
    """
    import pandas as pd

    zne_df, pec_df = _load_profiler_csvs()
    if zne_df is None:
        print("  [skip] plot_zne_vs_pec_resource_profile: profiler CSVs not found")
        return

    pec_etm = fez["pec_mitiq"].get("execution_time_milestones", {})
    zne_etm = fez["zne_mitiq"].get("execution_time_milestones", {})

    def phase_stats(df, t0, t1, col):
        sub = df[(df["elapsed_s"] >= t0) & (df["elapsed_s"] < t1)]
        return sub[col].mean() if len(sub) else np.nan

    # Classical-compute phases — ZNE pre-fold excluded (transpile/submit overhead, not technique work)
    classical_phases = [
        ("ZNE\nfolding\n(0.54s)",   zne_df,  zne_etm["start_folding"],               zne_etm["end_folding"],                    "#d97706"),
        ("PEC\nrepr gen\n(18.7s)",  pec_df,  pec_etm["start_transpilation_representations"], pec_etm["end_transpilation_representations"], "#3b82f6"),
        ("PEC\nsampling\n(423s)",   pec_df,  pec_etm["start_circuit_sampling"],      pec_etm["end_circuit_sampling"],           "#10b981"),
    ]
    # Executions phases (no classical work — QPU queue wait)
    exec_phases = [
        ("ZNE\nexecutions\n(136.6s)", zne_df, zne_etm["start_executions"], zne_etm["end_executions"], "#ef4444"),
        ("PEC\nexecutions\n(5100s)",  pec_df, pec_etm["start_executions"], pec_etm["end_executions"], "#dc2626"),
    ]

    metrics = [
        ("pcm_System_PhysIPC%", "Physical IPC\nUtilisation (%)",  0,  80),
        ("pcm_System_READ",     "DRAM READ\nBandwidth (GB/s)",    0,   1.5),
        ("pcm_System_L3HIT",    "L3 Cache\nHit Rate (frac)",      0,   1.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9),
                             gridspec_kw={"hspace": 0.55, "wspace": 0.38})

    for col_idx, (col, ylabel, ylo, yhi) in enumerate(metrics):
        for row_idx, phase_list in enumerate([classical_phases, exec_phases]):
            ax = axes[row_idx][col_idx]
            colors = [c for *_, c in phase_list]
            vals   = [phase_stats(df, t0, t1, col) for _, df, t0, t1, _ in phase_list]
            labels = [lb for lb, *_ in phase_list]
            x = np.arange(len(labels))

            bars = ax.bar(x, vals, color=colors, alpha=0.85, edgecolor="white", width=0.6)
            for bar, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(bar.get_x() + bar.get_width()/2, v + (yhi - ylo) * 0.02,
                            f"{v:.1f}" if col == "pcm_System_PhysIPC%" else f"{v:.3f}",
                            ha="center", va="bottom", fontsize=8, fontweight="bold")

            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_ylim(ylo, yhi)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(axis="y", alpha=0.3)

            if col_idx == 0 and row_idx == 0:
                ax.axhline(50, color="#9ca3af", lw=0.8, ls="--", alpha=0.6)
            if row_idx == 0:
                ax.set_title(ylabel.replace("\n", " "), fontsize=9, fontweight="bold")

    # Row group labels
    for row_idx, title in enumerate([
        "Classical compute phases\n(ZNE: folding only  |  PEC: repr gen + circuit sampling)",
        "Executions phase  (no classical work — QPU queue wait only)",
    ]):
        axes[row_idx][0].annotate(
            title, xy=(-0.22, 0.5), xycoords="axes fraction",
            ha="right", va="center", fontsize=8.5, fontweight="bold",
            color="#374151", rotation=90,
        )

    fig.suptitle(
        "ZNE vs PEC (Mitiq) — Resource Utilisation: Classical Phases vs Executions Phase  (ibm_fez, vqe_n4)\n"
        "Top row: CPU actively working  |  "
        "Bottom row: executions phase — CPU only polls QPU queue (no computation)",
        fontsize=11, fontweight="bold",
    )
    savefig("12_zne_vs_pec_resource_profile")


def plot_pec_memory_pressure():
    """
    Plot 13a/13b — PEC (Mitiq) per-socket memory pressure, split into two plots:
      13a: classical compute phases (0–450s): repr gen + sampling
      13b: executions phase (450–5550s): QPU queue wait, no classical work

    Socket 0 = primary compute socket (Python/Mitiq process NUMA node).
    Socket 1 = secondary NUMA node; spikes during repr-gen (data structures span
               both nodes), then drops low once the circuit store is localised on Socket 0.
    """
    import pandas as pd

    zne_df, pec_df = _load_profiler_csvs()
    if pec_df is None:
        print("  [skip] plot_pec_memory_pressure: profiler CSVs not found")
        return

    etm      = fez["pec_mitiq"].get("execution_time_milestones", {})
    exec_t0  = etm["start_executions"]
    exec_t1  = etm["end_executions"]
    exec_dur = exec_t1 - exec_t0

    t        = pec_df["elapsed_s"].values
    read0    = pec_df["pcm_Socket 0_READ"].values
    read1    = pec_df["pcm_Socket 1_READ"].values
    write0   = pec_df["pcm_Socket 0_WRITE"].values
    write1   = pec_df["pcm_Socket 1_WRITE"].values
    instr_Bn = pec_df["perf_instructions"].values / 1e9   # Billions/s

    import matplotlib.patches as mpatches

    # ── Shared helper: draw 3-panel figure (READ, WRITE, instructions) ──────────
    def _make_fig(t_mask, xlim, phase_spans, title):
        tt = t[t_mask]
        r0, r1 = read0[t_mask], read1[t_mask]
        w0, w1 = write0[t_mask], write1[t_mask]
        ib     = instr_Bn[t_mask]

        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        for ax in axes:
            for t0, t1, color, _ in phase_spans:
                ax.axvspan(t0, t1, alpha=0.13, color=color, lw=0)

        # Panel 1: DRAM READ
        axes[0].plot(tt, r0, color="#3b82f6", lw=0.9,
                     label="Socket 0 — primary compute (Python/Mitiq NUMA node)")
        axes[0].plot(tt, r1, color="#f59e0b", lw=0.9,
                     label="Socket 1 — secondary NUMA node")
        axes[0].fill_between(tt, r0, alpha=0.12, color="#3b82f6")
        axes[0].fill_between(tt, r1, alpha=0.12, color="#f59e0b")
        axes[0].set_ylabel("DRAM READ\n(GB/s)", fontsize=10)
        axes[0].grid(axis="y", alpha=0.3)

        # Panel 2: DRAM WRITE
        axes[1].plot(tt, w0, color="#3b82f6", lw=0.9, label="Socket 0 — primary compute")
        axes[1].plot(tt, w1, color="#f59e0b", lw=0.9, label="Socket 1 — secondary NUMA")
        axes[1].fill_between(tt, w0, alpha=0.12, color="#3b82f6")
        axes[1].fill_between(tt, w1, alpha=0.12, color="#f59e0b")
        axes[1].set_ylabel("DRAM WRITE\n(GB/s)", fontsize=10)
        axes[1].legend(loc="upper right", fontsize=8.5)
        axes[1].grid(axis="y", alpha=0.3)

        # Panel 3: instructions
        axes[2].bar(tt, ib, width=0.9, color="#8b5cf6", alpha=0.75,
                    label="Instructions retired (B/s)")
        axes[2].set_ylabel("Instructions\n(Billions/s)", fontsize=10)
        axes[2].set_xlabel("Elapsed Time (s)", fontsize=10)
        axes[2].legend(loc="upper right", fontsize=9)
        axes[2].grid(axis="y", alpha=0.3)

        for ax in axes:
            ax.set_xlim(*xlim)

        # Phase legend on panel 0
        patch_legend = [mpatches.Patch(color=c, alpha=0.4, label=lb.split("\n")[0])
                        for _, _, c, lb in phase_spans]
        axes[0].legend(handles=patch_legend + [
            plt.Line2D([0],[0], color="#3b82f6", lw=1.5, label="Socket 0 (primary compute)"),
            plt.Line2D([0],[0], color="#f59e0b", lw=1.5, label="Socket 1 (secondary NUMA)"),
        ], loc="upper right", fontsize=8, ncol=2)

        fig.suptitle(title, fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        return fig

    # ── Plot 13a: Classical compute phases (0 → end_circuit_sampling + margin) ──
    t_end_c = etm["end_circuit_sampling"] + 10
    classical_spans = [
        (etm["start_transpilation_representations"], etm["end_transpilation_representations"],
         "#3b82f6", "Repr. gen. (classical)"),
        (etm["start_circuit_sampling"], etm["end_circuit_sampling"],
         "#10b981", "Circuit sampling (classical)"),
    ]
    mask_a = t <= t_end_c
    fig_a = _make_fig(
        mask_a, (0, t_end_c), classical_spans,
        "PEC (Mitiq) — Classical Phases: Per-Socket Memory Pressure  (ibm_fez, vqe_n4)\n"
        "Socket 1 spikes during repr-gen (cross-NUMA data); Socket 0 dominates during circuit sampling",
    )
    # Annotate Socket 1 spike during repr-gen
    repr_end = etm["end_transpilation_representations"]
    skt1_repr = pec_df[pec_df["elapsed_s"] <= repr_end]["pcm_Socket 1_READ"].mean()
    fig_a.axes[0].annotate(
        f"Socket 1 spike\n(cross-NUMA repr-gen)\navg {skt1_repr:.2f} GB/s",
        xy=(repr_end / 2, skt1_repr),
        xytext=(repr_end / 2 + 40, skt1_repr + 0.4),
        arrowprops=dict(arrowstyle="->", color="#f59e0b"),
        fontsize=8.5, color="#f59e0b",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#f59e0b", alpha=0.85),
    )
    savefig("13a_pec_classical_phases_memory")

    # ── Plot 13b: Executions phase (exec_t0 → exec_t1) ──────────────────────────
    exec_spans = [
        (exec_t0, exec_t1, "#ef4444", "Executions (QPU wait — no classical work)"),
    ]
    mask_b = (t >= exec_t0) & (t <= exec_t1 + 5)
    fig_b = _make_fig(
        mask_b, (exec_t0, exec_t1 + 5), exec_spans,
        "PEC (Mitiq) — Executions Phase: Per-Socket Memory Pressure  (ibm_fez, vqe_n4)\n"
        f"No classical work — CPU polls QPU queue for {exec_dur/60:.0f} min  |  "
        f"Socket 0 circuit store stays resident in RAM",
    )
    # Annotate Socket 0 domination during executions
    skt0_exec = pec_df[(pec_df["elapsed_s"] >= exec_t0) &
                       (pec_df["elapsed_s"] <  exec_t1)]["pcm_Socket 0_READ"].mean()
    skt1_exec = pec_df[(pec_df["elapsed_s"] >= exec_t0) &
                       (pec_df["elapsed_s"] <  exec_t1)]["pcm_Socket 1_READ"].mean()
    mid_exec = exec_t0 + exec_dur * 0.45
    fig_b.axes[0].annotate(
        f"Socket 0: {skt0_exec:.2f} GB/s avg\n(circuit store in local NUMA)\n"
        f"Socket 1: {skt1_exec:.2f} GB/s avg (idle)",
        xy=(mid_exec, skt0_exec + 0.04),
        xytext=(mid_exec, fig_b.axes[0].get_ylim()[1] * 0.65),
        ha="center", fontsize=8.5, color="#374151",
        arrowprops=dict(arrowstyle="->", color="#3b82f6"),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#3b82f6", alpha=0.88),
    )
    savefig("13b_pec_executions_memory")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Generating vqe_n4 ibm_fez vs ibm_marrakesh comparison plots...")
    print()

    # Summarise key numbers
    print("─── Key Data Summary ──────────────────────────────────────────────")
    print(f"{'Metric':<45} {'ibm_fez':>12} {'ibm_marrakesh':>15}")
    print("─" * 75)

    #fez_lm = _layout_metrics(fez["pec_ibm"])
    #mrk_lm = _layout_metrics(mrk["pec_ibm"])
    #print(f"{'Expected Success Probability (ESP)':<45} {fez_lm['expected_success_probability']:>12.4f} {mrk_lm['expected_success_probability']:>15.4f}")
    #print(f"{'Circuit Weighted Avg Error':<45} {fez_lm['circuit_weighted_avg_error']:>12.6f} {mrk_lm['circuit_weighted_avg_error']:>15.6f}")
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
    #print(f"{'PEC (IBM) noise overhead (total)':<45} {_pec_ibm_noise_overhead(fez['pec_ibm']):>12.4f} {_pec_ibm_noise_overhead(mrk['pec_ibm']):>15.4f}")
    print(f"{'PEC (Mitiq) execution wait (s)':<45} {_exec_wait_s(fez['pec_mitiq']):>12.0f} {_exec_wait_s(mrk['pec_mitiq']):>15.0f}")
    print(f"{'ZNE (Mitiq) execution wait (s)':<45} {_exec_wait_s(fez['zne_mitiq']):>12.0f} {_exec_wait_s(mrk['zne_mitiq']):>15.0f}")
    print()

    print("─── Inferences ────────────────────────────────────────────────────")
    fez_unmit = fidelity(fez, "unmitigated")
    mrk_unmit = fidelity(mrk, "unmitigated")

    #pec_ibm_gain_fez = fidelity(fez, "pec_ibm") - fez_unmit
    #pec_ibm_gain_mrk = fidelity(mrk, "pec_ibm") - mrk_unmit
    #zne_ibm_gain_fez = fidelity(fez, "zne_ibm") - fez_unmit
    zne_mit_gain_fez = fidelity(fez, "zne_mitiq") - fez_unmit
    #zne_ibm_gain_mrk = fidelity(mrk, "zne_ibm") - mrk_unmit
    zne_mit_gain_mrk = fidelity(mrk, "zne_mitiq") - mrk_unmit
    pec_mit_regress  = fidelity(fez, "pec_mitiq") - fez_unmit

    print(f"[1] PEC (Mitiq) regressed on fez by {pec_mit_regress:+.4f} fidelity points — WORSE than unmitigated.")
    print(f"    Execution wait was {_exec_wait_s(fez['pec_mitiq']):.0f}s; hardware drift likely invalidated sampled circuits.")
    #print(f"[2] PEC (IBM) still gained {pec_ibm_gain_fez:+.4f} on fez (vs {pec_ibm_gain_mrk:+.4f} on marrakesh),")
    #print(f"    suggesting the hardware being bad was NOT the main cause of PEC (Mitiq) failure.")
    #print(f"[3] PEC (IBM) used {_num_shots(fez['pec_ibm']):,} shots on fez vs {_num_shots(mrk['pec_ibm']):,} on marrakesh,")
    #print(f"    well below the max cap of {100*4096:,} — yet fidelity was similar/plateaued.")
    print(f"[4] ZNE (Mitiq) gained {zne_mit_gain_fez:+.4f} on fez vs {zne_mit_gain_mrk:+.4f} on marrakesh.")
    #print(f"    ZNE (IBM) gained only {zne_ibm_gain_fez:+.4f} on fez vs {zne_ibm_gain_mrk:+.4f} on marrakesh.")
    #print(f"    On bad hardware, ZNE (Mitiq) extrapolation provides much greater benefit ({zne_mit_gain_fez/zne_ibm_gain_fez:.1f}x more gain than IBM).")
    #print(f"[5] PEC (IBM) noise overhead was {_pec_ibm_noise_overhead(fez['pec_ibm']):.4f} on fez vs {_pec_ibm_noise_overhead(mrk['pec_ibm']):.4f} on marrakesh")
    print(f"    — 2.55x higher overhead on bad hardware, confirming significant difference in noise level.")
    print(f"[6] ZNE (Mitiq) execution wait: {_exec_wait_s(fez['zne_mitiq']):.0f}s (fez) vs {_exec_wait_s(mrk['zne_mitiq']):.0f}s (marrakesh).")
    print(f"    ZNE is much less sensitive to wait times since it does not require stationary noise sampling.")
    print()

    print("Generating plots:")
    plot_fidelity_comparison()
    plot_fidelity_gain()
    plot_shot_counts()
    #plot_pec_noise_overhead()
    plot_execution_wait_times()
    #plot_hardware_state()
    #plot_zne_hw_sensitivity()
    plot_total_runtime()
    plot_quantum_seconds()
    plot_fidelity_vs_cost()
    plot_pec_phase_timeline()          # 11a/11b — classical phases + executions phase (separate)
    plot_zne_vs_pec_resource_profile() # 12 — per-phase resource comparison (pre-fold removed)
    plot_pec_memory_pressure()         # 13a/13b — per-socket DRAM (classical + executions separate)

    print()
    print("Done. All plots saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
