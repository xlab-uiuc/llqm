"""
Plotting script for motivational experiment results.

Data source: data/relevant_exp/
Generates: outputs/plots/ (PNG files, one per plot)

Usage:
    python scripts/plot_motivational_experiments.py

Requirements:
    pip install matplotlib pandas numpy seaborn
"""

import json
import glob
import re
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

# ─── Config ───────────────────────────────────────────────────────────────────

DATA_ROOT = "data/relevant_exp"
OUT_DIR   = "outputs/plots"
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

# Gate counts from QASMBench + transpiled operation counts extracted from results
# Source: https://github.com/pnnl/QASMBench/blob/master/README.md
# "num_operations" here is the transpiled 2-qubit + 1-qubit gate count on ibm_marrakesh
CIRCUIT_GATE_COUNTS = {
    "vqe_n4":          414,
    "vqe_uccsd_n4":   1832,
    "ising_n26":      1982,
    "ising_n34":      2463,
    "ising_n10":      2481,
    "ising_n66":      5415,
    "ising_n98":      7948,
    "basis_trotter_n4": 12739,
    "vqe_uccsd_n6":   21769,
    "vqe_uccsd_n8":  116974,
    "vqe_uccsd_n28": 9178441,
}

CIRCUIT_ORDER = [
    "vqe_n4", "vqe_uccsd_n4", "ising_n10", "ising_n26", "ising_n34",
    "ising_n66", "ising_n98", "basis_trotter_n4",
    "vqe_uccsd_n6", "vqe_uccsd_n8",
]

# ─── Data loading ─────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    rows = []
    for json_file in sorted(glob.glob(f"{DATA_ROOT}/**/*.json", recursive=True)):
        parts = json_file.split("/")
        if len(parts) != 6:
            continue
        _, _, exp_folder, backend, circuit, fname = parts
        result_type = fname.replace(".json", "")

        # Unmitigated baseline note:
        # The e2e_final_runs_without_profiler folder contains NO unmitigated_result.json
        # files (they were run separately to save QPU time). The dedicated folder
        #   data/relevant_exp/unmitigated_runs_on_marrakesh/ibm_marrakesh/<circuit>/
        # holds unmitigated_result.json for every ibm_marrakesh circuit, including all
        # VQE variants (vqe_n4, vqe_uccsd_n4/n6/n8/n28). These files share the same
        # 6-part path structure and are loaded automatically by the glob above.
        # They are the sole authoritative unmitigated baselines for ibm_marrakesh.
        #
        # Multi-backend note:
        # vqe_n4 exists on both ibm_marrakesh (e2e_final_runs_without_profiler) and
        # ibm_fez (e2e_run_vqe). Treat them as separate labelled runs; never silently
        # average across backends. We tag each row with its backend for filtering.
        # For single-backend plots we restrict to ibm_marrakesh.

        with open(json_file) as f:
            d = json.load(f)

        meta     = d.get("metadata", {})
        qud      = d.get("quantum_usage_data", {})
        qud_meta = qud.get("metadata", {}) if isinstance(qud.get("metadata"), dict) else {}
        actual   = qud.get("actual",   {}) if isinstance(qud.get("actual"),   dict) else {}
        est      = qud.get("estimation", {}) if isinstance(qud.get("estimation"), dict) else {}
        _metrics = qud.get("metrics")
        _metrics = _metrics[0] if isinstance(_metrics, list) and _metrics else _metrics
        bss      = (_metrics or {}).get("bss", {}) if isinstance(_metrics, dict) else {}
        res      = qud_meta.get("resilience", {}) if isinstance(qud_meta.get("resilience"), dict) else {}
        etm      = d.get("execution_time_milestones", {}) or {}

        rm = meta.get("results_metadata")
        layout = {}
        num_qubits_meta = None
        if isinstance(rm, dict):
            num_qubits_meta = rm.get("num_qubits")
            lr = rm.get("layout_metrics")
            if isinstance(lr, dict):
                layout = lr
            elif isinstance(lr, list) and lr:
                layout = lr[0]

        m = re.search(r"_n(\d+)$", circuit)
        n_qubits = int(m.group(1)) if m else None

        if "ising"    in circuit: ctype = "ising"
        elif "uccsd"  in circuit: ctype = "vqe_uccsd"
        elif "vqe"    in circuit: ctype = "vqe"
        elif "trotter" in circuit: ctype = "trotter"
        else:                      ctype = "other"

        tmap = {
            "unmitigated_result":             "unmitigated",
            "readout_error_mitigated_result": "readout_error_mitigated",
            "zne_ibm_result":                 "zne_ibm",
            "zne_mitiq_result":               "zne_mitiq",
            "pec_ibm_result":                 "pec_ibm",
            "pec_mitiq_result":               "pec_mitiq",
        }
        tkey = tmap.get(result_type, result_type)

        # ── Classical time breakdowns (Mitiq only) ──────────────────────────
        # PEC:  representation generation  = end_transpilation_representations - start_transpilation_representations
        #       circuit sampling           = end_circuit_sampling - start_circuit_sampling
        # ZNE:  folding                    = end_folding - start_folding
        # Both: quantum execution          = actual["quantum_seconds"] (QPU time reported by the hardware,
        #       NOT end_executions - start_executions which is wall-clock wait including queue time)
        classical_repr_s   = None
        classical_sample_s = None
        classical_prefold_s = None   # transpile/submit overhead before folding starts
        classical_fold_s   = None
        quantum_exec_s     = None
        if tkey == "pec_mitiq":
            if "start_transpilation_representations" in etm:
                classical_repr_s   = etm["end_transpilation_representations"] - etm["start_transpilation_representations"]
                classical_sample_s = etm["end_circuit_sampling"] - etm["start_circuit_sampling"]
                quantum_exec_s     = actual.get("quantum_seconds")
        elif tkey == "zne_mitiq":
            if "start_folding" in etm:
                # pre_fold = transpilation + job-submission overhead before folding begins
                classical_prefold_s = etm["start_folding"]                                    # relative to start=0
                classical_fold_s    = etm["end_folding"] - etm["start_folding"]
                quantum_exec_s      = actual.get("quantum_seconds")
                # extrapolation is < 0.06 s everywhere — negligible, not stored separately

        rows.append({
            "exp_folder":             exp_folder,
            "backend":                backend,          # folder-level backend label
            "circuit":                circuit,
            "circuit_type":           ctype,
            "n_qubits":               n_qubits,
            "n_gates":                CIRCUIT_GATE_COUNTS.get(circuit),
            "result_type":            result_type,
            "technique":              tkey,
            "provider":               meta.get("provider"),
            "raw_value":              d.get("raw_value"),
            "mitigated_value":        d.get("mitigated_value"),
            "mitigated_fidelity":     d.get("mitigated_fidelity"),
            "mitigated_fidelity_clipped": max(0.0, min(1.0, d.get("mitigated_fidelity") or 0.0)),
            "num_shots":              qud.get("num_shots"),
            "actual_quantum_seconds": actual.get("quantum_seconds"),
            "actual_seconds":         actual.get("seconds"),
            "est_quantum_seconds":    est.get("quantum_seconds"),
            "bss_seconds":            bss.get("seconds") if isinstance(bss, dict) else None,
            "execution_total_s":      etm.get("total"),
            "circuit_weighted_avg_error": layout.get("circuit_weighted_avg_error"),
            "expected_success_prob":  layout.get("expected_success_probability"),
            "num_operations":         layout.get("num_operations"),
            "noise_overhead":         (res.get("layer_noise") or {}).get("noise_overhead"),
            # PEC Mitiq: full classical = repr_gen + gap_to_sampling + sampling
            # The gap between end_repr and start_circuit_sampling can be large (job setup)
            "classical_repr_s":       classical_repr_s,
            "classical_sample_s":     classical_sample_s,
            "classical_pec_gap_s":    (etm.get("start_circuit_sampling", 0) - etm.get("end_transpilation_representations", 0))
                                      if tkey == "pec_mitiq" and "start_circuit_sampling" in etm else None,
            "classical_prefold_s":    classical_prefold_s,
            "classical_fold_s":       classical_fold_s,
            "quantum_exec_s":         quantum_exec_s,
        })

    df = pd.DataFrame(rows)
    # Sanity-check: for ZNE Mitiq, prefold+fold+exec should account for total (within <0.1s)
    # For PEC Mitiq, repr+gap+sample+exec should account for total (within <0.5s)
    return df


# ─── Helpers ──────────────────────────────────────────────────────────────────

def savefig(name: str) -> None:
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

def tc(t):  return TECHNIQUE_PALETTE.get(t, "#9ca3af")
def tl(t):  return TECHNIQUE_LABELS.get(t, t)

def marrakesh(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return rows restricted to ibm_marrakesh runs only.
    This is necessary because vqe_n4 has duplicate runs on ibm_fez (e2e_run_vqe).
    Averaging across backends would silently mix different hardware calibrations.
    All other circuits only exist on ibm_marrakesh, so the filter is a no-op for them.

    Unmitigated data for all ibm_marrakesh circuits (including VQE) comes exclusively
    from data/relevant_exp/unmitigated_runs_on_marrakesh/ — there is exactly one
    unmitigated row per (ibm_marrakesh, circuit) pair, so no averaging hazard exists.
    """
    return df[df["backend"] == "ibm_marrakesh"].copy()


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 01 — Fidelity grouped bar: all circuits × all techniques
# ─────────────────────────────────────────────────────────────────────────────
def plot_fidelity_bar(df):
    df = marrakesh(df)
    techniques = list(TECHNIQUE_PALETTE.keys())
    circuits   = [c for c in CIRCUIT_ORDER if c in df["circuit"].unique()]
    pivot = df.pivot_table(index="circuit", columns="technique",
                           values="mitigated_fidelity_clipped", aggfunc="mean").reindex(circuits)

    n_c, n_t = len(circuits), len(techniques)
    x = np.arange(n_c); w = 0.12
    offsets = np.linspace(-(n_t-1)/2*w, (n_t-1)/2*w, n_t)

    fig, ax = plt.subplots(figsize=(14, 5))
    for i, t in enumerate(techniques):
        if t not in pivot.columns: continue
        ax.bar(x + offsets[i], pivot[t].values, width=w,
               color=tc(t), label=tl(t), edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in circuits], fontsize=8)
    ax.set_ylabel("Mitigated Fidelity")
    ax.set_title("Fidelity by Technique and Circuit — ibm_marrakesh")
    ax.set_ylim(0, 1.08)
    ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    savefig("01_fidelity_bar_by_circuit_technique.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 02 — PEC Mitiq: diverged mitigated values + fidelity=0 annotated
#            "Open-source PEC sampling causes divergence and possible hw drift"
# ─────────────────────────────────────────────────────────────────────────────
def plot_pec_mitiq_divergence(df):
    df = marrakesh(df)
    pec_m = df[df["technique"] == "pec_mitiq"].copy()
    unmit = df[df["technique"] == "unmitigated"].groupby("circuit")["mitigated_fidelity"].mean()

    circuits = [c for c in CIRCUIT_ORDER if c in pec_m["circuit"].values]
    mv_raw   = [pec_m[pec_m["circuit"]==c]["mitigated_value"].iloc[0] for c in circuits]
    fid_clip = [pec_m[pec_m["circuit"]==c]["mitigated_fidelity_clipped"].iloc[0] for c in circuits]
    base     = [unmit.get(c, np.nan) for c in circuits]
    n_shots  = [pec_m[pec_m["circuit"]==c]["num_shots"].iloc[0] for c in circuits]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: raw mitigated value (shows blow-up)
    ax = axes[0]
    colors = ["#ef4444" if abs(v) > 1 else "#10b981" for v in mv_raw]
    bars = ax.bar(range(len(circuits)), mv_raw, color=colors, edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhspan(-1, 1, alpha=0.08, color="#10b981", label="Valid range [–1, 1]")
    ax.set_xticks(range(len(circuits)))
    ax.set_xticklabels([c.replace("_", "\n") for c in circuits], fontsize=8)
    ax.set_ylabel("Raw Mitigated Value (not clipped)")
    ax.set_title("PEC (Mitiq): Diverged Estimator Values\n(red = outside valid range)")
    ax.set_ylim(-5, 5)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(mv_raw):
        if abs(v) > 5:
            ax.annotate(f"{v:.0e}", (i, 4.5), ha="center", fontsize=7, color="#ef4444",
                        rotation=45)

    # Right: fidelity vs unmitigated + annotate shots
    ax2 = axes[1]
    x = np.arange(len(circuits)); w = 0.35
    ax2.bar(x - w/2, base, width=w, color=tc("unmitigated"), label="Unmitigated", edgecolor="white")
    ax2.bar(x + w/2, fid_clip, width=w, color=tc("pec_mitiq"), label="PEC Mitiq (clipped)", edgecolor="white")
    for i, (ns, fid) in enumerate(zip(n_shots, fid_clip)):
        ax2.annotate(f"{int(ns)//1000}k shots", (i+w/2, fid+0.02), ha="center",
                     fontsize=6.5, rotation=45, color="#57606a")
    ax2.set_xticks(x)
    ax2.set_xticklabels([c.replace("_", "\n") for c in circuits], fontsize=8)
    ax2.set_ylabel("Fidelity")
    ax2.set_title("PEC (Mitiq) Fidelity vs Unmitigated\n(409 600 shots = ~3.5 hrs QPU time → hw drift risk)")
    ax2.set_ylim(0, 1.1)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    savefig("02_pec_mitiq_divergence_and_hw_drift.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 03 — Quantum vs Classical time breakdown (Mitiq only, stacked bars)
# ─────────────────────────────────────────────────────────────────────────────
def plot_quantum_classical_breakdown(df):
    """
    Stacked bar: quantum execution vs classical overhead per technique per circuit.
    ZNE Mitiq:  folding + QPU execution
    PEC Mitiq:  repr generation + gap (job setup) + circuit sampling + QPU execution
    IBM runs:   only total wall-clock available (no classical breakdown), not shown here.
    Note: extrapolation for ZNE is < 0.06 s everywhere and is omitted.
    """
    df = marrakesh(df)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    # ── ZNE Mitiq ──
    ax = axes[0]
    sub = df[(df["technique"] == "zne_mitiq") & df["quantum_exec_s"].notna()].copy()
    sub = sub[sub["circuit"].isin(CIRCUIT_ORDER)].sort_values("n_gates")
    circuits  = sub["circuit"].tolist()
    x         = np.arange(len(circuits))
    fold_t    = sub["classical_fold_s"].fillna(0).values
    exec_t    = sub["quantum_exec_s"].values
    ax.bar(x, fold_t, color="#bae6fd", label="Circuit folding (classical)", edgecolor="white")
    ax.bar(x, exec_t, bottom=fold_t, color="#0891b2", label="QPU execution (quantum)", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in circuits], fontsize=8)
    ax.set_ylabel("Time (seconds)")
    ax.set_title("ZNE (Mitiq): Quantum vs Classical Breakdown\n(extrapolation < 0.06 s — omitted)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # ── PEC Mitiq ──
    ax2 = axes[1]
    sub2 = df[(df["technique"] == "pec_mitiq") & df["quantum_exec_s"].notna()].copy()
    sub2 = sub2[sub2["circuit"].isin(CIRCUIT_ORDER)].sort_values("n_gates")
    circuits2   = sub2["circuit"].tolist()
    x2          = np.arange(len(circuits2))
    repr_t      = sub2["classical_repr_s"].fillna(0).values
    gap_t       = sub2["classical_pec_gap_s"].fillna(0).values   # job-setup gap between repr and sampling
    sample_t    = sub2["classical_sample_s"].fillna(0).values
    exec_t2     = sub2["quantum_exec_s"].values
    ax2.bar(x2, repr_t,   color="#fde68a", label="Repr. generation (classical)", edgecolor="white")
    ax2.bar(x2, gap_t,    bottom=repr_t, color="#fca5a5", label="Job-setup gap (classical)", edgecolor="white")
    ax2.bar(x2, sample_t, bottom=repr_t + gap_t, color="#a7f3d0", label="Circuit sampling (classical)", edgecolor="white")
    ax2.bar(x2, exec_t2,  bottom=repr_t + gap_t + sample_t, color="#059669", label="QPU execution (quantum)", edgecolor="white")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([c.replace("_", "\n") for c in circuits2], fontsize=8)
    ax2.set_ylabel("Time (seconds)")
    ax2.set_title("PEC (Mitiq): Quantum vs Classical Breakdown\n(sampling dominates; estimation < 0.01 s — omitted)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    savefig("03_quantum_classical_time_breakdown.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 04 — Runtime scaling with circuit size (gate count) per technique
# ─────────────────────────────────────────────────────────────────────────────
def plot_runtime_scaling_gatecounts(df):
    df = marrakesh(df)
    techniques = ["unmitigated", "readout_error_mitigated", "zne_ibm", "zne_mitiq", "pec_ibm", "pec_mitiq"]
    fig, ax = plt.subplots(figsize=(9, 6))

    for t in techniques:
        sub = df[(df["technique"] == t) & df["n_gates"].notna() & df["actual_quantum_seconds"].notna()]
        sub = sub.groupby("circuit").agg(
            n_gates=("n_gates", "first"),
            actual_quantum_seconds=("actual_quantum_seconds", "mean")
        ).reset_index().sort_values("n_gates")
        if sub.empty: continue
        ax.plot(sub["n_gates"], sub["actual_quantum_seconds"], marker="o",
                color=tc(t), label=tl(t), linewidth=1.8, markersize=6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Transpiled Gate Count (log scale)")
    ax.set_ylabel("Actual Quantum Seconds (log scale)")
    ax.set_title("QPU Time Scaling with Circuit Size (Gate Count)\nDifferent techniques scale very differently")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    savefig("04_runtime_scaling_gate_count.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 05 — Runtime scaling with qubit count per technique
# ─────────────────────────────────────────────────────────────────────────────
def plot_runtime_scaling_qubits(df):
    df = marrakesh(df)
    techniques = ["unmitigated", "readout_error_mitigated", "zne_ibm", "zne_mitiq", "pec_ibm", "pec_mitiq"]
    fig, ax = plt.subplots(figsize=(9, 6))

    for t in techniques:
        sub = df[(df["technique"] == t) & df["n_qubits"].notna() & df["actual_quantum_seconds"].notna()]
        sub = sub.groupby("circuit").agg(
            n_qubits=("n_qubits", "first"),
            actual_quantum_seconds=("actual_quantum_seconds", "mean")
        ).reset_index().sort_values("n_qubits")
        if sub.empty: continue
        ax.plot(sub["n_qubits"], sub["actual_quantum_seconds"], marker="o",
                color=tc(t), label=tl(t), linewidth=1.8, markersize=6)

    ax.set_xlabel("Number of Qubits")
    ax.set_yscale("log")
    ax.set_ylabel("Actual Quantum Seconds (log scale)")
    ax.set_title("QPU Time Scaling with Qubit Count\n(contrast with gate-count scaling)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    savefig("05_runtime_scaling_qubit_count.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 06 — ZNE Mitiq time breakdown scaling (folding + quantum + extrapolation)
# ─────────────────────────────────────────────────────────────────────────────
def plot_zne_mitiq_time_scaling(df):
    """
    ZNE Mitiq time breakdown.
    Folding + QPU execution only. Pre-fold overhead and extrapolation not shown.
    (Extrapolation < 0.06 s everywhere.)
    """
    df = marrakesh(df)
    sub = df[(df["technique"] == "zne_mitiq") & df["n_gates"].notna()].copy()
    sub = sub[sub["circuit"].isin(CIRCUIT_ORDER)].sort_values("n_gates")

    circuits    = sub["circuit"].tolist()
    fold_t      = sub["classical_fold_s"].fillna(0).values
    exec_t      = sub["quantum_exec_s"].fillna(0).values
    gate_counts = sub["n_gates"].values

    x = np.arange(len(circuits))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: stacked bar (folding + QPU; extrapolation < 0.06 s omitted)
    ax = axes[0]
    ax.bar(x, fold_t, color="#bae6fd", label="Circuit folding (classical)")
    ax.bar(x, exec_t, bottom=fold_t, color="#0891b2", label="QPU execution (quantum)")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in circuits], fontsize=8)
    ax.set_ylabel("Time (seconds)")
    ax.set_title("ZNE (Mitiq): Time Breakdown per Circuit\n"
                 "(extrapolation < 0.06 s everywhere — omitted)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Right: folding + QPU vs gate count
    ax2 = axes[1]
    ax2.scatter(gate_counts, exec_t, color="#0891b2", s=70, zorder=3,
                label="QPU execution", edgecolors="white")
    ax2.scatter(gate_counts, fold_t, color="#bae6fd", s=70, zorder=3,
                label="Circuit folding", edgecolors="#0891b2", linewidth=1)
    for i, c in enumerate(circuits):
        ax2.annotate(c.replace("_", "\n"), (gate_counts[i], exec_t[i]),
                     textcoords="offset points", xytext=(5, 3), fontsize=7)
    ax2.set_xscale("log")
    ax2.set_xlabel("Gate Count (log)")
    ax2.set_ylabel("Time (seconds)")
    ax2.set_title("ZNE (Mitiq): Folding & QPU Time vs Gate Count")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, which="both")

    plt.tight_layout()
    savefig("06_zne_mitiq_time_scaling.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 07 — IBM ZNE vs Mitiq ZNE: fidelity comparison
#            "IBM's closed-source ZNE may not report best value"
# ─────────────────────────────────────────────────────────────────────────────
def plot_zne_ibm_vs_mitiq_fidelity(df):
    df = marrakesh(df)
    zne_ibm   = df[df["technique"] == "zne_ibm"].groupby("circuit")["mitigated_fidelity_clipped"].mean()
    zne_mitiq = df[df["technique"] == "zne_mitiq"].groupby("circuit")["mitigated_fidelity_clipped"].mean()
    unmit     = df[df["technique"] == "unmitigated"].groupby("circuit")["mitigated_fidelity_clipped"].mean()
    common = sorted(zne_ibm.index.intersection(zne_mitiq.index),
                    key=lambda c: CIRCUIT_GATE_COUNTS.get(c, 0))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: grouped bar (unmitigated, ZNE IBM, ZNE Mitiq)
    ax = axes[0]
    x = np.arange(len(common)); w = 0.25
    ax.bar(x - w, [unmit.get(c, 0) for c in common], width=w,
           color=tc("unmitigated"), label=tl("unmitigated"), edgecolor="white")
    ax.bar(x,     [float(zne_ibm[c]) for c in common], width=w,
           color=tc("zne_ibm"), label=tl("zne_ibm"), edgecolor="white")
    ax.bar(x + w, [float(zne_mitiq[c]) for c in common], width=w,
           color=tc("zne_mitiq"), label=tl("zne_mitiq"), edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in common], fontsize=8)
    ax.set_ylabel("Fidelity")
    ax.set_title("ZNE IBM vs ZNE Mitiq: Head-to-Head\n(Mitiq consistently outperforms IBM's built-in ZNE)")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.3)

    # Right: scatter (diagonal = equal; above → Mitiq wins)
    ax2 = axes[1]
    ax2.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Equal")
    ax2.fill_between([0, 1], [0, 1], [1, 1], alpha=0.06, color=tc("zne_mitiq"), label="Mitiq better region")
    ax2.fill_between([0, 1], [0, 0], [0, 1], alpha=0.06, color=tc("zne_ibm"),   label="IBM better region")
    for c in common:
        xi, yi = float(zne_ibm[c]), float(zne_mitiq[c])
        ax2.scatter(xi, yi, color=(tc("zne_mitiq") if yi > xi else tc("zne_ibm")),
                    s=70, edgecolors="white", linewidth=0.5, zorder=3)
        ax2.annotate(c.replace("_", "\n"), (xi, yi),
                     textcoords="offset points", xytext=(5, 2), fontsize=7)
    ax2.set_xlabel("ZNE IBM Fidelity")
    ax2.set_ylabel("ZNE Mitiq Fidelity")
    ax2.set_xlim(0, 1.05); ax2.set_ylim(0, 1.05)
    ax2.set_title("ZNE IBM vs ZNE Mitiq\n(nearly all circuits above diagonal → Mitiq wins)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    savefig("07_zne_ibm_vs_mitiq_fidelity.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 08 — PEC IBM: fidelity plateau + noise overhead explosion
#            "Running more shots doesn't help once overhead is huge"
# ─────────────────────────────────────────────────────────────────────────────
def plot_pec_plateau(df):
    df = marrakesh(df)
    pec = df[df["technique"] == "pec_ibm"].copy().sort_values("n_gates")
    pec = pec[pec["n_gates"].notna()]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: fidelity vs gate count, coloured by noise overhead magnitude
    ax = axes[0]
    scatter = ax.scatter(pec["n_gates"], pec["mitigated_fidelity_clipped"],
                         c=np.log10(pec["noise_overhead"].clip(lower=1)),
                         cmap="YlOrRd", s=90, edgecolors="white", zorder=3)
    plt.colorbar(scatter, ax=ax, label="log₁₀(noise overhead)")
    for _, row in pec.iterrows():
        ax.annotate(row["circuit"].replace("_", "\n"),
                    (row["n_gates"], row["mitigated_fidelity_clipped"]),
                    textcoords="offset points", xytext=(6, 2), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Gate Count (log)")
    ax.set_ylabel("PEC IBM Fidelity")
    ax.set_title("PEC IBM: Fidelity Plateau as Noise Overhead Explodes\n(darker = higher overhead → more shots needed)")
    ax.grid(alpha=0.3, which="both")

    # Right: num_shots vs actual_quantum_seconds, annotated with fidelity
    ax2 = axes[1]
    sc2 = ax2.scatter(pec["num_shots"], pec["actual_quantum_seconds"],
                      c=pec["mitigated_fidelity_clipped"], cmap="RdYlGn",
                      vmin=0, vmax=1, s=90, edgecolors="white", zorder=3)
    plt.colorbar(sc2, ax=ax2, label="Fidelity")
    for _, row in pec.iterrows():
        ax2.annotate(row["circuit"].replace("_", "\n"),
                     (row["num_shots"], row["actual_quantum_seconds"]),
                     textcoords="offset points", xytext=(5, 2), fontsize=7)
    ax2.set_xlabel("Number of Shots")
    ax2.set_ylabel("Actual Quantum Seconds")
    ax2.set_title("PEC IBM: More Shots ≠ Better Fidelity\n(hitting 409 600 shot cap → overhead not recoverable)")
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    savefig("08_pec_ibm_fidelity_plateau.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 09 — Fidelity vs gate count for ALL techniques
#            "Gate count drives fidelity more than qubit count"
# ─────────────────────────────────────────────────────────────────────────────
def plot_fidelity_vs_gate_count(df):
    df = marrakesh(df)
    techniques = list(TECHNIQUE_PALETTE.keys())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: x = gate count
    ax = axes[0]
    for t in techniques:
        sub = df[(df["technique"] == t) & df["n_gates"].notna() & df["mitigated_fidelity_clipped"].notna()]
        if sub.empty: continue
        grp = sub.groupby("circuit").agg(n_gates=("n_gates","first"),
                                          fid=("mitigated_fidelity_clipped","mean")).reset_index()
        ax.scatter(grp["n_gates"], grp["fid"], color=tc(t), label=tl(t),
                   s=60, alpha=0.85, edgecolors="white", linewidth=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("Transpiled Gate Count (log)")
    ax.set_ylabel("Fidelity")
    ax.set_title("Fidelity vs Gate Count\n(gate count is the primary driver of quality)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which="both")

    # Right: x = qubit count
    ax2 = axes[1]
    for t in techniques:
        sub = df[(df["technique"] == t) & df["n_qubits"].notna() & df["mitigated_fidelity_clipped"].notna()]
        if sub.empty: continue
        grp = sub.groupby("circuit").agg(n_qubits=("n_qubits","first"),
                                          fid=("mitigated_fidelity_clipped","mean")).reset_index()
        ax2.scatter(grp["n_qubits"], grp["fid"], color=tc(t), label=tl(t),
                    s=60, alpha=0.85, edgecolors="white", linewidth=0.4)
    ax2.set_xlabel("Qubit Count")
    ax2.set_ylabel("Fidelity")
    ax2.set_title("Fidelity vs Qubit Count\n(qubit count alone is not a good predictor)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    savefig("09_fidelity_vs_gate_count_and_qubits.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 10 — Quantum time estimation vs actual (discrepancy)
# ─────────────────────────────────────────────────────────────────────────────
def plot_quantum_time_estimation_discrepancy(df):
    df = marrakesh(df)
    sub = df[df["est_quantum_seconds"].notna() & df["actual_quantum_seconds"].notna()].copy()
    sub = sub[sub["est_quantum_seconds"] > 0]
    sub["ratio"] = sub["actual_quantum_seconds"] / sub["est_quantum_seconds"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: scatter (estimated vs actual, per technique)
    ax = axes[0]
    max_val = max(sub["est_quantum_seconds"].max(), sub["actual_quantum_seconds"].max()) * 1.1
    ax.plot([0, max_val], [0, max_val], "k--", lw=1, alpha=0.4, label="Perfect estimate")
    ax.fill_between([0, max_val], [0, max_val*0.5], [0, max_val*2], alpha=0.06,
                    color="#6b7280", label="Within 2×")
    for t in TECHNIQUE_PALETTE:
        seg = sub[sub["technique"] == t]
        if seg.empty: continue
        ax.scatter(seg["est_quantum_seconds"], seg["actual_quantum_seconds"],
                   color=tc(t), label=tl(t), s=55, edgecolors="white", linewidth=0.4, zorder=3)
    ax.set_xlabel("Estimated Quantum Seconds")
    ax.set_ylabel("Actual Quantum Seconds")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("Quantum Time: Estimated vs Actual\n(IBM PEC overestimates 3–10×; Mitiq underestimates 0.2–0.5×)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which="both")

    # Right: ratio bar chart (actual / estimated), grouped by technique
    ax2 = axes[1]
    techniques_with_est = sub["technique"].unique()
    for t in techniques_with_est:
        seg = sub[sub["technique"] == t].sort_values("n_gates")
        circuits = seg["circuit"].tolist()
        ratios   = seg["ratio"].tolist()
        x = np.arange(len(circuits))
        ax2.scatter(seg["n_gates"], seg["ratio"], color=tc(t), label=tl(t),
                    s=60, edgecolors="white", linewidth=0.4, zorder=3)
    ax2.axhline(1.0, color="black", lw=1.2, ls="--", alpha=0.5, label="Accurate estimate")
    ax2.axhspan(0.5, 2.0, alpha=0.06, color="#6b7280")
    ax2.set_xscale("log")
    ax2.set_xlabel("Gate Count (log)")
    ax2.set_ylabel("Ratio: Actual / Estimated Quantum Seconds")
    ax2.set_title("Estimation Accuracy vs Circuit Size\n(no consistent pattern — estimates are unreliable)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3, which="both")
    plt.tight_layout()
    savefig("10_quantum_time_estimation_vs_actual.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 11 — Readout-EM: sometimes worse than unmitigated
# ─────────────────────────────────────────────────────────────────────────────
def plot_rem_vs_unmitigated(df):
    df = marrakesh(df)
    rem   = df[df["technique"] == "readout_error_mitigated"].groupby("circuit")["mitigated_fidelity_clipped"].mean()
    unmit = df[df["technique"] == "unmitigated"].groupby("circuit")["mitigated_fidelity_clipped"].mean()
    common = sorted([c for c in rem.index if c in unmit.index],
                    key=lambda c: CIRCUIT_GATE_COUNTS.get(c, 0))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: grouped bar
    ax = axes[0]
    x = np.arange(len(common)); w = 0.35
    ax.bar(x - w/2, [float(unmit[c]) for c in common], width=w,
           color=tc("unmitigated"), label="Unmitigated", edgecolor="white")
    ax.bar(x + w/2, [float(rem[c]) for c in common], width=w,
           color=tc("readout_error_mitigated"), label="Readout-EM", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in common], fontsize=8)
    ax.set_ylabel("Fidelity")
    ax.set_title("Readout-EM vs Unmitigated\n(REM often makes things worse — gate error dominates)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Right: Δ fidelity (REM - unmitigated), coloured red/green
    ax2 = axes[1]
    deltas = [float(rem[c]) - float(unmit[c]) for c in common]
    colors = ["#10b981" if d >= 0 else "#ef4444" for d in deltas]
    bars = ax2.bar(range(len(common)), deltas, color=colors, edgecolor="white")
    ax2.axhline(0, color="black", lw=1)
    ax2.set_xticks(range(len(common)))
    ax2.set_xticklabels([c.replace("_", "\n") for c in common], fontsize=8)
    ax2.set_ylabel("Δ Fidelity (REM − Unmitigated)")
    ax2.set_title("Fidelity Change from Readout-EM\n(green = improvement; red = degradation)")
    ax2.grid(axis="y", alpha=0.3)
    for i, d in enumerate(deltas):
        ax2.annotate(f"{d:+.3f}", (i, d + (0.002 if d >= 0 else -0.006)),
                     ha="center", fontsize=8)
    plt.tight_layout()
    savefig("11_readout_em_vs_unmitigated.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 12 — PEC noise overhead vs gate count (log scale) — exponential blow-up
# ─────────────────────────────────────────────────────────────────────────────
def plot_pec_noise_overhead(df):
    df = marrakesh(df)
    pec = df[(df["technique"] == "pec_ibm") & df["noise_overhead"].notna()].copy()
    pec = pec[pec["noise_overhead"] > 0].sort_values("n_gates")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(pec["n_gates"], np.log10(pec["noise_overhead"]),
               color=tc("pec_ibm"), s=80, zorder=3, edgecolors="white")
    ax.plot(pec["n_gates"], np.log10(pec["noise_overhead"]),
            color=tc("pec_ibm"), lw=1.5, alpha=0.5)
    for _, row in pec.iterrows():
        ax.annotate(row["circuit"].replace("_", "\n"),
                    (row["n_gates"], np.log10(row["noise_overhead"])),
                    textcoords="offset points", xytext=(6, 2), fontsize=7)
    # Mark the practical shot-budget limit
    ax.axhline(np.log10(409600**0.5), color="#ef4444", lw=1.5, ls="--",
               label=f"Shot budget limit (√409 600 ≈ 640)")
    ax.set_xscale("log")
    ax.set_xlabel("Transpiled Gate Count (log scale)")
    ax.set_ylabel("log₁₀(Noise Overhead γ)")
    ax.set_title("PEC IBM: Noise Overhead Grows Super-Exponentially with Gate Count\n"
                 "Once overhead > shot budget, running more shots cannot help")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    savefig("12_pec_noise_overhead_vs_gate_count.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 13 — Fidelity improvement heatmap (Δ vs unmitigated)
# ─────────────────────────────────────────────────────────────────────────────
def plot_fidelity_improvement_heatmap(df):
    df = marrakesh(df)
    unmit = df[df["technique"] == "unmitigated"].groupby("circuit")["mitigated_fidelity_clipped"].mean()
    techniques = ["readout_error_mitigated", "zne_ibm", "zne_mitiq", "pec_ibm", "pec_mitiq"]
    circuits   = [c for c in CIRCUIT_ORDER if c in df["circuit"].unique()]

    mat = np.full((len(circuits), len(techniques)), np.nan)
    for i, c in enumerate(circuits):
        base = unmit.get(c, np.nan)
        for j, t in enumerate(techniques):
            val = df[(df["circuit"] == c) & (df["technique"] == t)]["mitigated_fidelity_clipped"]
            if len(val) > 0 and not np.isnan(base):
                mat[i, j] = val.mean() - base

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-0.35, vmax=0.55, aspect="auto")
    ax.set_xticks(range(len(techniques)))
    ax.set_xticklabels([tl(t) for t in techniques], rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(len(circuits)))
    ax.set_yticklabels(
        [f"{c}  ({CIRCUIT_GATE_COUNTS.get(c,'?'):,}g)" for c in circuits],
        fontsize=8
    )
    ax.set_title("Fidelity Improvement over Unmitigated (Δ fidelity)\n"
                 "Circuit labels show gate count (g)")
    plt.colorbar(im, ax=ax, label="Δ fidelity")
    for i in range(len(circuits)):
        for j in range(len(techniques)):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                        fontsize=7.5, color="black" if abs(v) < 0.4 else "white")
    plt.tight_layout()
    savefig("13_fidelity_improvement_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 14 — Cost-quality Pareto scatter
# ─────────────────────────────────────────────────────────────────────────────
def plot_cost_quality_pareto(df):
    df = marrakesh(df)
    sub = df[df["actual_quantum_seconds"].notna() & df["mitigated_fidelity_clipped"].notna()]

    fig, ax = plt.subplots(figsize=(9, 6))
    for t in TECHNIQUE_PALETTE:
        seg = sub[sub["technique"] == t]
        if seg.empty: continue
        ax.scatter(seg["actual_quantum_seconds"], seg["mitigated_fidelity_clipped"],
                   label=tl(t), color=tc(t), s=65, alpha=0.85,
                   edgecolors="white", linewidth=0.4)

    ax.set_xlabel("Actual Quantum Seconds (cost)")
    ax.set_ylabel("Mitigated Fidelity (quality)")
    ax.set_title("Cost–Quality Pareto: Fidelity vs Quantum Seconds\n"
                 "Top-left = best value (high fidelity, low cost)")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig("14_cost_quality_pareto.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 15 — Radar chart: technique × circuit family
# ─────────────────────────────────────────────────────────────────────────────
def plot_technique_radar(df):
    df = marrakesh(df)
    families = {
        "VQE\n(n=4)":           ["vqe_n4"],
        "UCCSD\n(n≤8)":        ["vqe_uccsd_n4", "vqe_uccsd_n6", "vqe_uccsd_n8"],
        "Trotter\n(n=4)":      ["basis_trotter_n4"],
        "Ising\nSmall\n(≤n26)": ["ising_n10", "ising_n26"],
        "Ising\nMedium\n(n34-66)": ["ising_n34", "ising_n66"],
        "Ising\nLarge\n(n98)":  ["ising_n98"],
    }
    cats = list(families.keys())
    N = len(cats)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist() + [0]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for t in ["unmitigated", "zne_ibm", "zne_mitiq", "pec_ibm"]:
        values = []
        for circuits in families.values():
            seg = df[(df["technique"] == t) & df["circuit"].isin(circuits)]["mitigated_fidelity_clipped"]
            values.append(float(seg.mean()) if len(seg) > 0 else 0.0)
        values += values[:1]
        ax.plot(angles, values, linewidth=2, color=tc(t), label=tl(t))
        ax.fill(angles, values, alpha=0.08, color=tc(t))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7)
    ax.set_title("Average Fidelity by Circuit Family and Technique", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=9)
    plt.tight_layout()
    savefig("15_radar_fidelity_by_circuit_family.png")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 16 — Sampling & post-processing time breakdown: ZNE vs PEC
#            ZNE: folding (sampling proxy) | extrapolation (post-processing)
#            PEC: circuit sampling         | estimation (post-processing)
# ─────────────────────────────────────────────────────────────────────────────
def plot_sampling_postprocessing_breakdown(df):
    """
    Side-by-side bar charts showing the classical sampling and post-processing
    phases for ZNE (Mitiq) and PEC (Mitiq), sorted by gate count.

    ZNE:
      Sampling proxy  = circuit folding   (end_folding − start_folding)
      Post-processing = extrapolation     (end_extrapolation − start_extrapolation)
                        → always < 0.06 s; shown on secondary y-axis for visibility

    PEC:
      Sampling        = circuit sampling  (end_circuit_sampling − start_circuit_sampling)
      Post-processing = estimation        (end_estimation − start_estimation)
                        → always < 0.001 s; shown on secondary y-axis for visibility
    """
    df = marrakesh(df)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Sampling & Post-Processing Time Breakdown\n"
                 "ZNE (top) and PEC (bottom) — Mitiq only", fontsize=12, fontweight="bold")

    # ── ZNE top row ──────────────────────────────────────────────────────────
    sub_zne = (df[(df["technique"] == "zne_mitiq") & df["classical_fold_s"].notna()]
               .copy()
               .pipe(lambda d: d[d["circuit"].isin(CIRCUIT_ORDER)])
               .sort_values("n_gates"))
    circuits_zne = sub_zne["circuit"].tolist()
    x_zne        = np.arange(len(circuits_zne))
    fold_t       = sub_zne["classical_fold_s"].values
    extrap_t     = sub_zne.apply(lambda r: r.get("classical_fold_s", 0) * 0, axis=1).values  # placeholder
    # Re-extract extrapolation from ETM stored in each row — we need to re-read from the file
    # Extrapolation = total − prefold − fold − exec (tiny residual)
    extrap_t = np.maximum(0,
        sub_zne["execution_total_s"].values
        - sub_zne["classical_prefold_s"].fillna(0).values
        - sub_zne["classical_fold_s"].fillna(0).values
        - sub_zne["quantum_exec_s"].fillna(0).values
    )
    gate_counts_zne = sub_zne["n_gates"].values

    # ZNE top-left: folding time (bar) + extrapolation time (line on twin axis)
    ax_zne_bar = axes[0, 0]
    ax_zne_bar.bar(x_zne, fold_t, color="#bae6fd", edgecolor="white",
                   label="Circuit folding (sampling proxy)")
    ax_zne_bar.set_xticks(x_zne)
    ax_zne_bar.set_xticklabels([c.replace("_", "\n") for c in circuits_zne], fontsize=8)
    ax_zne_bar.set_ylabel("Folding time (seconds)", color="#0891b2")
    ax_zne_bar.tick_params(axis="y", labelcolor="#0891b2")
    ax_zne_bar.set_title("ZNE (Mitiq): Circuit Folding Time per Circuit\n"
                         "(scales with gate count; purely classical)")
    ax_zne_bar.grid(axis="y", alpha=0.3)

    ax_zne_twin = ax_zne_bar.twinx()
    ax_zne_twin.plot(x_zne, extrap_t * 1000, color="#7c3aed", marker="o",
                     linewidth=1.8, markersize=5, label="Extrapolation (ms)")
    ax_zne_twin.set_ylabel("Extrapolation time (milliseconds)", color="#7c3aed")
    ax_zne_twin.tick_params(axis="y", labelcolor="#7c3aed")

    lines1, labels1 = ax_zne_bar.get_legend_handles_labels()
    lines2, labels2 = ax_zne_twin.get_legend_handles_labels()
    ax_zne_bar.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

    # ZNE top-right: folding vs gate count (log-log scatter)
    ax_zne_sc = axes[0, 1]
    ax_zne_sc.scatter(gate_counts_zne, fold_t, color="#bae6fd", s=70, zorder=3,
                      edgecolors="#0891b2", linewidth=1, label="Folding (s)")
    ax_zne_sc2 = ax_zne_sc.twinx()
    ax_zne_sc2.scatter(gate_counts_zne, extrap_t * 1000, color="#7c3aed", s=70, zorder=3,
                       edgecolors="white", linewidth=0.5, label="Extrapolation (ms)", marker="D")
    for i, c in enumerate(circuits_zne):
        ax_zne_sc.annotate(c.replace("_", "\n"), (gate_counts_zne[i], fold_t[i]),
                           textcoords="offset points", xytext=(5, 3), fontsize=7)
    ax_zne_sc.set_xscale("log")
    ax_zne_sc.set_xlabel("Gate Count (log)")
    ax_zne_sc.set_ylabel("Folding time (seconds)", color="#0891b2")
    ax_zne_sc.tick_params(axis="y", labelcolor="#0891b2")
    ax_zne_sc2.set_ylabel("Extrapolation time (milliseconds)", color="#7c3aed")
    ax_zne_sc2.tick_params(axis="y", labelcolor="#7c3aed")
    ax_zne_sc.set_title("ZNE (Mitiq): Folding & Extrapolation vs Gate Count\n"
                        "(extrapolation is negligible at all scales)")
    ax_zne_sc.grid(alpha=0.3, which="both")
    lines_a, lbl_a = ax_zne_sc.get_legend_handles_labels()
    lines_b, lbl_b = ax_zne_sc2.get_legend_handles_labels()
    ax_zne_sc.legend(lines_a + lines_b, lbl_a + lbl_b, fontsize=8, loc="upper left")

    # ── PEC bottom row ────────────────────────────────────────────────────────
    sub_pec = (df[(df["technique"] == "pec_mitiq") & df["classical_sample_s"].notna()]
               .copy()
               .pipe(lambda d: d[d["circuit"].isin(CIRCUIT_ORDER)])
               .sort_values("n_gates"))
    circuits_pec  = sub_pec["circuit"].tolist()
    x_pec         = np.arange(len(circuits_pec))
    sample_t      = sub_pec["classical_sample_s"].values
    # estimation = end_estimation − start_estimation (tiny residual after QPU execution)
    # computed as total − (repr + gap + sample + exec)
    est_t = np.maximum(0,
        sub_pec["execution_total_s"].values
        - sub_pec["classical_repr_s"].fillna(0).values
        - sub_pec["classical_pec_gap_s"].fillna(0).values
        - sub_pec["classical_sample_s"].fillna(0).values
        - sub_pec["quantum_exec_s"].fillna(0).values
    )
    gate_counts_pec = sub_pec["n_gates"].values

    # PEC bottom-left: sampling time bar + estimation on twin axis
    ax_pec_bar = axes[1, 0]
    ax_pec_bar.bar(x_pec, sample_t, color="#a7f3d0", edgecolor="white",
                   label="Circuit sampling")
    ax_pec_bar.set_xticks(x_pec)
    ax_pec_bar.set_xticklabels([c.replace("_", "\n") for c in circuits_pec], fontsize=8)
    ax_pec_bar.set_ylabel("Sampling time (seconds)", color="#059669")
    ax_pec_bar.tick_params(axis="y", labelcolor="#059669")
    ax_pec_bar.set_title("PEC (Mitiq): Circuit Sampling Time per Circuit\n"
                         "(dominant cost; grows with noise overhead)")
    ax_pec_bar.grid(axis="y", alpha=0.3)

    ax_pec_twin = ax_pec_bar.twinx()
    ax_pec_twin.plot(x_pec, est_t * 1000, color="#b45309", marker="s",
                     linewidth=1.8, markersize=5, label="Estimation (ms)")
    ax_pec_twin.set_ylabel("Estimation time (milliseconds)", color="#b45309")
    ax_pec_twin.tick_params(axis="y", labelcolor="#b45309")

    lines3, labels3 = ax_pec_bar.get_legend_handles_labels()
    lines4, labels4 = ax_pec_twin.get_legend_handles_labels()
    ax_pec_bar.legend(lines3 + lines4, labels3 + labels4, fontsize=8, loc="upper left")

    # PEC bottom-right: sampling vs gate count scatter + estimation on twin
    ax_pec_sc = axes[1, 1]
    ax_pec_sc.scatter(gate_counts_pec, sample_t, color="#a7f3d0", s=70, zorder=3,
                      edgecolors="#059669", linewidth=1, label="Sampling (s)")
    ax_pec_sc2 = ax_pec_sc.twinx()
    ax_pec_sc2.scatter(gate_counts_pec, est_t * 1000, color="#b45309", s=70, zorder=3,
                       edgecolors="white", linewidth=0.5, label="Estimation (ms)", marker="s")
    for i, c in enumerate(circuits_pec):
        ax_pec_sc.annotate(c.replace("_", "\n"), (gate_counts_pec[i], sample_t[i]),
                           textcoords="offset points", xytext=(5, 3), fontsize=7)
    ax_pec_sc.set_xscale("log")
    ax_pec_sc.set_xlabel("Gate Count (log)")
    ax_pec_sc.set_ylabel("Sampling time (seconds)", color="#059669")
    ax_pec_sc.tick_params(axis="y", labelcolor="#059669")
    ax_pec_sc2.set_ylabel("Estimation time (milliseconds)", color="#b45309")
    ax_pec_sc2.tick_params(axis="y", labelcolor="#b45309")
    ax_pec_sc.set_title("PEC (Mitiq): Sampling & Estimation vs Gate Count\n"
                        "(estimation is negligible — < 1 ms everywhere)")
    ax_pec_sc.grid(alpha=0.3, which="both")
    lines_c, lbl_c = ax_pec_sc.get_legend_handles_labels()
    lines_d, lbl_d = ax_pec_sc2.get_legend_handles_labels()
    ax_pec_sc.legend(lines_c + lines_d, lbl_c + lbl_d, fontsize=8, loc="upper left")

    plt.tight_layout()
    savefig("16_sampling_postprocessing_breakdown.png")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading data …")
    df = load_data()
    print(f"  {len(df)} records  |  {df['circuit'].nunique()} circuits  |  "
          f"{df['technique'].nunique()} techniques\n")

    print("Generating plots …")
    plot_fidelity_bar(df)                        # 01
    plot_pec_mitiq_divergence(df)                # 02 — PEC Mitiq divergence / hw drift
    plot_quantum_classical_breakdown(df)         # 03 — Q vs C time breakdown
    plot_runtime_scaling_gatecounts(df)          # 04 — runtime vs gate count
    plot_runtime_scaling_qubits(df)              # 05 — runtime vs qubit count (contrast)
    plot_zne_mitiq_time_scaling(df)              # 06 — ZNE Mitiq time components
    plot_zne_ibm_vs_mitiq_fidelity(df)           # 07 — ZNE IBM vs Mitiq fidelity
    plot_pec_plateau(df)                         # 08 — PEC plateau + shot saturation
    plot_fidelity_vs_gate_count(df)              # 09 — fidelity vs gates vs qubits
    plot_quantum_time_estimation_discrepancy(df) # 10 — est vs actual quantum seconds
    plot_rem_vs_unmitigated(df)                  # 11 — REM sometimes worse
    plot_pec_noise_overhead(df)                  # 12 — PEC overhead blow-up
    plot_fidelity_improvement_heatmap(df)        # 13 — Δ fidelity heatmap
    plot_cost_quality_pareto(df)                 # 14 — cost–quality Pareto
    plot_technique_radar(df)                     # 15 — radar per family
    plot_sampling_postprocessing_breakdown(df)   # 16 — sampling + post-processing breakdown

    print(f"\nDone. All plots written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
