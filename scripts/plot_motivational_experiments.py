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

DATA_ROOT = "/home/owen/Downloads/pec_pna_zna_profile"
OUT_DIR   = "outputs/plots"
os.makedirs(OUT_DIR, exist_ok=True)

# Backend selection ────────────────────────────────────────────────────────────
# Most plots show a single backend: the same circuit may have been run on several,
# and averaging across them would silently mix hardware calibrations. PRIMARY_BACKEND
# picks which one those plots use — see primary().
PRIMARY_BACKEND = "ibm_fez"

# The hardware-comparison plots (17, 18, 23) instead put two backends side by side.
COMPARE_BACKENDS = ["ibm_marrakesh", "ibm_fez"]

# Host-profiler CSVs (plot 24). They sit next to the result JSON of the run they
# profiled, one per technique, so the location is derived from the loaded data
# rather than hardcoded — see find_profiled_run().
PROFILER_CSV_BY_TECHNIQUE = {
    "pec_mitiq": "motivational_exp_pec.csv",
    "zne_mitiq": "motivational_exp_zne.csv",
    "pna_ibm":   "motivational_exp_pna.csv",
}

# Pin plot 24 to one run as ("<exp_folder>", "<backend>", "<circuit>"); None auto-selects.
RESOURCE_PLOT_RUN = None

TECHNIQUE_PALETTE = {
    "unmitigated":             "#6b7280",
    "readout_error_mitigated": "#f59e0b",
    "zne_ibm":                 "#3b82f6",
    "zne_mitiq":               "#06b6d4",
    "pec_ibm":                 "#10b981",
    "pec_mitiq":               "#ef4444",
    "pna_ibm":                 "#8b5cf6",
}

TECHNIQUE_LABELS = {
    "unmitigated":             "Unmitigated",
    "readout_error_mitigated": "Readout-EM",
    "zne_ibm":                 "ZNE (IBM)",
    "zne_mitiq":               "ZNE (Mitiq)",
    "pec_ibm":                 "PEC (IBM)",
    "pec_mitiq":               "PEC (Mitiq)",
    "pna_ibm":                 "PNA (IBM)",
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
    "vqe_uccsd_n6", "vqe_uccsd_n8", "vqe_uccsd_n28",
]

# ─── Data loading ─────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    rows = []
    for json_file in sorted(glob.glob(os.path.join(DATA_ROOT, "**", "*.json"), recursive=True)):
        # Paths are parsed relative to DATA_ROOT so the loader works regardless of
        # where the data lives: <exp_folder>/<backend>/<circuit>/<result>.json
        #
        # Only the last three components are fixed — the harness has nested the run
        # under a varying number of timestamp folders across rounds (one level in the
        # 20260916 runs, an outer+inner pair in the 20260918 ones). Everything above
        # backend/ is therefore folded into exp_folder rather than being required to
        # be a single level, which would silently drop every file in a deeper layout.
        parts = os.path.relpath(json_file, DATA_ROOT).split(os.sep)
        if len(parts) < 4:
            continue
        exp_folder = os.path.join(*parts[:-3])
        backend, circuit, fname = parts[-3:]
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
        # quantum_usage_data.metadata is a dict on some runs and a per-PUB list on
        # others (one entry per submitted circuit); take the first entry so the
        # resilience/layer-noise fields below resolve either way.
        qud_meta = qud.get("metadata")
        qud_meta = qud_meta[0] if isinstance(qud_meta, list) and qud_meta else qud_meta
        qud_meta = qud_meta if isinstance(qud_meta, dict) else {}
        actual   = qud.get("actual",   {}) if isinstance(qud.get("actual"),   dict) else {}
        est      = qud.get("estimation", {}) if isinstance(qud.get("estimation"), dict) else {}
        _metrics = qud.get("metrics")
        _metrics = _metrics[0] if isinstance(_metrics, list) and _metrics else _metrics
        bss      = (_metrics or {}).get("bss", {}) if isinstance(_metrics, dict) else {}
        res      = qud_meta.get("resilience", {}) if isinstance(qud_meta.get("resilience"), dict) else {}
        nms      = meta.get("noise_model_summary") if isinstance(meta.get("noise_model_summary"), dict) else {}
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
            "pna_ibm_result":                 "pna_ibm",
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
            # Sampling overhead γ. IBM Runtime reports it under the resilience
            # layer-noise block; locally-built noise models (e.g. the Pauli-Lindblad
            # model PNA fits from calibration) report the same quantity as
            # metadata.noise_model_summary.gamma.
            "noise_overhead":         (res.get("layer_noise") or {}).get("noise_overhead")
                                      or nms.get("gamma"),
            "noise_model":            meta.get("noise_model"),
            "noise_total_rate":       nms.get("total_rate"),
            "measured_one_norm":      meta.get("measured_one_norm"),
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

def primary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return rows restricted to PRIMARY_BACKEND.
    This is necessary because a circuit may have duplicate runs on more than one
    backend (e.g. vqe_n4 on both ibm_marrakesh and ibm_fez). Averaging across them
    would silently mix different hardware calibrations. Circuits that only exist on
    one backend are unaffected by the filter.

    Unmitigated data for all ibm_marrakesh circuits (including VQE) comes exclusively
    from data/relevant_exp/unmitigated_runs_on_marrakesh/ — there is exactly one
    unmitigated row per (ibm_marrakesh, circuit) pair, so no averaging hazard exists.
    """
    return df[df["backend"] == PRIMARY_BACKEND].copy()


def backend_label(df: pd.DataFrame, backend: str, sep: str = "\n") -> str:
    """
    Backend name plus its mean expected success probability, e.g.
    "ibm_fez\n(ESP≈0.86)". Falls back to the bare name when the dataset carries no
    ESP for that backend, so the label works for any backend rather than relying on
    hardcoded numbers.
    """
    esp = df.loc[df["backend"] == backend, "expected_success_prob"].dropna()
    return f"{backend}{sep}(ESP≈{esp.mean():.2f})" if len(esp) else backend


def find_profiled_run(df: pd.DataFrame, techniques):
    """
    Locate a run folder under DATA_ROOT that carries, for every technique in
    `techniques`, both a result JSON (already in `df`) and its host-profiler CSV.

    The profiler CSVs are never indexed by load_data() — it only globs *.json — so
    the folder is rebuilt from the exp_folder/backend/circuit columns of the loaded
    rows and then checked on disk. That keeps plot 24 pointing at whatever dataset
    DATA_ROOT happens to be, instead of a path from one particular experiment run.

    Preference order: PRIMARY_BACKEND, then CIRCUIT_ORDER position, then the newest
    exp_folder (folder names are timestamps, so lexical max = most recent).

    Returns (exp_folder, backend, circuit, {technique: {"json": path, "csv": path}})
    or None when no folder has the full set.
    """
    techniques = list(techniques)
    if RESOURCE_PLOT_RUN is not None:
        keys = [RESOURCE_PLOT_RUN]
    else:
        keys = sorted(
            {(r.exp_folder, r.backend, r.circuit) for r in df.itertuples()},
            key=lambda k: (k[1] != PRIMARY_BACKEND,
                           CIRCUIT_ORDER.index(k[2]) if k[2] in CIRCUIT_ORDER else len(CIRCUIT_ORDER),
                           [-ord(ch) for ch in k[0]]),   # newest exp_folder first
        )

    for exp_folder, backend, circuit in keys:
        folder = os.path.join(DATA_ROOT, exp_folder, backend, circuit)
        rows = df[(df["exp_folder"] == exp_folder) & (df["backend"] == backend)
                  & (df["circuit"] == circuit)]
        paths = {}
        for t in techniques:
            sub = rows[rows["technique"] == t]
            csv = os.path.join(folder, PROFILER_CSV_BY_TECHNIQUE.get(t, f"motivational_exp_{t}.csv"))
            if len(sub) == 0 or not os.path.exists(csv):
                break
            paths[t] = {"json": os.path.join(folder, f"{sub['result_type'].iloc[0]}.json"),
                        "csv":  csv}
        else:
            return exp_folder, backend, circuit, paths
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 01 — Fidelity grouped bar: all circuits × all techniques
# ─────────────────────────────────────────────────────────────────────────────
def plot_fidelity_bar(df):
    df = primary(df)
    techniques = list(TECHNIQUE_PALETTE.keys())
    circuits   = [c for c in CIRCUIT_ORDER if c in df["circuit"].unique()]
    pivot = df.pivot_table(index="circuit", columns="technique",
                           values="mitigated_fidelity_clipped", aggfunc="mean").reindex(circuits)

    n_c, n_t = len(circuits), len(techniques)
    x = np.arange(n_c); w = 0.12
    offsets = np.linspace(-(n_t-1)/2*w, (n_t-1)/2*w, n_t)

    fig, ax = plt.subplots(figsize=(16, 5))
    for i, t in enumerate(techniques):
        if t not in pivot.columns: continue
        ax.bar(x + offsets[i], pivot[t].values, width=w,
               color=tc(t), label=tl(t), edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in circuits], fontsize=8)
    ax.set_ylabel("Mitigated Fidelity")
    ax.set_title(f"Fidelity by Technique and Circuit — {PRIMARY_BACKEND}")
    ax.set_ylim(0, 1.08)
    ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    savefig("01_fidelity_bar_by_circuit_technique.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 02 — PEC Mitiq: diverged mitigated values + fidelity=0 annotated
#            "Open-source PEC sampling causes divergence and possible hw drift"
# ─────────────────────────────────────────────────────────────────────────────
def plot_pec_mitiq_divergence(df):
    df = primary(df)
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
    savefig("02_pec_mitiq_divergence_and_hw_drift.pdf")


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
    df = primary(df)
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
    savefig("03_quantum_classical_time_breakdown.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 04 — Runtime scaling with circuit size (gate count) per technique
# ─────────────────────────────────────────────────────────────────────────────
def plot_runtime_scaling_gatecounts(df):
    df = primary(df)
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
    savefig("04_runtime_scaling_gate_count.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 05 — Runtime scaling with qubit count per technique
# ─────────────────────────────────────────────────────────────────────────────
def plot_runtime_scaling_qubits(df):
    df = primary(df)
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
    savefig("05_runtime_scaling_qubit_count.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 06 — ZNE Mitiq time breakdown scaling (folding + quantum + extrapolation)
# ─────────────────────────────────────────────────────────────────────────────
def plot_zne_mitiq_time_scaling(df):
    """
    ZNE Mitiq time breakdown.
    Folding + QPU execution only. Pre-fold overhead and extrapolation not shown.
    (Extrapolation < 0.06 s everywhere.)
    """
    df = primary(df)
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
    savefig("06_zne_mitiq_time_scaling.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 07 — IBM ZNE vs Mitiq ZNE: fidelity comparison
#            "IBM's closed-source ZNE may not report best value"
# ─────────────────────────────────────────────────────────────────────────────
def plot_zne_ibm_vs_mitiq_fidelity(df):
    df = primary(df)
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
    savefig("07_zne_ibm_vs_mitiq_fidelity.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 08 — PEC IBM: fidelity plateau + noise overhead explosion
#            "Running more shots doesn't help once overhead is huge"
# ─────────────────────────────────────────────────────────────────────────────
def plot_pec_plateau(df):
    df = primary(df)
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
    savefig("08_pec_ibm_fidelity_plateau.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 09 — Fidelity vs gate count for ALL techniques
#            "Gate count drives fidelity more than qubit count"
# ─────────────────────────────────────────────────────────────────────────────
def plot_fidelity_vs_gate_count(df):
    df = primary(df)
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
    savefig("09_fidelity_vs_gate_count_and_qubits.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 10 — Quantum time estimation vs actual (discrepancy)
# ─────────────────────────────────────────────────────────────────────────────
def plot_quantum_time_estimation_discrepancy(df):
    df = primary(df)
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
    savefig("10_quantum_time_estimation_vs_actual.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 11 — Readout-EM: sometimes worse than unmitigated
# ─────────────────────────────────────────────────────────────────────────────
def plot_rem_vs_unmitigated(df):
    df = primary(df)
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
    savefig("11_readout_em_vs_unmitigated.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 12 — PEC noise overhead vs gate count (log scale) — exponential blow-up
# ─────────────────────────────────────────────────────────────────────────────
def plot_pec_noise_overhead(df):
    # Selected by data availability rather than by a fixed technique name: γ is
    # reported by whichever techniques build a noise model (IBM PEC via the
    # resilience layer-noise block, PNA via its fitted noise model summary).
    ov = df[df["noise_overhead"].notna()].copy()
    ov = ov[ov["noise_overhead"] > 0].sort_values("n_gates")
    if ov.empty:
        print("  [skip] plot 12: no rows carry a noise overhead (γ)")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    # One series per backend × technique — never join points across hardware,
    # since γ is fitted from that backend's calibration.
    for (bk, t), grp in ov.groupby(["backend", "technique"], sort=False):
        grp = grp.sort_values("n_gates")
        label = f"{tl(t)} — {bk}" if ov["backend"].nunique() > 1 else tl(t)
        ax.scatter(grp["n_gates"], np.log10(grp["noise_overhead"]),
                   color=tc(t), s=80, zorder=3, edgecolors="white", label=label)
        ax.plot(grp["n_gates"], np.log10(grp["noise_overhead"]),
                color=tc(t), lw=1.5, alpha=0.5)
    for _, row in ov.iterrows():
        ax.annotate(row["circuit"].replace("_", "\n"),
                    (row["n_gates"], np.log10(row["noise_overhead"])),
                    textcoords="offset points", xytext=(6, 2), fontsize=7)
    # Mark the practical shot-budget limit
    ax.axhline(np.log10(409600**0.5), color="#ef4444", lw=1.5, ls="--",
               label=f"Shot budget limit (√409 600 ≈ 640)")
    ax.set_xscale("log")
    ax.set_xlabel("Transpiled Gate Count (log scale)")
    ax.set_ylabel("log₁₀(Noise Overhead γ)")
    ax.set_title("Noise Overhead Grows Super-Exponentially with Gate Count\n"
                 "Once overhead > shot budget, running more shots cannot help")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    savefig("12_pec_noise_overhead_vs_gate_count.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 13 — Fidelity improvement heatmap (Δ vs unmitigated)
# ─────────────────────────────────────────────────────────────────────────────
def plot_fidelity_improvement_heatmap(df):
    df = primary(df)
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
    savefig("13_fidelity_improvement_heatmap.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 14 — Cost-quality Pareto scatter
# ─────────────────────────────────────────────────────────────────────────────
def plot_cost_quality_pareto(df):
    df = primary(df)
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
    savefig("14_cost_quality_pareto.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 15 — Radar chart: technique × circuit family
# ─────────────────────────────────────────────────────────────────────────────
def plot_technique_radar(df):
    df = primary(df)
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
    savefig("15_radar_fidelity_by_circuit_family.pdf")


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
    df = primary(df)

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
    savefig("16_sampling_postprocessing_breakdown.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 17 — Hardware resource comparison: fez vs marrakesh for vqe_n4
#            QPU seconds, shots, and bss_seconds per technique on each backend
# ─────────────────────────────────────────────────────────────────────────────
def plot_hardware_resource_comparison(df):
    """
    Grouped bar: QPU seconds, shots, and bss_seconds for each technique on
    ibm_marrakesh vs ibm_fez (vqe_n4 only).

    Use bss_seconds (billing-shot-seconds) as the canonical QPU charge metric
    for IBM-format results where actual_quantum_seconds may be 0 or missing.
    For Mitiq results actual_quantum_seconds is used.
    """
    vqe = df[df["circuit"] == "vqe_n4"].copy()
    # canonical QPU charge: prefer actual_quantum_seconds if >0, else bss_seconds
    vqe["qpu_s"] = np.where(
        vqe["actual_quantum_seconds"].fillna(0) > 0,
        vqe["actual_quantum_seconds"],
        vqe["bss_seconds"]
    )

    techniques = ["unmitigated", "readout_error_mitigated", "zne_ibm",
                  "zne_mitiq", "pec_ibm", "pec_mitiq"]
    backends   = COMPARE_BACKENDS
    labels     = [backend_label(df, b) for b in backends]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Hardware Choice Impact on Resource Usage — vqe_n4\n"
                 f"({' vs '.join(backend_label(df, b, sep=' ') for b in backends)})",
                 fontsize=11, fontweight="bold")

    metrics = [
        ("qpu_s",        "QPU Seconds (actual / bss)", axes[0]),
        ("num_shots",    "Number of Shots",            axes[1]),
        ("bss_seconds",  "BSS Seconds (QPU charge)",  axes[2]),
    ]

    for col, ylabel, ax in metrics:
        n_t = len(techniques)
        x   = np.arange(n_t)
        w   = 0.35
        for bi, (bk, lbl) in enumerate(zip(backends, labels)):
            vals = []
            for t in techniques:
                row = vqe[(vqe["backend"] == bk) & (vqe["technique"] == t)]
                vals.append(float(row[col].iloc[0]) if len(row) > 0 and row[col].notna().any() else 0.0)
            offset = (bi - 0.5) * w
            bars = ax.bar(x + offset, vals, width=w,
                          color=["#3b82d4", "#ef4444"][bi],
                          label=lbl, edgecolor="white", alpha=0.85)
            for xi, v in zip(x + offset, vals):
                if v > 0:
                    ax.text(xi, v * 1.02, f"{v:.0f}", ha="center", fontsize=6.5,
                            rotation=45, color="#1f2328")
        ax.set_xticks(x)
        ax.set_xticklabels([tl(t) for t in techniques], rotation=35,
                           ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    savefig("17_hardware_resource_comparison_vqe_n4.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 18 — Hardware fidelity comparison + ESP scatter
# ─────────────────────────────────────────────────────────────────────────────
def plot_hardware_fidelity_comparison(df):
    """
    Left: grouped bar — fidelity per technique on fez vs marrakesh (vqe_n4).
    Right: scatter — ESP vs fidelity for every technique/backend, coloured by
           technique, marker shape encodes backend.
    """
    vqe = df[df["circuit"] == "vqe_n4"].copy()
    techniques = ["unmitigated", "readout_error_mitigated", "zne_ibm",
                  "zne_mitiq", "pec_ibm", "pec_mitiq"]
    backends  = COMPARE_BACKENDS
    bg_labels = [backend_label(df, b) for b in backends]
    bg_colors = ["#3b82d4", "#ef4444"]
    bg_marks  = ["o", "s"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Hardware Choice Impact on Fidelity — vqe_n4", fontsize=11, fontweight="bold")

    # Left: grouped bar
    ax = axes[0]
    x = np.arange(len(techniques)); w = 0.35
    for bi, (bk, lbl, clr) in enumerate(zip(backends, bg_labels, bg_colors)):
        vals = []
        for t in techniques:
            row = vqe[(vqe["backend"] == bk) & (vqe["technique"] == t)]
            vals.append(float(row["mitigated_fidelity_clipped"].iloc[0])
                        if len(row) > 0 else 0.0)
        ax.bar(x + (bi - 0.5) * w, vals, width=w, color=clr, label=lbl,
               edgecolor="white", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([tl(t) for t in techniques], rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Mitigated Fidelity")
    ax.set_ylim(0, 1.12)
    ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.3)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Fidelity per Technique — Both Backends")

    # Right: ESP vs fidelity scatter
    ax2 = axes[1]
    for t in techniques:
        for bi, (bk, lbl, clr, mk) in enumerate(zip(backends, bg_labels, bg_colors, bg_marks)):
            row = vqe[(vqe["backend"] == bk) & (vqe["technique"] == t)]
            if len(row) == 0: continue
            esp = row["expected_success_prob"].iloc[0]
            fid = row["mitigated_fidelity_clipped"].iloc[0]
            if pd.isna(esp) or pd.isna(fid): continue
            ax2.scatter(esp, fid, color=tc(t), marker=mk, s=90,
                        edgecolors=clr, linewidth=1.5, zorder=3)
            ax2.annotate(f"{tl(t)}\n({bk[:3]})", (esp, fid),
                         textcoords="offset points", xytext=(5, 2), fontsize=6.5)
    ax2.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.3, label="y = x")
    ax2.set_xlabel("Expected Success Probability (ESP)")
    ax2.set_ylabel("Mitigated Fidelity")
    ax2.set_xlim(0.5, 1.05); ax2.set_ylim(0, 1.05)
    ax2.set_title("ESP vs Fidelity\n(higher ESP → higher fidelity for same technique)")
    ax2.grid(alpha=0.3)
    # Legend for backend shapes
    h_mrk = plt.Line2D([0],[0], marker="o", color="w", markerfacecolor="#3b82d4",
                        markersize=8, label=backends[0])
    h_fez = plt.Line2D([0],[0], marker="s", color="w", markerfacecolor="#ef4444",
                        markersize=8, label=backends[1])
    ax2.legend(handles=[h_mrk, h_fez], fontsize=8)

    plt.tight_layout()
    savefig("18_hardware_fidelity_comparison.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 19 — QPU seconds per technique: grouped bar + overhead multiplier
# ─────────────────────────────────────────────────────────────────────────────
def plot_qpu_seconds_per_technique(df):
    """
    Left: grouped bar of QPU seconds across all circuits, per technique.
    Right: overhead multiplier relative to unmitigated.
    Only ibm_marrakesh.
    """
    df = primary(df)
    df = df.copy()
    df["qpu_s"] = np.where(
        df["actual_quantum_seconds"].fillna(0) > 0,
        df["actual_quantum_seconds"],
        df["bss_seconds"]
    )

    techniques = ["unmitigated", "readout_error_mitigated", "zne_ibm",
                  "zne_mitiq", "pec_ibm", "pec_mitiq"]
    circuits   = [c for c in CIRCUIT_ORDER if c in df["circuit"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle(f"QPU Time per Technique ({PRIMARY_BACKEND})", fontsize=11, fontweight="bold")

    # Left: grouped bars — one group per circuit
    ax = axes[0]
    n_t = len(techniques); w = 0.12
    x   = np.arange(len(circuits))
    offsets = np.linspace(-(n_t-1)/2*w, (n_t-1)/2*w, n_t)
    for i, t in enumerate(techniques):
        vals = []
        for c in circuits:
            row = df[(df["circuit"] == c) & (df["technique"] == t)]
            v = row["qpu_s"].iloc[0] if len(row) > 0 and row["qpu_s"].notna().any() else np.nan
            vals.append(v)
        ax.bar(x + offsets[i], vals, width=w, color=tc(t), label=tl(t),
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in circuits], fontsize=8)
    ax.set_ylabel("QPU Seconds")
    ax.set_yscale("log")
    ax.set_title("QPU Seconds per Circuit × Technique\n(log scale — 3+ orders of magnitude range)")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.3)

    # Right: overhead multiplier (qpu_s / unmitigated qpu_s) for each technique
    ax2 = axes[1]
    unmit_qpu = df[df["technique"] == "unmitigated"].groupby("circuit")["qpu_s"].mean()
    for i, t in enumerate(techniques):
        if t == "unmitigated": continue
        mults = []
        c_labels = []
        for c in circuits:
            row = df[(df["circuit"] == c) & (df["technique"] == t)]
            base = unmit_qpu.get(c, np.nan)
            if len(row) == 0 or pd.isna(base) or base == 0: continue
            v = row["qpu_s"].iloc[0] if row["qpu_s"].notna().any() else np.nan
            if pd.isna(v): continue
            mults.append(v / base)
            c_labels.append(c)
        if mults:
            xs = range(len(circuits))
            # scatter at circuit positions
            ci = [circuits.index(c) for c in c_labels]
            ax2.scatter(ci, mults, color=tc(t), label=tl(t), s=55,
                        edgecolors="white", zorder=3)
            ax2.plot(ci, mults, color=tc(t), lw=1.2, alpha=0.6)
    ax2.axhline(1.0, color="black", lw=1, ls="--", alpha=0.4, label="Unmitigated (1×)")
    ax2.set_xticks(range(len(circuits)))
    ax2.set_xticklabels([c.replace("_", "\n") for c in circuits], fontsize=8)
    ax2.set_ylabel("QPU Overhead Multiplier (vs Unmitigated)")
    ax2.set_yscale("log")
    ax2.set_title("QPU Overhead Multiplier per Technique\n(PEC uses 100–500× more QPU time)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(axis="y", alpha=0.3, which="both")

    plt.tight_layout()
    savefig("19_qpu_seconds_per_technique.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 20 — Hardware error rate & ESP vs fidelity (ibm_marrakesh only)
# ─────────────────────────────────────────────────────────────────────────────
def plot_hardware_error_vs_fidelity(df):
    """
    Scatter: x = circuit_weighted_avg_error (gate error), y = mitigated fidelity.
    Colour = technique, size proportional to gate count.
    Second subplot: ESP vs fidelity for all circuits × techniques.
    """
    df = primary(df)
    sub = df[df["circuit_weighted_avg_error"].notna() & df["mitigated_fidelity_clipped"].notna()].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Hardware Error Metrics vs Fidelity ({PRIMARY_BACKEND})", fontsize=11, fontweight="bold")

    for ax_i, (xcol, xlabel) in enumerate([
        ("circuit_weighted_avg_error", "Circuit-Weighted Avg Gate Error"),
        ("expected_success_prob",      "Expected Success Probability (ESP)"),
    ]):
        ax = axes[ax_i]
        sub2 = sub[sub[xcol].notna()]
        for t in TECHNIQUE_PALETTE:
            seg = sub2[sub2["technique"] == t]
            if seg.empty: continue
            sz = np.clip(np.log10(seg["n_gates"].fillna(1000) + 1) * 20, 20, 200)
            ax.scatter(seg[xcol], seg["mitigated_fidelity_clipped"],
                       color=tc(t), label=tl(t), s=sz, alpha=0.8,
                       edgecolors="white", linewidth=0.4, zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mitigated Fidelity")
        ax.set_title(f"Fidelity vs {xlabel}\n(point size ∝ log gate count)")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)
        if ax_i == 1:
            ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.3, label="y = x")

    plt.tight_layout()
    savefig("20_hardware_error_vs_fidelity.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 21 — Workload × technique resource heatmap + scaling
# ─────────────────────────────────────────────────────────────────────────────
def plot_workload_technique_resource_heatmap(df):
    """
    Left: heatmap of QPU seconds (log10) across circuits × techniques.
    Right: line chart of QPU seconds vs gate count, one line per technique.
    ibm_marrakesh only.
    """
    df = primary(df)
    df = df.copy()
    df["qpu_s"] = np.where(
        df["actual_quantum_seconds"].fillna(0) > 0,
        df["actual_quantum_seconds"],
        df["bss_seconds"]
    )

    techniques = ["unmitigated", "readout_error_mitigated", "zne_ibm",
                  "zne_mitiq", "pec_ibm", "pec_mitiq"]
    circuits   = [c for c in CIRCUIT_ORDER if c in df["circuit"].unique()]

    mat = np.full((len(circuits), len(techniques)), np.nan)
    for i, c in enumerate(circuits):
        for j, t in enumerate(techniques):
            row = df[(df["circuit"] == c) & (df["technique"] == t)]
            if len(row) > 0 and row["qpu_s"].notna().any():
                mat[i, j] = np.log10(max(row["qpu_s"].iloc[0], 0.1))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(f"Workload × Technique QPU Resource Usage ({PRIMARY_BACKEND})",
                 fontsize=11, fontweight="bold")

    # Left: heatmap
    ax = axes[0]
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto",
                   vmin=0, vmax=np.nanmax(mat))
    ax.set_xticks(range(len(techniques)))
    ax.set_xticklabels([tl(t) for t in techniques], rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(circuits)))
    ax.set_yticklabels(
        [f"{c}  ({CIRCUIT_GATE_COUNTS.get(c,'?'):,}g)" for c in circuits],
        fontsize=8
    )
    ax.set_title("log₁₀(QPU Seconds)\n(white = no data)")
    plt.colorbar(im, ax=ax, label="log₁₀(QPU s)", shrink=0.85)
    for i in range(len(circuits)):
        for j in range(len(techniques)):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                        fontsize=7.5, color="black" if v < 2.5 else "white")

    # Right: scaling lines (QPU s vs gate count)
    ax2 = axes[1]
    for t in techniques:
        sub = df[(df["technique"] == t) & df["n_gates"].notna() & df["qpu_s"].notna()].copy()
        sub = sub.groupby("circuit").agg(
            n_gates=("n_gates", "first"),
            qpu_s=("qpu_s", "mean")
        ).reset_index().sort_values("n_gates")
        if sub.empty: continue
        ax2.plot(sub["n_gates"], sub["qpu_s"], marker="o",
                 color=tc(t), label=tl(t), linewidth=1.8, markersize=6)
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("Gate Count (log)")
    ax2.set_ylabel("QPU Seconds (log)")
    ax2.set_title("QPU Time Scaling with Workload Size\n(PEC grows super-linearly with gate count)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3, which="both")

    plt.tight_layout()
    savefig("21_workload_technique_resource_heatmap.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 22 — Shot count analysis: per technique + shots vs QPU time
# ─────────────────────────────────────────────────────────────────────────────
def plot_shots_per_technique(df):
    """
    Left: grouped bar of shot counts per circuit × technique (ibm_marrakesh).
    Right: scatter of num_shots vs actual QPU seconds, coloured by technique.
    """
    df = primary(df)
    techniques = ["unmitigated", "readout_error_mitigated", "zne_ibm",
                  "zne_mitiq", "pec_ibm", "pec_mitiq"]
    circuits   = [c for c in CIRCUIT_ORDER if c in df["circuit"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle(f"Shot Count Analysis — {PRIMARY_BACKEND}", fontsize=11, fontweight="bold")

    # Left: grouped bar
    ax = axes[0]
    n_t = len(techniques); w = 0.12
    x   = np.arange(len(circuits))
    offsets = np.linspace(-(n_t-1)/2*w, (n_t-1)/2*w, n_t)
    for i, t in enumerate(techniques):
        vals = []
        for c in circuits:
            row = df[(df["circuit"] == c) & (df["technique"] == t)]
            v = float(row["num_shots"].iloc[0]) if len(row) > 0 and row["num_shots"].notna().any() else np.nan
            vals.append(v)
        ax.bar(x + offsets[i], vals, width=w, color=tc(t), label=tl(t),
               edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in circuits], fontsize=8)
    ax.set_ylabel("Number of Shots")
    ax.set_yscale("log")
    ax.set_title("Shot Count per Circuit × Technique\n(PEC Mitiq always hits 409 600 cap)")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.3)

    # Right: scatter shots vs QPU seconds
    ax2 = axes[1]
    df2 = df.copy()
    df2["qpu_s"] = np.where(
        df2["actual_quantum_seconds"].fillna(0) > 0,
        df2["actual_quantum_seconds"],
        df2["bss_seconds"]
    )
    sub = df2[df2["num_shots"].notna() & df2["qpu_s"].notna()]
    for t in techniques:
        seg = sub[sub["technique"] == t]
        if seg.empty: continue
        ax2.scatter(seg["num_shots"], seg["qpu_s"], color=tc(t), label=tl(t),
                    s=55, alpha=0.85, edgecolors="white", zorder=3)
    ax2.set_xlabel("Number of Shots")
    ax2.set_ylabel("QPU Seconds")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_title("Shots vs QPU Time\n(linear relationship within technique — slope varies between them)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3, which="both")

    plt.tight_layout()
    savefig("22_shots_per_technique.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 23 — QPU + Classical time: fez vs marrakesh for ZNE and PEC (vqe_n4)
#
#  Motivation: same technique on different hardware → different QPU time AND
#  different classical overhead, because hardware quality changes how many
#  circuits must be executed and how long each takes.
#
#  Classical time definitions (Mitiq ETM, relative timestamps):
#    ZNE:  folding                  = end_folding − start_folding  (purely classical)
#    PEC:  representation gen       = end_transpilation_representations − start (classical)
#          circuit sampling         = end_circuit_sampling − start_circuit_sampling (classical)
#  QPU time = actual.quantum_seconds  (hardware-reported, not queue wait)
# ─────────────────────────────────────────────────────────────────────────────
def plot_hardware_qpu_vs_classical(df):
    """
    Stacked bar: QPU time + classical time for ZNE (Mitiq) and PEC (Mitiq) on
    ibm_marrakesh vs ibm_fez — vqe_n4 only.
    Shows that higher-quality hardware (marrakesh) reduces both QPU time AND
    classical overhead compared to lower-quality hardware (fez).
    """
    vqe = df[df["circuit"] == "vqe_n4"].copy()
    backends  = COMPARE_BACKENDS
    bg_labels = [backend_label(df, b) for b in backends]
    bg_colors = ["#3b82d4", "#ef4444"]

    # Collect ZNE and PEC data for each backend
    def _get(bk, tech, col):
        row = vqe[(vqe["backend"] == bk) & (vqe["technique"] == tech)]
        if len(row) == 0: return np.nan
        v = row[col].iloc[0]
        return float(v) if pd.notna(v) else np.nan

    zne_data = {}
    pec_data = {}
    for bk in backends:
        zne_data[bk] = {
            "qpu":      _get(bk, "zne_mitiq", "quantum_exec_s"),
            "fold":     _get(bk, "zne_mitiq", "classical_fold_s"),
            "fidelity": _get(bk, "zne_mitiq", "mitigated_fidelity_clipped"),
            "shots":    _get(bk, "zne_mitiq", "num_shots"),
        }
        pec_data[bk] = {
            "qpu":      _get(bk, "pec_mitiq", "quantum_exec_s"),
            "repr":     _get(bk, "pec_mitiq", "classical_repr_s"),
            "sample":   _get(bk, "pec_mitiq", "classical_sample_s"),
            "fidelity": _get(bk, "pec_mitiq", "mitigated_fidelity_clipped"),
            "shots":    _get(bk, "pec_mitiq", "num_shots"),
        }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Hardware Quality Impact: QPU + Classical Time — vqe_n4\n"
                 f"(Mitiq ZNE and PEC; {' vs '.join(backend_label(df, b, sep=' ') for b in backends)})",
                 fontsize=11, fontweight="bold")

    # ── Subplot 1: ZNE stacked bar ────────────────────────────────────────────
    ax = axes[0]
    x  = np.arange(len(backends)); w = 0.45
    qpu_vals  = [zne_data[bk]["qpu"] or 0  for bk in backends]
    fold_vals = [zne_data[bk]["fold"] or 0 for bk in backends]
    ax.bar(x, fold_vals, width=w, color="#bae6fd", label="Circuit folding (classical)",
           edgecolor="white")
    ax.bar(x, qpu_vals,  width=w, bottom=fold_vals, color="#0891b2",
           label="QPU execution (quantum)", edgecolor="white")
    for xi, (q, f) in enumerate(zip(qpu_vals, fold_vals)):
        total = q + f
        ax.text(xi, total + 0.5, f"Total: {total:.1f}s\nFid: {zne_data[backends[xi]]['fidelity']:.3f}",
                ha="center", fontsize=8, color="#1f2328")
    ax.set_xticks(x)
    ax.set_xticklabels(bg_labels, fontsize=9)
    ax.set_ylabel("Time (seconds)")
    ax.set_title("ZNE (Mitiq)\nFolding + QPU Time")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # ── Subplot 2: PEC stacked bar ────────────────────────────────────────────
    ax2 = axes[1]
    qpu_v   = [pec_data[bk]["qpu"]    or 0 for bk in backends]
    repr_v  = [pec_data[bk]["repr"]   or 0 for bk in backends]
    samp_v  = [pec_data[bk]["sample"] or 0 for bk in backends]
    bottom1 = np.array(repr_v)
    bottom2 = bottom1 + np.array(samp_v)
    ax2.bar(x, repr_v,  width=w, color="#fde68a", label="Repr. gen. (classical)",  edgecolor="white")
    ax2.bar(x, samp_v,  width=w, bottom=bottom1, color="#a7f3d0",
            label="Circuit sampling (classical)", edgecolor="white")
    ax2.bar(x, qpu_v,   width=w, bottom=bottom2, color="#059669",
            label="QPU execution (quantum)", edgecolor="white")
    for xi, (q, r, s) in enumerate(zip(qpu_v, repr_v, samp_v)):
        total = q + r + s
        ax2.text(xi, total + 2, f"Total: {total:.0f}s\nFid: {pec_data[backends[xi]]['fidelity']:.3f}",
                 ha="center", fontsize=8, color="#1f2328")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bg_labels, fontsize=9)
    ax2.set_ylabel("Time (seconds)")
    ax2.set_title("PEC (Mitiq)\nRepr. Gen + Sampling + QPU Time")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)

    # ── Subplot 3: Fidelity gain per second of QPU time ───────────────────────
    ax3 = axes[2]
    for t_key, t_data, clr, lbl_t in [
        ("ZNE", zne_data, "#06b6d4", "ZNE (Mitiq)"),
        ("PEC", pec_data, "#ef4444", "PEC (Mitiq)"),
    ]:
        fids = [t_data[bk]["fidelity"] or 0 for bk in backends]
        qpus = [t_data[bk]["qpu"] or 1     for bk in backends]
        for xi, (bk, fid, qpu) in enumerate(zip(backends, fids, qpus)):
            ax3.scatter(qpu, fid, color=clr, marker=["o","s"][xi],
                        s=120, edgecolors="white", linewidth=1.2, zorder=3)
            ax3.annotate(f"{lbl_t}\n{bg_labels[xi]}",
                         (qpu, fid), textcoords="offset points",
                         xytext=(6, 2), fontsize=7.5)
    ax3.set_xlabel("QPU Seconds (actual quantum)")
    ax3.set_ylabel("Mitigated Fidelity")
    ax3.set_title("Fidelity vs QPU Cost\n(better hardware → same fidelity for less QPU time)")
    ax3.grid(alpha=0.3)
    h1 = plt.Line2D([0],[0], marker="o", color="w", markerfacecolor="#6b7280", markersize=8,
                    label=backends[0])
    h2 = plt.Line2D([0],[0], marker="s", color="w", markerfacecolor="#6b7280", markersize=8,
                    label=backends[1])
    ax3.legend(handles=[h1, h2], fontsize=8)

    plt.tight_layout()
    savefig("23_hardware_qpu_vs_classical_time.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 24 — Classical host resource utilisation: ZNE vs PEC Mitiq
#
#  Source: the host-profiler CSVs (perf / Intel PCM samples, one row per second)
#  that sit beside the result JSONs of a profiled run.  Both the run folder and
#  the metric columns are resolved from the data — see find_profiled_run() and
#  RESOURCE_METRICS — because the profiler's output format has changed between
#  experiment rounds (Intel PCM "pcm_System_*" columns early on, perf + intel_mem
#  columns in the current runs), and not every dataset carries profiler CSVs.
#
#  What the panels are for:
#   • CPU efficiency  — separates genuinely CPU-bound phases (folding, sampling)
#     from QPU queue wait, where the CPU polls without computing.
#   • DRAM READ       — shows the memory footprint of PEC's sampled circuits,
#     which stay resident in RAM while the job queue is polled.
#   • Cache hit rate  — shows whether the working set still fits in LLC.
# ─────────────────────────────────────────────────────────────────────────────

# Metric panels.  Each entry lists candidate CSV columns in priority order:
# (column, y-label, value format, transform, reference line).  The first column
# present in the CSV wins, so old PCM-format and current perf-format profiles
# both plot without editing the function.
RESOURCE_METRICS = [
    [   # CPU efficiency
        ("pcm_System_PhysIPC%", "Physical IPC\nUtilisation (%)", "{:.0f}%", lambda s: s, 50.0),
        ("perf_ipc",            "IPC\n(instructions / cycle)",   "{:.2f}",  lambda s: s, None),
        ("cpu_util_pct",        "CPU Utilisation (%)",           "{:.0f}%", lambda s: s, None),
    ],
    [   # Memory bandwidth — intel_mem_* is MB/s, normalised to GB/s
        ("pcm_System_READ",  "DRAM READ\nBandwidth (GB/s)", "{:.2f}", lambda s: s, None),
        ("intel_mem_rd_mbs", "DRAM READ\nBandwidth (GB/s)", "{:.2f}", lambda s: s / 1000.0, None),
    ],
    [   # Cache behaviour — perf reports LLC *misses*, so invert into a hit rate
        ("pcm_System_L3HIT",    "L3 Cache\nHit Rate (0–1)",  "{:.3f}", lambda s: s, None),
        ("perf_cache_miss_pct", "LLC Cache\nHit Rate (0–1)", "{:.3f}", lambda s: 1.0 - s / 100.0, None),
    ],
]


def plot_classical_resource_utilisation(df):
    """
    Three-panel bar chart — CPU efficiency, DRAM READ, cache hit rate — across the
    PEC and ZNE Mitiq phases of one profiled run.  Each panel shares the same 5-bar
    x-axis; a dashed divider separates PEC phases from ZNE phases.
    Only produced when a run folder under DATA_ROOT carries profiler CSVs.
    """
    found = find_profiled_run(df, ["pec_mitiq", "zne_mitiq"])
    if found is None:
        print(f"  [skip] plot 24: no run under {DATA_ROOT} has both "
              "pec/zne result JSONs and their motivational_exp_*.csv profiles")
        return
    exp_folder, backend, circuit, paths = found

    pec_df = pd.read_csv(paths["pec_mitiq"]["csv"])
    zne_df = pd.read_csv(paths["zne_mitiq"]["csv"])

    with open(paths["pec_mitiq"]["json"]) as f:
        pec_etm = json.load(f).get("execution_time_milestones", {})
    with open(paths["zne_mitiq"]["json"]) as f:
        zne_etm = json.load(f).get("execution_time_milestones", {})

    def phase_mean(df, t0, t1, col, transform):
        sub = df[(df["elapsed_s"] >= t0) & (df["elapsed_s"] < t1)]
        return transform(sub[col]).mean() if len(sub) > 0 else np.nan

    def dur(s):
        """Phase durations span sub-second folding to multi-hour PEC sampling."""
        if s < 60:     return f"{s:.3g}s"
        if s < 3600:   return f"{s:.0f}s"
        return f"{s / 3600:.1f}h"

    def phases(etm, prefix, spans):
        """Build {label: (t0, t1)} from ETM milestones, skipping any the run lacks.
        Durations come from the milestones rather than being written into the label."""
        out = {}
        for name, (start_key, end_key) in spans:
            if start_key not in etm or end_key not in etm:
                continue
            t0, t1 = etm[start_key], etm[end_key]
            out[f"{prefix}\n{name}\n({dur(t1 - t0)})"] = (t0, t1)
        return out

    # ── Phase definitions (exact ETM boundaries) ─────────────────────────────
    pec_phases = phases(pec_etm, "PEC", [
        ("Repr. gen.",             ("start_transpilation_representations", "end_transpilation_representations")),
        ("Circuit\nsampling",      ("start_circuit_sampling", "end_circuit_sampling")),
        ("Executions\n(QPU wait)", ("start_executions", "end_executions")),
    ])
    # ZNE phases (pre-fold excluded — transpile/submit overhead, not technique work)
    zne_phases = phases(zne_etm, "ZNE", [
        ("Folding",                ("start_folding", "end_folding")),
        ("Executions\n(QPU wait)", ("start_executions", "end_executions")),
    ])
    if not pec_phases or not zne_phases:
        print("  [skip] plot 24: result JSONs carry no phase milestones")
        return

    # Resolve each panel against the columns this profiler actually wrote
    metrics = []
    for candidates in RESOURCE_METRICS:
        for col, ylabel, fmt, transform, hval in candidates:
            if col in pec_df.columns and col in zne_df.columns:
                metrics.append((col, ylabel, fmt, transform, hval))
                break
    if not metrics:
        print(f"  [skip] plot 24: {os.path.basename(paths['pec_mitiq']['csv'])} carries "
              "none of the known profiler metric columns")
        return

    all_phases = list(pec_phases.keys()) + list(zne_phases.keys())
    n_pec      = len(pec_phases)          # divider sits between the last PEC and first ZNE bar
    x          = np.arange(len(all_phases))

    # Executions is the last phase of each technique; it is the QPU-wait bar.
    exec_bars = [n_pec - 1, len(all_phases) - 1]

    # Colour per phase position, with executions always red in both groups
    pec_palette = ["#3b82f6", "#10b981", "#8b5cf6"]
    zne_palette = ["#d97706", "#0891b2", "#8b5cf6"]
    phase_colors = ([pec_palette[i % len(pec_palette)] for i in range(n_pec)]
                    + [zne_palette[i % len(zne_palette)] for i in range(len(zne_phases))])
    for i in exec_bars:
        phase_colors[i] = "#ef4444"
    phase_hatches = ["" if i < n_pec else "//" for i in range(len(all_phases))]  # ZNE bars hatched

    fig, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 5), sharey=False,
                             squeeze=False, gridspec_kw={"wspace": 0.42})
    axes = axes[0]

    for ax, (col, ylabel, fmt, transform, hval) in zip(axes, metrics):
        pec_vals = [phase_mean(pec_df, t0, t1, col, transform) for t0, t1 in pec_phases.values()]
        zne_vals = [phase_mean(zne_df, t0, t1, col, transform) for t0, t1 in zne_phases.values()]
        vals = pec_vals + zne_vals

        # Y-range from the data — metric scales differ between profiler formats
        # (IPC% 0–100 vs raw IPC 0–4, GB/s vs a 0–1 rate), so nothing is hardcoded.
        peak = max([v for v in vals if not np.isnan(v)] + ([hval] if hval else []), default=1.0)
        ylo, yhi = 0.0, (peak * 1.28 if peak > 0 else 1.0)

        bars = ax.bar(x, vals, color=phase_colors, alpha=0.85,
                      edgecolor="white", width=0.65)
        for bar, h in zip(bars, phase_hatches):
            bar.set_hatch(h)

        # Value labels above each bar. A phase shorter than the profiler's sampling
        # interval (≈1 s) catches no rows — say so rather than leaving a blank slot.
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        v + (yhi - ylo) * 0.025,
                        fmt.format(v),
                        ha="center", va="bottom", fontsize=8, fontweight="bold")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, (yhi - ylo) * 0.02,
                        "no profiler\nsamples\n(phase < 1 s)",
                        ha="center", va="bottom", fontsize=6.5, color="#6b7280",
                        style="italic")

        if hval is not None:
            ax.axhline(hval, color="#9ca3af", lw=0.9, ls="--", alpha=0.7,
                       label=f"{hval:g}% ref")
            ax.legend(fontsize=8)

        # PEC/ZNE divider
        ax.axvline(n_pec - 0.5, color="#374151", lw=1.5, ls="--")
        ax.text(n_pec - 0.5 - 0.08, 0.97, "◀ PEC", transform=ax.get_xaxis_transform(),
                ha="right", va="top", fontsize=8, color="#374151", fontweight="bold")
        ax.text(n_pec - 0.5 + 0.08, 0.97, "ZNE ▶", transform=ax.get_xaxis_transform(),
                ha="left",  va="top", fontsize=8, color="#374151", fontweight="bold")

        # Shade the executions bars — QPU wait, no classical work
        for exec_bar_idx in exec_bars:
            ax.axvspan(exec_bar_idx - 0.42, exec_bar_idx + 0.42,
                       alpha=0.07, color="#ef4444", lw=0)

        ax.set_xticks(x)
        # Labels already carry technique prefix and measured duration, one per line
        ax.set_xticklabels(all_phases, fontsize=6.5, ha="center", linespacing=1.1)
        ax.tick_params(axis="x", pad=3)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_ylim(ylo, yhi)
        ax.set_title(ylabel.replace("\n", " "), fontsize=9, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    # "No classical work" annotation on executions bars — do it once on the middle panel
    # Placed in axis-fraction coordinates so it lands correctly whatever the metric scale is.
    ax_mid = axes[len(axes) // 2]
    for exec_bar_idx in exec_bars:
        ax_mid.annotate(
            "QPU wait\n(no classical\nwork)",
            xy=(exec_bar_idx, 0.05), xycoords=ax_mid.get_xaxis_transform(),
            xytext=(exec_bar_idx - 0.9, 0.55), textcoords=ax_mid.get_xaxis_transform(),
            fontsize=7, color="#ef4444",
            arrowprops=dict(arrowstyle="->", color="#ef4444", lw=0.8),
        )

    # Shared legend: PEC (solid) vs ZNE (hatched)
    pec_p = mpatches.Patch(facecolor="#6b7280", alpha=0.8, label="PEC Mitiq (solid)")
    zne_p = mpatches.Patch(facecolor="#6b7280", alpha=0.8, hatch="//", label="ZNE Mitiq (hatched)")
    exec_p = mpatches.Patch(facecolor="#ef4444", alpha=0.18, label="Executions / QPU wait (shaded)")
    fig.legend(handles=[pec_p, zne_p, exec_p], loc="lower center", ncol=3,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle(
        f"Plot 24 — Host Resource Utilisation per Phase: ZNE vs PEC Mitiq  "
        f"({backend}, {circuit} — {exp_folder})\n"
        "Host profiler — averages over phase window  |  "
        "Shaded bars = QPU queue wait (no classical work)",
        fontsize=10, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    savefig("24_classical_resource_utilisation.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 25 — ZNE Mitiq vs ZNE IBM vs Unmitigated: fidelity & quantum cost
#            Left:  fidelity per workload (grouped bar)
#            Right: actual quantum seconds per workload (grouped bar, log scale)
# ─────────────────────────────────────────────────────────────────────────────
def plot_zne_comparison(df):
    """
    Two-panel comparison of ZNE_IBM, ZNE_Mitiq, and Unmitigated across workloads.

    Left panel  — fidelity (mitigated_fidelity_clipped): shows which ZNE variant
                  produces better output quality per circuit.
    Right panel — actual quantum time (actual_quantum_seconds): shows the QPU cost
                  incurred by each approach on the same circuits.  Log scale is
                  used because QPU time spans multiple orders of magnitude.
    """
    df = primary(df)

    techs = ["unmitigated", "zne_ibm", "zne_mitiq"]

    # Build per-circuit mean for each technique
    fid  = {t: df[df["technique"] == t].groupby("circuit")["mitigated_fidelity_clipped"].mean()
            for t in techs}
    qtime = {t: df[df["technique"] == t].groupby("circuit")["actual_quantum_seconds"].mean()
             for t in techs}

    # Circuits where all three techniques have fidelity data
    fid_circuits = sorted(
        fid["zne_ibm"].index
        .intersection(fid["zne_mitiq"].index)
        .intersection(fid["unmitigated"].index),
        key=lambda c: CIRCUIT_GATE_COUNTS.get(c, 0),
    )
    # Circuits where at least ZNE_IBM and ZNE_Mitiq have quantum time data
    qtime_circuits = sorted(
        qtime["zne_ibm"].index.intersection(qtime["zne_mitiq"].index),
        key=lambda c: CIRCUIT_GATE_COUNTS.get(c, 0),
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "ZNE (IBM) vs ZNE (Mitiq) vs Unmitigated — Fidelity & Quantum Cost",
        fontsize=12, fontweight="bold",
    )

    # ── Left: fidelity grouped bar ────────────────────────────────────────────
    ax = axes[0]
    n_t = len(techs); w = 0.25
    x = np.arange(len(fid_circuits))
    offsets = np.linspace(-(n_t - 1) / 2 * w, (n_t - 1) / 2 * w, n_t)
    for i, t in enumerate(techs):
        vals = [float(fid[t].get(c, np.nan)) for c in fid_circuits]
        ax.bar(x + offsets[i], vals, width=w,
               color=tc(t), label=tl(t), edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in fid_circuits], fontsize=8)
    ax.set_ylabel("Fidelity")
    ax.set_ylim(0, 1.15)
    ax.set_title("Fidelity per Workload\n(ZNE Mitiq consistently higher than ZNE IBM)")
    ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.3)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # ── Right: quantum time grouped bar (log scale) ───────────────────────────
    ax2 = axes[1]
    # Include unmitigated only where data exists
    qtime_techs = [t for t in techs if not qtime[t].empty]
    n_qt = len(qtime_techs)
    offsets2 = np.linspace(-(n_qt - 1) / 2 * w, (n_qt - 1) / 2 * w, n_qt)
    x2 = np.arange(len(qtime_circuits))
    for i, t in enumerate(qtime_techs):
        vals = [float(qtime[t].get(c, np.nan)) for c in qtime_circuits]
        # Replace NaN / non-positive with a small sentinel so log bars render
        bar_vals = [v if (v == v and v > 0) else np.nan for v in vals]
        ax2.bar(x2 + offsets2[i], bar_vals, width=w,
                color=tc(t), label=tl(t), edgecolor="white", linewidth=0.5)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([c.replace("_", "\n") for c in qtime_circuits], fontsize=8)
    ax2.set_ylabel("Actual Quantum Seconds (log scale)")
    ax2.set_yscale("log")
    ax2.set_title("Quantum Time (Cost) per Workload\n(log scale — ZNE IBM vs ZNE Mitiq QPU usage)")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3, which="both")

    plt.tight_layout()
    savefig("25_zne_comparison_fidelity_and_cost.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 26 — Shots per unit QPU time: all techniques × all circuits
#            X-axis: circuits (ordered by gate count)
#            Y-axis: num_shots / actual_quantum_seconds  (shots s⁻¹)
#            One bar group per circuit, one bar per technique.
# ─────────────────────────────────────────────────────────────────────────────
def plot_shots_per_unit_time(df):
    """
    Grouped bar chart of shot throughput (num_shots / actual_quantum_seconds) for
    every circuit × technique combination on ibm_marrakesh.

    QPU time is taken from actual_quantum_seconds; rows where either field is
    missing or QPU time ≤ 0 are silently skipped so the ratio is always valid.
    Log scale on Y because throughput varies by several orders of magnitude
    across techniques (unmitigated ≫ PEC).
    """
    df = primary(df)

    techniques = ["unmitigated", "readout_error_mitigated", "zne_ibm",
                  "zne_mitiq", "pec_ibm", "pec_mitiq"]
    circuits   = [c for c in CIRCUIT_ORDER if c in df["circuit"].unique()]

    # Compute shots-per-second for every (circuit, technique) row
    df = df.copy()
    mask = df["actual_quantum_seconds"].notna() & (df["actual_quantum_seconds"] > 0) & df["num_shots"].notna()
    if not mask.any():
        # Runs profiled without QPU timing report quantum_seconds = 0, which leaves
        # nothing to put on a log axis.
        print("  [skip] plot 26: no run reports a non-zero actual_quantum_seconds")
        return
    df.loc[mask, "shots_per_qpu_s"] = df.loc[mask, "num_shots"] / df.loc[mask, "actual_quantum_seconds"]

    fig, ax = plt.subplots(figsize=(16, 6))
    fig.suptitle(
        f"Shot Throughput per Workload & Technique  (shots / QPU second, {PRIMARY_BACKEND})",
        fontsize=12, fontweight="bold",
    )

    n_t = len(techniques)
    w   = 0.13
    x   = np.arange(len(circuits))
    offsets = np.linspace(-(n_t - 1) / 2 * w, (n_t - 1) / 2 * w, n_t)

    for i, t in enumerate(techniques):
        vals = []
        for c in circuits:
            row = df[(df["circuit"] == c) & (df["technique"] == t) & df["shots_per_qpu_s"].notna()]
            v = float(row["shots_per_qpu_s"].iloc[0]) if len(row) > 0 else np.nan
            print(t,c,v)
            vals.append(v)
        ax.bar(x + offsets[i], vals, width=w,
               color=tc(t), label=tl(t), edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in circuits], fontsize=8)
    ax.set_ylabel("Shots / QPU Second (log scale)")
    ax.set_yscale("log")
    ax.set_title(
        "Higher = more shots executed per second of QPU time\n"
        "(unmitigated & REM most efficient; PEC uses orders-of-magnitude more QPU per shot)"
    )
    ax.legend(fontsize=9, ncol=3)
    ax.grid(axis="y", alpha=0.3, which="both")

    plt.tight_layout()
    savefig("26_shots_per_unit_qpu_time.pdf")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading data …")
    df = load_data()
    if df.empty:
        # An empty frame has no columns either, so every plot below would die on a
        # bare KeyError. Name the real cause: the loader found JSONs but none of them
        # sat at .../<backend>/<circuit>/<result>.json under DATA_ROOT.
        n_json = len(glob.glob(os.path.join(DATA_ROOT, "**", "*.json"), recursive=True))
        raise SystemExit(
            f"\nNo results loaded from {DATA_ROOT} ({n_json} JSON file(s) seen).\n"
            "Expected each result at <…>/<backend>/<circuit>/<result>.json. Check that "
            "DATA_ROOT points at the run root and that the folder layout matches."
        )
    print(f"  {len(df)} records  |  {df['circuit'].nunique()} circuits  |  "
          f"{df['technique'].nunique()} techniques")

    backends = sorted(df["backend"].unique())
    print(f"  backends: {', '.join(backends)}  |  primary: {PRIMARY_BACKEND}")
    if PRIMARY_BACKEND not in backends:
        # Without this the single-backend plots would all come out empty, with no
        # indication that the backend selection — not the data — was the problem.
        raise SystemExit(
            f"\nPRIMARY_BACKEND = {PRIMARY_BACKEND!r} is not present in {DATA_ROOT}.\n"
            f"Available: {', '.join(backends)}. Set PRIMARY_BACKEND at the top of "
            "this script to one of those."
        )
    print()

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
    plot_hardware_resource_comparison(df)        # 17 — hw resource: fez vs marrakesh
    plot_hardware_fidelity_comparison(df)        # 18 — hw fidelity: fez vs marrakesh + ESP scatter
    plot_qpu_seconds_per_technique(df)           # 19 — QPU seconds + overhead multiplier
    plot_hardware_error_vs_fidelity(df)          # 20 — gate error / ESP vs fidelity
    plot_workload_technique_resource_heatmap(df) # 21 — workload × technique QPU heatmap
    plot_shots_per_technique(df)                 # 22 — shots analysis
    plot_hardware_qpu_vs_classical(df)           # 23 — QPU+classical on fez vs marrakesh
    plot_classical_resource_utilisation(df)      # 24 — perf/PCM host resource: ZNE vs PEC
    plot_zne_comparison(df)                      # 25 — ZNE IBM vs Mitiq vs Unmitigated: fidelity + cost
    plot_shots_per_unit_time(df)                 # 26 — shots per QPU second per technique × circuit

    print(f"\nDone. All plots written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
