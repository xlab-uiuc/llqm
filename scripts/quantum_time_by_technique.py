"""
Quantum time (actual quantum_seconds) taken by each error-mitigation technique,
broken down per workload (hardware × circuit), sorted in descending order of time.

A separate ranked list is printed for every technique.

Usage:
    python scripts/quantum_time_by_technique.py
"""

import json
import os

# ─── Paths (mirror compare_vqe_n4_fez_vs_marrakesh.py) ──────────────────────

FEZ_DIR       = "data/relevant_exp/e2e_run_vqe/ibm_fez/vqe_n4"
MRK_DIR       = "data/relevant_exp/e2e_final_runs_without_profiler/ibm_marrakesh/vqe_n4"
MRK_UNMIT_DIR = "data/relevant_exp/unmitigated_runs_on_marrakesh/ibm_marrakesh/vqe_n4"

TECHNIQUE_LABELS = {
    "unmitigated":             "Unmitigated",
    "readout_error_mitigated": "Readout-EM",
    "zne_mitiq":               "ZNE (Mitiq)",
    "pec_mitiq":               "PEC (Mitiq)",
}

TECHNIQUES = list(TECHNIQUE_LABELS.keys())

# Each entry is (workload_label, base_dir, fallback_dirs)
WORKLOADS = [
    ("ibm_fez / vqe_n4",       FEZ_DIR, []),
    ("ibm_marrakesh / vqe_n4", MRK_DIR, [MRK_UNMIT_DIR]),
]

# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_run(base_dir, fallback_dirs=None):
    """Load all available technique result JSONs from base_dir (with optional fallbacks)."""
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


def quantum_seconds_actual(d):
    """Return actual quantum_seconds from a result dict, or None if unavailable."""
    try:
        return float(d["quantum_usage_data"]["actual"]["quantum_seconds"])
    except (KeyError, TypeError, ValueError):
        return None


# ─── Collect data ────────────────────────────────────────────────────────────

# technique → list of (workload_label, quantum_seconds)
data: dict[str, list[tuple[str, float]]] = {tech: [] for tech in TECHNIQUES}

for workload_label, base_dir, fallback_dirs in WORKLOADS:
    run = load_run(base_dir, fallback_dirs)
    for tech in TECHNIQUES:
        if tech not in run:
            continue
        qs = quantum_seconds_actual(run[tech])
        if qs is not None:
            data[tech].append((workload_label, qs))

# ─── Report ──────────────────────────────────────────────────────────────────

SEP = "─" * 60

print()
print("Quantum Time (Actual Quantum Seconds) per Technique")
print("Workloads ranked in descending order of time taken")
print(SEP)

for tech in TECHNIQUES:
    label = TECHNIQUE_LABELS[tech]
    entries = data[tech]

    print(f"\n  Technique: {label}")
    print(f"  {'─' * (len(label) + 11)}")

    if not entries:
        print("    (no data available)")
        continue

    # Sort descending by quantum seconds
    entries_sorted = sorted(entries, key=lambda x: x[1], reverse=True)

    col_w = max(len(wl) for wl, _ in entries_sorted)
    print(f"  {'Rank':<6} {'Workload':<{col_w + 2}} {'Quantum Seconds (actual)':>24}")
    print(f"  {'----':<6} {'-' * (col_w + 2):<{col_w + 2}} {'------------------------':>24}")
    for rank, (workload, qs) in enumerate(entries_sorted, start=1):
        print(f"  {rank:<6} {workload:<{col_w + 2}} {qs:>24.2f}")

print()
print(SEP)
print("Done.")
