"""
For each error-mitigation technique, print a descending-ranked list of programs
by the quantum time (actual.quantum_seconds) they consumed.

Data source: data/relevant_exp/  (same glob as plot_motivational_experiments.py)
Restricted to: ibm_marrakesh backend only (consistent hardware baseline)

Usage:
    python scripts/quantum_time_by_technique.py
"""

import csv
import glob
import json
import sys
from collections import defaultdict

DATA_ROOT = "data/relevant_exp"

TECHNIQUE_LABELS = {
    "unmitigated":             "Unmitigated",
    "readout_error_mitigated": "Readout-EM",
    "zne_ibm":                 "ZNE (IBM)",
    "zne_mitiq":               "ZNE (Mitiq)",
    "pec_ibm":                 "PEC (IBM)",
    "pec_mitiq":               "PEC (Mitiq)",
}

TMAP = {
    "unmitigated_result":             "unmitigated",
    "readout_error_mitigated_result": "readout_error_mitigated",
    "zne_ibm_result":                 "zne_ibm",
    "zne_mitiq_result":               "zne_mitiq",
    "pec_ibm_result":                 "pec_ibm",
    "pec_mitiq_result":               "pec_mitiq",
}

# technique → {circuit → quantum_seconds}
data: dict[str, dict[str, float]] = defaultdict(dict)

for json_file in sorted(glob.glob(f"{DATA_ROOT}/**/*.json", recursive=True)):
    parts = json_file.split("/")
    if len(parts) != 6:
        continue
    _, _, _exp_folder, backend, circuit, fname = parts

    if backend != "ibm_marrakesh":
        continue

    result_type = fname.replace(".json", "")
    technique = TMAP.get(result_type)
    if technique is None:
        continue

    with open(json_file) as f:
        d = json.load(f)

    actual = d.get("quantum_usage_data", {}).get("actual", {})
    qt = actual.get("quantum_seconds") if isinstance(actual, dict) else None
    if qt is None:
        continue

    data[technique][circuit] = float(qt)

if not data:
    print("No data found — check DATA_ROOT path.", file=sys.stderr)
    sys.exit(1)

# Print in a fixed technique order; fall back to sorted keys for any extras
TECHNIQUE_ORDER = [
    "unmitigated",
    "readout_error_mitigated",
    "zne_ibm",
    "zne_mitiq",
    "pec_ibm",
    "pec_mitiq",
]
ordered_techniques = [t for t in TECHNIQUE_ORDER if t in data] + \
                     [t for t in sorted(data) if t not in TECHNIQUE_ORDER]

technique_totals = {}
for technique in ordered_techniques:
    label = TECHNIQUE_LABELS.get(technique, technique)
    programs = data[technique]
    ranked = sorted(programs.items(), key=lambda kv: kv[1], reverse=True)
    total = sum(qt for _, qt in ranked)
    technique_totals[technique] = total

    print(f"\n{'─' * 52}")
    print(f"  {label}  (total: {total:,.1f} s across {len(ranked)} program(s))")
    print(f"{'─' * 52}")
    print(f"  {'Rank':<6}{'Program':<24}{'Quantum time (s)':>16}")
    print(f"  {'----':<6}{'-------':<24}{'----------------':>16}")
    for rank, (circuit, qt) in enumerate(ranked, start=1):
        print(f"  {rank:<6}{circuit:<24}{qt:>16,.1f}")

grand_total = sum(technique_totals.values())
print(f"\n{'═' * 52}")
print(f"  GRAND TOTAL across all techniques: {grand_total:,.1f} s")
print(f"{'═' * 52}")

# ── CSV output ────────────────────────────────────────────────────────────────
CSV_PATH = "outputs/quantum_time_by_technique.csv"
with open(CSV_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["technique", "technique_label", "rank", "program", "quantum_time_s"])
    for technique in ordered_techniques:
        label = TECHNIQUE_LABELS.get(technique, technique)
        ranked = sorted(data[technique].items(), key=lambda kv: kv[1], reverse=True)
        for rank, (circuit, qt) in enumerate(ranked, start=1):
            writer.writerow([technique, label, rank, circuit, qt])
    # Grand-total summary row (no rank/program)
    writer.writerow([])
    writer.writerow(["GRAND TOTAL", "", "", "", grand_total])

print(f"\nCSV written to {CSV_PATH}")
