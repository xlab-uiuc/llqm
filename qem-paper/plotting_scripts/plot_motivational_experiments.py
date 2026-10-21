"""
Plotting script for motivational experiment results.

Data source: data/qem_paper_data/QEM Paper Data - ibm_marrakesh.csv
Generates: outputs/plots/ (PDF files, one per plot)
           outputs/plots_accessible/ with --accessible

Usage:
    python scripts/plot_motivational_experiments_new.py
    python scripts/plot_motivational_experiments_new.py --accessible

    --accessible (aliases: --colorblind, --greyscale) renders every plot so it
    stays readable under colour-vision deficiency and in greyscale print: a
    CVD-validated palette, plus a non-colour channel for every technique
    (hatch on bars, marker shape on points, dash pattern on lines).

Requirements:
    pip install matplotlib pandas numpy
"""

import argparse
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as mpe
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
import matplotlib.transforms as mpl_transforms

warnings.filterwarnings("ignore")

# ACM does not accept Type 3 fonts, and matplotlib emits them by default.
# Set globally so every figure this script writes is safe, not just the
# ones drawn under PAPER_RC.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

# ─── Config ───────────────────────────────────────────────────────────────────

# Every path is anchored at this file's location so the script produces the
# same output from any working directory.  Data is read from qem-paper/data
# (the parent of plotting_scripts/); plots go to the repository's top-level
# outputs/, one level further up, where every earlier paper figure lives.
REPO_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_ROOT = os.path.join(os.path.dirname(REPO_ROOT), "outputs")
DATA_DIR  = os.path.join(REPO_ROOT, "data")
DATA_CSV  = os.path.join(DATA_DIR, "QEM Paper Data - ibm_marrakesh.csv")
# One-off sweep: PNA pre-heavy on ising_n10 under two truncation settings,
# with the post-heavy run on the same circuit as a cross-check.
PNA_CONFIG_CSV = os.path.join(DATA_DIR, "QEM Paper Data - PNA Configuration change.csv")
# Controlled contrast: one circuit, one backend, one submission window, two
# deliberately chosen qubit layouts.
QUBIT_SEL_CSV  = os.path.join(DATA_DIR, "QEM Paper Data - Qubit Selection.csv")
OUT_DIR   = os.path.join(OUTPUTS_ROOT, "plots")

TECHNIQUE_PALETTE = {
    "unmitigated":             "#6b7280",
    "readout_error_mitigated": "#f59e0b",
    "zne_ibm":                 "#3b82f6",
    "zne_mitiq":               "#06b6d4",
    "pec_ibm":                 "#10b981",
    "pec_mitiq":               "#ef4444",
    "pna_pre":                 "#8b5cf6",
    "pna_post":                "#ec4899",
}

TECHNIQUE_LABELS = {
    "unmitigated":             "Unmitigated",
    "readout_error_mitigated": "TREX (Qiskit)",
    "zne_ibm":                 "ZNE (Qiskit)",
    "zne_mitiq":               "ZNE (Mitiq)",
    "pec_ibm":                 "PEC (Qiskit)",
    "pec_mitiq":               "PEC (Mitiq)",
    "pna_pre":                 "PNA (Pre-heavy)",
    "pna_post":                "PNA (Post-heavy)",
}

# Short forms, for panel titles and any other slot too narrow for the full
# label.  Submission rules put every glyph in a figure at >= 10pt, so a facet
# title has to fit its panel at body-text size.
TECHNIQUE_LABELS_SHORT = {
    "unmitigated":             "Unmitigated",
    "readout_error_mitigated": "TREX (Qiskit)",
    "zne_ibm":                 "ZNE (Qiskit)",
    "zne_mitiq":               "ZNE (Mitiq)",
    "pec_ibm":                 "PEC (Qiskit)",
    "pec_mitiq":               "PEC (Mitiq)",
    "pna_pre":                 "PNA (pre)",
    "pna_post":                "PNA (post)",
}

# CSV "Technique" column → internal technique key.  These keys are the data
# file's own spelling and must not be renamed with the display labels above;
# the CSV still says "ZNE (IBM)" / "PEC (IBM)" / "REM".
TECHNIQUE_MAP = {
    "Unmitigated":      "unmitigated",
    "REM":              "readout_error_mitigated",
    "ZNE (IBM)":        "zne_ibm",
    "ZNE (Mitiq)":      "zne_mitiq",
    "PEC (IBM)":        "pec_ibm",
    "PEC (Mitiq)":      "pec_mitiq",
    "PNA (Pre-heavy)":  "pna_pre",
    "PNA (Post-heavy)": "pna_post",
}

# Canonical technique ordering used by every cross-technique plot.
TECHNIQUES = list(TECHNIQUE_PALETTE.keys())

# Panel layout for the per-circuit fidelity figure (plot 01): one column per
# technique family, one row per implementation of it.  TREX has a single
# implementation (IBM), so its lower cell stays empty and holds nothing.  Reading a
# column top-to-bottom is the implementation comparison (vendor vs open source,
# pre- vs post-heavy); reading across compares families.
FIDELITY_PANELS = [
    ["readout_error_mitigated", "zne_ibm",   "pec_ibm",   "pna_pre"],
    [None,                      "zne_mitiq", "pec_mitiq", "pna_post"],
]

# Fidelity a circuit has to reach to count as a usable result; drawn as a
# reference line in the fidelity figure and quoted in the paper text.
FIDELITY_TARGET = 0.8

# Exponent for the fidelity heatmap's colour ramp (matplotlib PowerNorm).
# gamma = 1 is a linear ramp, which wastes most of the scale: two thirds of the
# matrix sits above 0.7 and the rest is at or near 0, so a linear ramp paints
# every usable result the same dark shade.  gamma > 1 stretches the top of the
# ramp, where a 0.82 and a 0.99 are a real difference, and flattens the failures
# into one pale block.
FIDELITY_HEATMAP_GAMMA = 2.0

# Figures that go straight into the paper are drawn to the submission rules:
# the two-column text block is 505.89pt = 7.00in wide, so a figure* included at
# \textwidth is placed 1:1 and every font size below is also its printed size.
# The floor is 10pt on every glyph, including tick labels and the legend.
PAPER_WIDTH_IN = 7.00
# \columnwidth = 240.945pt = 3.334in, for a figure that sits in one column.
PAPER_COL_WIDTH_IN = 3.334
# Figure text is set at the document's \footnotesize (8pt on 10pt leading, as
# acmart[sigplan] defines it against a 10pt body), so a figure reads as an
# inset rather than competing with the prose around it.
PAPER_FONT_PT  = 8

def _paper_font_family() -> list:
    """
    Font stack for paper figures: Times.

    Nimbus Roman is URW's Times clone and carries regular, bold, italic and
    bold-italic, which the heatmap and several axis labels all need.  Liberation
    Serif (metric-compatible with Times New Roman) and STIX are the fallbacks;
    DejaVu Serif is last because it is noticeably wider and heavier than Times
    and would change every margin in this file.

    Size is not what the eye measures, the face is: matplotlib's default DejaVu
    Sans at the same nominal 10pt reads much larger than a Times at 10pt,
    because its x-height is near 0.55em against Times' ~0.45em.
    """
    from matplotlib import font_manager as fm
    available = {f.name for f in fm.fontManager.ttflist}
    for name in ("Nimbus Roman", "Liberation Serif", "Times New Roman",
                 "STIXGeneral", "DejaVu Serif"):
        if name in available:
            return [name]
    return ["serif"]


PAPER_FONT_FAMILY = _paper_font_family()

PAPER_RC = {
    "font.family":      PAPER_FONT_FAMILY,
    # Keep mathtext on the same face, so a $\times$ in a tick label does not
    # arrive in a different font from the digits beside it.
    "mathtext.fontset": "custom",
    "mathtext.rm":      PAPER_FONT_FAMILY[0],
    "mathtext.it":      f"{PAPER_FONT_FAMILY[0]}:italic",
    "mathtext.bf":      f"{PAPER_FONT_FAMILY[0]}:bold",
    "mathtext.default": "regular",
    "font.size":        PAPER_FONT_PT,
    "axes.titlesize":   PAPER_FONT_PT,
    "axes.labelsize":   PAPER_FONT_PT,
    "xtick.labelsize":  PAPER_FONT_PT,
    "ytick.labelsize":  PAPER_FONT_PT,
    "legend.fontsize":  PAPER_FONT_PT,
    "figure.titlesize": PAPER_FONT_PT,
    "pdf.fonttype":     42,   # embed TrueType, not Type 3 — required by ACM
    "ps.fonttype":      42,
}

# CSV column → internal column name
COLUMN_MAP = {
    "Circuit":                     "circuit",
    "Transpiled Qubit count":      "n_qubits",
    "Transpiled Gate count":       "n_gates",
    "Fidelity":                    "mitigated_fidelity",
    "QPU time cost (s)":           "actual_quantum_seconds",
    "Estimated QPU time cost (s)": "est_quantum_seconds",
    "Shot Count":                  "num_shots",
    "Run Wall Time (s)":           "run_wall_s",
    "Noise Model Generation (s)":  "noise_model_gen_s",
    "Sampling (s)":                "sampling_s",
    "Folding (s)":                 "folding_s",
    "Measurement Plan (s)":        "meas_plan_s",
    "Propagation (s)":             "propagation_s",
    "Executions (s)":              "executions_s",
    "Estimation (s)":              "estimation_s",
    "Extrapolation (s)":           "extrapolation_s",
    "CWA":                         "circuit_weighted_avg_error",
    "ESP":                         "expected_success_prob",
    "Backend":                     "backend",
}

# Purely-classical phase columns.  "Executions (s)" is deliberately excluded:
# it is wall-clock time for the execution stage (including IBM queue wait), not
# classical compute.  Quantum cost always comes from "QPU time cost (s)".
CLASSICAL_PHASE_COLS = [
    "noise_model_gen_s", "sampling_s", "folding_s",
    "meas_plan_s", "propagation_s", "estimation_s", "extrapolation_s",
]

# Per-technique pipeline: (column, label), in the order the phases actually
# run, with the QPU stage sitting at its real position in the sequence rather
# than being appended at the end.  Where it sits is the whole point of the
# pre-heavy / post-heavy distinction, so a plot that always drew it last would
# contradict the pipeline figures of Section 2.  The orders below are those
# figures: ZNE folds, executes, then extrapolates; PEC builds a noise model,
# samples, executes, then estimates; PNA pre-heavy propagates before executing
# and PNA post-heavy propagates after.  Each technique instruments only the
# phases it actually runs.
QPU_PHASE = "actual_quantum_seconds"

PHASE_SPECS = {
    "zne_mitiq": [
        ("folding_s",         "Circuit folding"),
        (QPU_PHASE,           "QPU execution"),
        ("extrapolation_s",   "Extrapolation"),
    ],
    "pec_mitiq": [
        ("noise_model_gen_s", "Noise model gen."),
        ("sampling_s",        "Circuit sampling"),
        (QPU_PHASE,           "QPU execution"),
        ("estimation_s",      "Estimation"),
    ],
    "pna_pre": [
        ("noise_model_gen_s", "Noise model gen."),
        ("propagation_s",     "Propagation"),
        (QPU_PHASE,           "QPU execution"),
    ],
    "pna_post": [
        ("noise_model_gen_s", "Noise model gen."),
        ("meas_plan_s",       "Measurement plan"),
        (QPU_PHASE,           "QPU execution"),
        ("propagation_s",     "Propagation"),
    ],
}

# One colour per phase, shared across techniques so a phase reads the same
# everywhere it appears.
PHASE_COLOURS = {
    "folding_s":         "#bae6fd",
    "extrapolation_s":   "#7c3aed",
    "noise_model_gen_s": "#fde68a",
    "sampling_s":        "#a7f3d0",
    "estimation_s":      "#fca5a5",
    "meas_plan_s":       "#fbcfe8",
    "propagation_s":     "#c4b5fd",
}

# Colormaps and polarity colours; swapped by apply_accessible_style().
CMAP_DIVERGING  = "RdYlGn"
CMAP_SEQUENTIAL = "YlOrRd"
GOOD_COLOUR     = "#10b981"   # improvement / positive Δ
BAD_COLOUR      = "#ef4444"   # degradation / negative Δ
BAD_HATCH       = ""
INK             = "#1f2328"   # text and outlines
MUTED           = "#6b7280"   # secondary text, reference lines
GRIDLINE        = "#d4d4d8"   # recessive grid

# ─── Accessible (colourblind / greyscale) style ───────────────────────────────
#
# Enabled with --accessible.  Colour alone cannot separate eight techniques for
# every reader: the palette below passes CVD checks for *adjacent* marks (bars
# in a group, stacked segments), but no 8-colour palette stays distinct across
# all pairs under colour-vision deficiency, and several slots collapse to the
# same grey in print (e.g. green #008300 and violet #4a3aa7 are both ~76/255).
# So every technique also gets a redundant non-colour channel — a hatch on bars,
# a marker shape on points, a dash pattern on lines — and marks get dark
# outlines so light slots (yellow, aqua) hold up against the white page.

ACCESSIBLE = False

# Validated categorical palette, in slot order — the order is part of the CVD
# guarantee (adjacent-pair ΔE >= 9.1 under protan/deutan simulation).
ACCESSIBLE_PALETTE = {
    "unmitigated":             "#2a78d6",   # blue
    "readout_error_mitigated": "#eb6834",   # orange
    "zne_ibm":                 "#1baf7a",   # aqua
    "zne_mitiq":               "#eda100",   # yellow
    "pec_ibm":                 "#e87ba4",   # magenta
    "pec_mitiq":               "#008300",   # green
    "pna_pre":                 "#4a3aa7",   # violet
    "pna_post":                "#e34948",   # red
}

TECHNIQUE_HATCHES = {
    "unmitigated":             "",
    "readout_error_mitigated": "..",
    "zne_ibm":                 "//",
    "zne_mitiq":               "\\\\",
    "pec_ibm":                 "xx",
    "pec_mitiq":               "++",
    "pna_pre":                 "--",
    "pna_post":                "oo",
}

TECHNIQUE_MARKERS = {
    "unmitigated":             "o",
    "readout_error_mitigated": "s",
    "zne_ibm":                 "^",
    "zne_mitiq":               "v",
    "pec_ibm":                 "D",
    "pec_mitiq":               "P",
    "pna_pre":                 "X",
    "pna_post":                "*",
}

TECHNIQUE_LINESTYLES = {
    "unmitigated":             "-",
    "readout_error_mitigated": (0, (1, 1)),
    "zne_ibm":                 "--",
    "zne_mitiq":               "-.",
    "pec_ibm":                 (0, (5, 1)),
    "pec_mitiq":               (0, (3, 1, 1, 1, 1, 1)),
    "pna_pre":                 ":",
    "pna_post":                (0, (8, 2, 2, 2)),
}

# Each phase gets its own hatch; the QPU segment stacked on top stays solid.
PHASE_HATCHES = {
    "folding_s":         "//",
    "extrapolation_s":   "xx",
    "noise_model_gen_s": "..",
    "sampling_s":        "\\\\",
    "estimation_s":      "oo",
    "meas_plan_s":       "++",
    "propagation_s":     "--",
}

# Populated by load_data(): circuit → transpiled gate count of the Unmitigated
# run.  Used as the canonical per-circuit size for ordering and for the x-axis
# of cross-technique plots, because each technique transpiles to a slightly
# different gate count and mixing them would make the x-axis ambiguous.
CIRCUIT_GATE_COUNTS: dict[str, int] = {}
CIRCUIT_ORDER: list[str] = []


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """
    Load the flat per-(circuit, technique) CSV into the shape the plots expect.

    One row per circuit × technique.  Rows whose metrics are entirely blank
    (runs that did not complete, currently PEC Mitiq and both PNA variants on
    vqe_uccsd_n8) are dropped, so no plot has to special-case an all-NaN cell.

    Two gate-count columns are exposed:
      n_gates         — the transpiled gate count of *this* row's technique
      circuit_n_gates — the Unmitigated gate count for the circuit (canonical
                        circuit size; identical across all techniques)

    Timing columns are sparse by construction — each technique populates only
    the phases it runs.  classical_total_s sums whatever phases are present.
    """
    df = pd.read_csv(DATA_CSV)
    df = df.rename(columns=COLUMN_MAP)
    df["technique"] = df["Technique"].map(TECHNIQUE_MAP)
    unknown = df[df["technique"].isna()]["Technique"].unique()
    if len(unknown):
        raise ValueError(f"Unrecognised technique(s) in {DATA_CSV}: {list(unknown)}")
    # Runs that did not complete appear as placeholder rows with every metric
    # blank (PEC Mitiq and both PNA variants on vqe_uccsd_n8).  They must be
    # dropped rather than carried as NaN, because mitigated_fidelity_clipped
    # fills NaN with 0.0 and a never-run technique would otherwise be plotted as
    # a genuine zero-fidelity result.
    metric_cols = (["mitigated_fidelity", "actual_quantum_seconds",
                    "est_quantum_seconds", "num_shots"] + CLASSICAL_PHASE_COLS)
    incomplete = df[metric_cols].isna().all(axis=1)
    if incomplete.any():
        dropped = ", ".join(f"{r.circuit}/{r.Technique}"
                            for r in df[incomplete].itertuples())
        print(f"  Dropping {int(incomplete.sum())} incomplete run(s): {dropped}")
        df = df[~incomplete].copy()

    df = df.drop(columns=["Technique"])

    for c in ["n_qubits", "n_gates", "num_shots"]:
        df[c] = df[c].astype("Int64")

    # Fidelity is already reported in [0, 1]; clip defensively so downstream
    # axes never blow up if a future export contains a diverged estimator.
    df["mitigated_fidelity_clipped"] = df["mitigated_fidelity"].fillna(0.0).clip(0.0, 1.0)

    df["classical_total_s"] = df[CLASSICAL_PHASE_COLS].sum(axis=1, min_count=1)

    # Canonical circuit size = gate count of the Unmitigated run.
    global CIRCUIT_GATE_COUNTS, CIRCUIT_ORDER
    base = (df[df["technique"] == "unmitigated"]
            .set_index("circuit")["n_gates"].astype(int))
    CIRCUIT_GATE_COUNTS = base.to_dict()
    CIRCUIT_ORDER = list(base.sort_values().index)

    df["circuit_n_gates"] = df["circuit"].map(CIRCUIT_GATE_COUNTS)

    # Circuit family, derived from the circuit name.
    def _ctype(c):
        if "ising" in c:   return "ising"
        if "uccsd" in c:   return "vqe_uccsd"
        if "vqe" in c:     return "vqe"
        if "trotter" in c: return "trotter"
        return "other"

    df["circuit_type"] = df["circuit"].map(_ctype)

    return df.reset_index(drop=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def savefig(name: str, tight: bool = True) -> None:
    r"""
    Write the current figure to OUT_DIR.

    tight=False keeps the canvas at exactly the requested figsize instead of
    cropping to the drawn content.  Paper figures need it: a cropped PDF is no
    longer 7.00in wide, so \includegraphics[width=\textwidth] rescales it and
    every font size goes with it — a 10pt label on a 525pt canvas prints at
    9.6pt, under the submission floor.  Such a figure has to reserve its own
    margins via subplots_adjust.
    """
    path = os.path.join(OUT_DIR, name)
    if not tight:
        # A figure saved at a fixed canvas size silently shaves anything that
        # does not fit, and the usual cause is a label getting longer (a
        # rename, a bigger number).  Ink in the outermost pixels means
        # something was cut, so say so rather than shipping a trimmed label.
        fig = plt.gcf()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        # One pixel, and only solid ink: anti-aliasing puts faint grey in the
        # border of a figure whose content stops just short of it.
        edges = (buf[:1, :, :], buf[-1:, :, :], buf[:, :1, :], buf[:, -1:, :])
        if min(int(e.min()) for e in edges) < 128:
            sides = [n for n, e in zip(("top", "bottom", "left", "right"), edges)
                     if int(e.min()) < 128]
            print(f"  [clipped] {name}: ink reaches the canvas edge "
                  f"({', '.join(sides)}); widen the margin")
    plt.savefig(path, dpi=150, bbox_inches="tight" if tight else None)
    plt.close()
    print(f"  Saved: {path}")

def tc(t: str) -> str:  return TECHNIQUE_PALETTE.get(t, "#9ca3af")
def tl(t: str) -> str:  return TECHNIQUE_LABELS.get(t, t)
def circuit_label_with_gates(c: str) -> str:
    """`name (12.7k)` — the row's identity and its size in one tick label."""
    g = CIRCUIT_GATE_COUNTS.get(c)
    if g is None:
        return c
    size = f"{g/1000:.0f}k" if g >= 9500 else f"{g/1000:.1f}k"
    return f"{c} ({size})"


def ts2(t: str) -> str:
    """
    Technique label split across two lines, family then implementation.

    A horizontal two-line header is both shorter and shallower than the same
    text rotated: "PEC (Qiskit)" at 8pt is 0.59in wide and needs 0.30in of
    header depth at 30 degrees, against 0.35in wide and 0.22in deep stacked.
    """
    lab = TECHNIQUE_LABELS_SHORT.get(t, tl(t))
    return lab.replace(" (", "\n(", 1)


def ts(t: str) -> str:  return TECHNIQUE_LABELS_SHORT.get(t, tl(t))


def apply_accessible_style() -> None:
    """Switch every palette, colormap and output path to the accessible style."""
    global ACCESSIBLE, OUT_DIR, CMAP_DIVERGING, CMAP_SEQUENTIAL
    global GOOD_COLOUR, BAD_COLOUR, BAD_HATCH
    ACCESSIBLE = True
    OUT_DIR = os.path.join(OUTPUTS_ROOT, "plots_accessible")
    TECHNIQUE_PALETTE.update(ACCESSIBLE_PALETTE)
    # Blue ↔ red with a neutral midpoint: the two poles stay apart under
    # red-green CVD.  Heatmap cells print signed values, so the sign survives
    # greyscale too.
    CMAP_DIVERGING  = "RdBu"
    # Single hue, light → dark: magnitude stays monotonic in greyscale.
    CMAP_SEQUENTIAL = "Blues"
    GOOD_COLOUR = ACCESSIBLE_PALETTE["unmitigated"]   # blue
    BAD_COLOUR  = ACCESSIBLE_PALETTE["pna_post"]      # red
    BAD_HATCH   = "//"
    plt.rcParams["hatch.linewidth"] = 0.6


# Mark-style helpers.  In the default style they reproduce the original look
# exactly; in the accessible style they add the technique's hatch / marker /
# dash pattern and a dark outline.  Call sites must not also pass the keys
# these return (color, edgecolor(s), linewidth(s), hatch, marker, linestyle).

def bar_kw(t: str) -> dict:
    if not ACCESSIBLE:
        return dict(color=tc(t), edgecolor="white", linewidth=0.5)
    return dict(color=tc(t), edgecolor=INK, linewidth=0.6, hatch=TECHNIQUE_HATCHES[t])

def qpu_bar_kw(t: str) -> dict:
    """QPU bar beside the hatched phase bars — kept solid to stand apart."""
    if not ACCESSIBLE:
        return dict(color=tc(t), edgecolor="white")
    return dict(color=tc(t), edgecolor=INK, linewidth=0.6)

def phase_bar_kw(col: str) -> dict:
    if not ACCESSIBLE:
        return dict(color=PHASE_COLOURS[col], edgecolor="white")
    return dict(color=PHASE_COLOURS[col], edgecolor=INK, linewidth=0.6,
                hatch=PHASE_HATCHES[col])

def scatter_kw_line(t: str) -> dict:
    """scatter_kw for Axes.plot, which spells the outline kwargs differently."""
    if not ACCESSIBLE:
        return dict(color=tc(t), markeredgecolor="white", markeredgewidth=0.4,
                    marker="o")
    return dict(color=tc(t), markeredgecolor=INK, markeredgewidth=0.6,
                marker=TECHNIQUE_MARKERS[t])

def scatter_kw(t: str) -> dict:
    if not ACCESSIBLE:
        return dict(color=tc(t), edgecolors="white", linewidths=0.4)
    return dict(color=tc(t), edgecolors=INK, linewidths=0.6,
                marker=TECHNIQUE_MARKERS[t])

def line_kw(t: str, marker: bool = True) -> dict:
    """marker=False drops the marker in the default style only; the accessible
    style always marks points so series stay separable without colour."""
    if not ACCESSIBLE:
        return dict(color=tc(t), marker="o" if marker else None)
    return dict(color=tc(t), marker=TECHNIQUE_MARKERS[t],
                linestyle=TECHNIQUE_LINESTYLES[t],
                markeredgecolor=INK, markeredgewidth=0.6)

def marrakesh(df: pd.DataFrame) -> pd.DataFrame:
    """
    Restrict to ibm_marrakesh rows.  The current dataset is marrakesh-only, so
    this is a no-op, but it is kept so a future multi-backend export cannot
    silently average across hardware with different calibrations.
    """
    return df[df["backend"] == "ibm_marrakesh"].copy()

def circuits_in(df: pd.DataFrame) -> list[str]:
    """Circuits present in df, ordered by canonical gate count."""
    present = set(df["circuit"].unique())
    return [c for c in CIRCUIT_ORDER if c in present]

def xlabels(circuits):
    return [c.replace("_", "\n") for c in circuits]

def circuit_size_labels(circuits):
    """`name (size)` tick labels, with the transpiled gate count abbreviated."""
    def k(g):
        return f"{g/1000:.0f}k" if g >= 10_000 else f"{g/1000:.1f}k"
    return [f"{c}  ({k(CIRCUIT_GATE_COUNTS[c])})" for c in circuits]

def grouped_offsets(n, w):
    return np.linspace(-(n - 1) / 2 * w, (n - 1) / 2 * w, n)

def value_for(df, circuit, technique, col):
    """Single scalar for a (circuit, technique) cell, or NaN when absent."""
    row = df[(df["circuit"] == circuit) & (df["technique"] == technique)]
    if len(row) == 0 or row[col].isna().all():
        return np.nan
    return float(row[col].iloc[0])


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 01 — Fidelity grouped bar: all circuits × all techniques
# ─────────────────────────────────────────────────────────────────────────────
def plot_fidelity_bar(df):
    """
    Fidelity of every technique on every circuit, faceted one panel per
    technique, with the unmitigated baseline repeated as a tick on every bar.

    The single grouped bar chart this replaces put 8 techniques x 10 circuits =
    80 bars on one axis; at figure width each bar was ~2pt wide and neither
    comparison the section makes survived.  Faceting leaves at most two marks
    competing anywhere — the technique's bar and the baseline tick it has to
    beat — and the column layout of FIDELITY_PANELS turns the implementation
    comparison into a vertical one.

    Two kinds of empty cell are drawn differently on purpose: a measured
    fidelity of 0 (the estimator diverged, the run is worthless) gets a cross at
    the origin, a run that never completed gets "not run".  The grouped bar
    chart rendered both as an absent bar.

    Drawn to the submission rules — 7.00in wide, every glyph >= 10pt — so the
    PDF can be included at \textwidth in a figure* without being rescaled.
    """
    df = marrakesh(df)
    circuits = circuits_in(df)
    y = np.arange(len(circuits))
    pivot = df.pivot_table(index="circuit", columns="technique",
                           values="mitigated_fidelity_clipped",
                           aggfunc="mean").reindex(circuits)
    baseline = pivot["unmitigated"].values

    n_rows, n_cols = len(FIDELITY_PANELS), len(FIDELITY_PANELS[0])

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(PAPER_WIDTH_IN, 5.0),
                                 sharex=True, sharey=True)
        # Explicit margins, because this figure is saved uncropped so that it
        # lands in the paper at 1:1.  left reserves the circuit labels, bottom
        # the x scale, the axis label and the legend.
        fig.subplots_adjust(left=0.180, right=0.995, top=0.950, bottom=0.150,
                            wspace=0.10, hspace=0.40)

        for r, row in enumerate(FIDELITY_PANELS):
            for c, t in enumerate(row):
                ax = axes[r][c]
                if t is None:
                    ax.axis("off")
                    continue
                vals = (pivot[t].values if t in pivot.columns
                        else np.full(len(circuits), np.nan))

                ax.barh(y, np.nan_to_num(vals), height=0.7, zorder=3, **bar_kw(t))
                # Baseline tick on every row: beating it is the bar's only job.
                # The white halo keeps the tick legible where it falls inside
                # a dark fill, which in greyscale is most of the PNA panels.
                halo = [mpe.withStroke(linewidth=2.8, foreground="white")]
                for yi, b in zip(y, baseline):
                    ax.plot([b, b], [yi - 0.46, yi + 0.46], color=INK, lw=1.3,
                            zorder=5, solid_capstyle="butt", path_effects=halo)
                for yi, v in zip(y, vals):
                    if np.isnan(v):
                        ax.text(0.06, yi, "not run", va="center", style="italic",
                                color=MUTED, zorder=6)
                    elif v == 0:
                        ax.plot(0.03, yi, marker="x", ms=5, mew=1.3,
                                color=INK, ls="none", zorder=6)

                ax.axvline(FIDELITY_TARGET, color=MUTED, lw=0.9,
                           ls=(0, (3, 2)), zorder=2)
                ax.set_title(ts(t), pad=4)
                ax.set_xlim(0, 1.03)
                ax.set_ylim(len(circuits) - 0.5, -0.5)
                ax.set_xticks([0, 0.5, 1.0])
                ax.set_xticklabels(["0", ".5", "1"])
                # sharex hides the upper row's tick labels; the two rows are
                # far enough apart that the upper one needs its own scale.
                ax.tick_params(pad=2, labelbottom=True)
                ax.grid(axis="x", color=GRIDLINE, lw=0.5, zorder=0)
                ax.set_axisbelow(True)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)

        # Circuit labels once per panel row, on the leftmost panel that is drawn.
        for r, row in enumerate(FIDELITY_PANELS):
            c = next(i for i, t in enumerate(row) if t is not None)
            axes[r][c].set_yticks(y)
            axes[r][c].set_yticklabels(circuits)
            axes[r][c].tick_params(axis="y", labelleft=True)

        handles = [
            plt.Line2D([], [], color=INK, lw=1.3, label="Unmitigated baseline"),
            plt.Line2D([], [], color=MUTED, lw=0.9, ls=(0, (3, 2)),
                       label=f"{FIDELITY_TARGET:g} fidelity target"),
            plt.Line2D([], [], color=INK, marker="x", ls="none", ms=5, mew=1.3,
                       label="fidelity collapsed to 0"),
        ]
        fig.legend(handles=handles, ncol=3, frameon=False, loc="lower center",
                   bbox_to_anchor=(0.55, 0.0), handlelength=1.8,
                   columnspacing=2.2, handletextpad=0.5)
        fig.supxlabel("Fidelity", y=0.062)
        savefig("01_fidelity_bar_by_circuit_technique.pdf", tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 01b — Fidelity heatmap: all circuits × all techniques, exact values
# ─────────────────────────────────────────────────────────────────────────────
def techniques_by_mean_gain(df) -> list:
    """
    TECHNIQUES with the mitigation columns sorted by mean fidelity gain over
    the unmitigated baseline, worst first.

    Averaged over all ten circuits, scoring a run that never completed as a
    fidelity of 0 rather than dropping it.  Three configurations never
    finished vqe_uccsd_n8, the hardest circuit in the suite, and averaging
    each technique only over what it managed would rank those three above
    techniques that were penalised for attempting it.  Scoring the missing
    run as nothing delivered keeps every technique on the same ten circuits.

    Note this is the ordering key only; the cells themselves still distinguish
    a measured 0.00 from a run that did not complete.
    """
    df = marrakesh(df)
    piv = df.pivot_table(index="circuit", columns="technique",
                         values="mitigated_fidelity_clipped", aggfunc="mean")
    mitig = [t for t in TECHNIQUES if t != "unmitigated" and t in piv.columns]
    gain = {t: (piv[t].fillna(0.0) - piv["unmitigated"]).mean() for t in mitig}
    return ["unmitigated"] + sorted(mitig, key=lambda t: gain[t])


def plot_fidelity_heatmap(df, columns=None,
                          name="01b_fidelity_heatmap_by_circuit_technique.pdf"):
    """
    The same matrix as plot 01, as a table the reader can quote from: every
    fidelity is printed, and the fill is only there to make the shape of the
    result visible at a glance.

    The ramp is a PowerNorm of exponent FIDELITY_HEATMAP_GAMMA rather than
    linear.  Fidelity is not uniformly distributed here — most cells are either
    above 0.7 or at 0 — so a linear ramp spends most of its range on a band
    nothing lands in, and 0.82 and 0.99 come out the same colour.

    `columns` overrides the technique order and `name` the output file, so the
    same matrix can also be drawn sorted by how much each technique actually
    bought.  The heavy rule is drawn only when the unmitigated column leads,
    since it marks the baseline everything to its right has to beat.

    Same paper geometry as plot 01: 7.00in wide, >= 10pt on every glyph, saved
    uncropped.
    """
    cols = list(columns) if columns else list(TECHNIQUES)
    df = marrakesh(df)
    circuits = circuits_in(df)
    pivot = (df.pivot_table(index="circuit", columns="technique",
                            values="mitigated_fidelity_clipped", aggfunc="mean")
               .reindex(index=circuits, columns=cols))
    M = pivot.values.astype(float)

    norm = mcolors.PowerNorm(gamma=FIDELITY_HEATMAP_GAMMA, vmin=0.0, vmax=1.0)

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(PAPER_WIDTH_IN, 3.40))
        fig.subplots_adjust(left=0.142, right=0.900, top=0.820, bottom=0.035)

        im = ax.imshow(M, cmap=CMAP_SEQUENTIAL, norm=norm, aspect="auto")

        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isnan(v):
                    # Never run, which is not the same result as a fidelity of
                    # 0 and must not be readable as one.
                    ax.add_patch(mpatches.Rectangle(
                        (j - .5, i - .5), 1, 1, facecolor="#f4f4f5",
                        edgecolor="white", hatch="///", lw=0.8, zorder=2))
                    ax.text(j, i, "n/a", ha="center", va="center", zorder=3,
                            color=MUTED, style="italic")
                else:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", zorder=3,
                            color="white" if norm(v) > 0.6 else INK,
                            fontweight="bold" if v >= FIDELITY_TARGET else "normal")

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([ts(t) for t in cols], rotation=30, ha="left",
                           rotation_mode="anchor")
        ax.xaxis.set_ticks_position("top")
        ax.set_yticks(range(len(circuits)))
        ax.set_yticklabels(circuits)
        ax.tick_params(length=0, pad=3)

        # White gaps between cells, and a heavier rule after the unmitigated
        # column: everything to its right has to beat it.
        ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(circuits), 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="minor", length=0)
        if cols[0] == "unmitigated":
            ax.axvline(0.5, color=INK, lw=1.2, zorder=4)
        for side in ax.spines.values():
            side.set_visible(False)

        # Ticks at the thresholds that mean something rather than at even
        # intervals: an even-interval scale bunches its low labels together
        # once the ramp is non-linear.
        cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.045,
                          ticks=[0, 0.5, FIDELITY_TARGET, 0.9, 1.0])
        cb.set_label("Fidelity")
        cb.outline.set_visible(False)

        savefig(name, tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 01d — Fidelity *change* against the unmitigated baseline (not in paper)
# ─────────────────────────────────────────────────────────────────────────────
def plot_fidelity_delta_heatmap(df, columns=None,
                                name="01d_fidelity_delta_heatmap.pdf"):
    """
    The same matrix as plot 01c, but every mitigation cell reports what the
    technique *changed* rather than what it returned.  The unmitigated column
    is left as absolute fidelity, since it is the thing the others are
    measured against and a column of zeros would say nothing.

    That makes two quantities in one grid, so they get two scales and two
    colourbars: the baseline keeps the sequential ramp of plot 01b/01c, and
    the deltas get a diverging ramp centred on zero, symmetric so that a gain
    and a loss of the same size are equally strong.  Mixing them on one scale
    would paint an absolute 0.90 and a +0.90 gain the same colour, which is
    the mistake this figure exists to avoid.

    Every cell still prints its number, signed for the deltas, so the sign
    survives greyscale even though a diverging ramp does not.
    """
    df = marrakesh(df)
    circuits = circuits_in(df)
    cols = list(columns) if columns else techniques_by_mean_gain(df)
    if cols[0] != "unmitigated":          # the baseline column anchors the grid
        cols = ["unmitigated"] + [c for c in cols if c != "unmitigated"]
    pivot = (df.pivot_table(index="circuit", columns="technique",
                            values="mitigated_fidelity_clipped", aggfunc="mean")
               .reindex(index=circuits, columns=cols))
    base = pivot["unmitigated"].values.astype(float)
    M = pivot.values.astype(float)

    delta = M.copy()
    delta[:, 1:] = M[:, 1:] - base[:, None]
    vmax = float(np.nanmax(np.abs(delta[:, 1:])))

    base_only  = np.full_like(M, np.nan); base_only[:, 0]  = M[:, 0]
    delta_only = np.full_like(M, np.nan); delta_only[:, 1:] = delta[:, 1:]

    norm_base  = mcolors.PowerNorm(gamma=FIDELITY_HEATMAP_GAMMA, vmin=0.0, vmax=1.0)
    norm_delta = mcolors.Normalize(vmin=-vmax, vmax=vmax)

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(PAPER_WIDTH_IN, 2.30))
        fig.subplots_adjust(left=0.215, right=0.880, top=0.868, bottom=0.030)

        im_b = ax.imshow(np.ma.masked_invalid(base_only), cmap=CMAP_SEQUENTIAL,
                         norm=norm_base, aspect="auto")
        im_d = ax.imshow(np.ma.masked_invalid(delta_only), cmap=CMAP_DIVERGING,
                         norm=norm_delta, aspect="auto")

        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = delta[i, j]
                if np.isnan(v):
                    ax.add_patch(mpatches.Rectangle(
                        (j - .5, i - .5), 1, 1, facecolor="#f4f4f5",
                        edgecolor="white", hatch="///", lw=0.8, zorder=2))
                    ax.text(j, i, "n/a", ha="center", va="center", zorder=3,
                            color=MUTED, style="italic")
                elif j == 0:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", zorder=3,
                            color="white" if norm_base(v) > 0.6 else INK)
                else:
                    shade = abs(norm_delta(v) - 0.5) * 2      # 0 at the midpoint
                    ax.text(j, i, f"{v:+.2f}", ha="center", va="center", zorder=3,
                            color="white" if shade > 0.65 else INK)

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([ts2(t) for t in cols], linespacing=0.95)
        ax.xaxis.set_ticks_position("top")
        ax.set_yticks(range(len(circuits)))
        ax.set_yticklabels([circuit_label_with_gates(c) for c in circuits])
        ax.tick_params(length=0, pad=2)
        ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(circuits), 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="minor", length=0)
        ax.axvline(0.5, color=INK, lw=1.2, zorder=4)
        for side in ax.spines.values():
            side.set_visible(False)

        # Two bars side by side, each with room for its own tick labels and
        # rotated title, so the left bar's label does not land on the right bar.
        # The F bar sits left of the row labels, beside the one column it
        # describes; the delta bar stays right, beside the columns it describes.
        box = ax.get_position()
        # Each bar is titled above rather than labelled beside it: the header
        # band is already empty there, so the label costs no width.
        cax_d = fig.add_axes([box.x1 + 0.014, box.y0, 0.011, box.height])
        cb_d = fig.colorbar(im_d, cax=cax_d,
                            ticks=[-round(vmax, 1), 0, round(vmax, 1)])
        cax_d.set_title(r"$\Delta F$", pad=3)
        cb_d.outline.set_visible(False)

        cax_b = fig.add_axes([0.038, box.y0, 0.011, box.height])
        cb_b = fig.colorbar(im_b, cax=cax_b, ticks=[0, 0.5, 1.0])
        cax_b.yaxis.set_ticks_position("left")
        cax_b.set_title(r"$F$", pad=3)
        cb_b.outline.set_visible(False)

        savefig(name, tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 02 — removed
#
#  Was: PEC Mitiq diverged estimator values.  It needed the raw, un-clipped
#  mitigated value, which the CSV does not carry (only the final fidelity).
#  Plot numbers are intentionally left gapped so surviving figure filenames
#  keep their original numbering.
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 03 — Quantum vs Classical time breakdown (grouped bars, log y)
# ─────────────────────────────────────────────────────────────────────────────
def plot_quantum_classical_breakdown(df):
    """
    One panel per instrumented technique: its classical phases (from
    PHASE_SPECS) beside the QPU time it charged, on a log y-axis.

    The phases within a single technique span five to eight decades — PEC Mitiq
    on vqe_uccsd_n6 spends 21 474 s sampling and 0.0004 s estimating — so a
    linear axis renders the cheap phases as nothing at all.  The bars are
    grouped rather than stacked because a stacked segment on a log axis is
    drawn log(bottom + value) − log(bottom) tall, so its height would no longer
    represent its value.  Totals are therefore not shown; per-phase comparison
    is.

    Bars run left to right in the order the phases execute, taken from the
    pipeline figures of Section 2, so the QPU bar sits where the hardware
    actually runs rather than at the end of every group:

    ZNE Mitiq:       folding -> QPU -> extrapolation
    PEC Mitiq:       noise model gen -> sampling -> QPU -> estimation
    PNA Pre-heavy:   noise model gen -> propagation -> QPU
    PNA Post-heavy:  noise model gen -> measurement plan -> QPU -> propagation

    The last two are the same technique either side of the QPU, which is what
    "pre-heavy" and "post-heavy" name, and only a time-ordered x axis shows it.

    The Qiskit Runtime primitives behind ZNE (Qiskit) and PEC (Qiskit) expose no
    phase instrumentation, so those two are absent.  PNA is present despite
    also being IBM code: it ships as the open-source qiskit-addon-pna, which
    is instrumented.
    Quantum cost is "QPU time cost (s)" — the hardware charge, not the
    "Executions (s)" wall clock, which includes queue wait.
    """
    df = marrakesh(df)
    techs = list(PHASE_SPECS.keys())

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Quantum vs Classical Time Breakdown per Technique — ibm_marrakesh\n"
                 "(classical phases beside QPU charge, log scale; queue wait excluded)",
                 fontsize=12, fontweight="bold")

    for ax, t in zip(axes.flat, techs):
        sub = (df[(df["technique"] == t) & df["actual_quantum_seconds"].notna()]
               .sort_values("circuit_n_gates"))
        if sub.empty:
            ax.set_visible(False)
            continue

        circuits = sub["circuit"].tolist()
        x = np.arange(len(circuits))

        series = [
            (col, f"{label} (quantum)", qpu_bar_kw(t)) if col == QPU_PHASE
            else (col, f"{label} (classical)", phase_bar_kw(col))
            for col, label in PHASE_SPECS[t]
        ]

        w = 0.82 / len(series)
        for off, (col, label, kw) in zip(grouped_offsets(len(series), w), series):
            vals = sub[col].astype(float).values
            # A missing or zero phase gets no bar at all, rather than one drawn
            # down to whatever floor the log axis happens to pick.
            vals = np.where(np.isfinite(vals) & (vals > 0), vals, np.nan)
            ax.bar(x + off, vals, width=w, label=label, **kw)

        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels(circuits), fontsize=7.5)
        ax.set_ylabel("Time, seconds (log scale)")
        ax.set_title(f"{tl(t)}")
        # One row, so the legend reads left to right in the same pipeline order
        # as the bars.  A two-column legend fills column-major and would list
        # the phases out of sequence, which is the thing this plot is for.
        ax.legend(fontsize=7.5, ncol=len(series), columnspacing=1.0,
                  handletextpad=0.4, loc="upper left")
        ax.grid(axis="y", alpha=0.3, which="both")

    for ax in axes.flat[len(techs):]:
        ax.set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig("03_quantum_classical_time_breakdown.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 04 — Runtime scaling with circuit size (gate count) per technique
# ─────────────────────────────────────────────────────────────────────────────
def plot_runtime_scaling_gatecounts(df):
    df = marrakesh(df)
    fig, ax = plt.subplots(figsize=(9, 6))

    for t in TECHNIQUES:
        sub = df[(df["technique"] == t) & df["circuit_n_gates"].notna()
                 & df["actual_quantum_seconds"].notna()]
        sub = sub.groupby("circuit").agg(
            n_gates=("circuit_n_gates", "first"),
            actual_quantum_seconds=("actual_quantum_seconds", "mean")
        ).reset_index().sort_values("n_gates")
        if sub.empty: continue
        ax.plot(sub["n_gates"], sub["actual_quantum_seconds"],
                label=tl(t), linewidth=1.8, markersize=6, **line_kw(t))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Transpiled Gate Count (log scale)")
    ax.set_ylabel("QPU Time Cost, seconds (log scale)")
    ax.set_title("QPU Time Scaling with Circuit Size (Gate Count)\nDifferent techniques scale very differently")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    savefig("04_runtime_scaling_gate_count.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 05 — Runtime scaling with transpiled qubit count per technique
# ─────────────────────────────────────────────────────────────────────────────
def plot_runtime_scaling_qubits(df):
    """
    Scatter (not a line) of QPU seconds against transpiled qubit count.

    Several circuits share a transpiled qubit count while differing by orders of
    magnitude in gates — vqe_n4 (414), vqe_uccsd_n4 (1832) and basis_trotter_n4
    (12 732) all transpile to 4 qubits — so joining them per technique would
    draw a trend line through unrelated workloads.  The vertical spread at a
    fixed x is exactly the point: qubit count does not set the QPU cost.
    """
    df = marrakesh(df)
    fig, ax = plt.subplots(figsize=(9, 6))

    for t in TECHNIQUES:
        sub = df[(df["technique"] == t) & df["n_qubits"].notna()
                 & df["actual_quantum_seconds"].notna()]
        sub = sub.groupby("circuit").agg(
            n_qubits=("n_qubits", "first"),
            actual_quantum_seconds=("actual_quantum_seconds", "mean")
        ).reset_index().sort_values("n_qubits")
        if sub.empty: continue
        ax.plot(sub["n_qubits"], sub["actual_quantum_seconds"],
                label=tl(t), linewidth=1.8, markersize=6, **line_kw(t))

    ax.set_xlabel("Transpiled Qubit Count")
    ax.set_yscale("log")
    ax.set_ylabel("QPU Time Cost, seconds (log scale)")
    ax.set_title("QPU Time vs Transpiled Qubit Count\n"
                 "(vertical spread at one qubit count = gate-count variation; "
                 "contrast with gate-count scaling)")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    savefig("05_runtime_scaling_qubit_count.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 06 — ZNE Mitiq time breakdown scaling (folding + QPU + extrapolation)
# ─────────────────────────────────────────────────────────────────────────────
def plot_zne_mitiq_time_scaling(df):
    """
    ZNE Mitiq time breakdown: circuit folding (classical) and QPU charge, per
    circuit and against gate count.  Extrapolation is reported separately in the
    CSV and is < 0.01 s everywhere, so it is annotated rather than stacked.
    """
    df = marrakesh(df)
    sub = df[(df["technique"] == "zne_mitiq") & df["circuit_n_gates"].notna()].copy()
    sub = sub.sort_values("circuit_n_gates")

    circuits    = sub["circuit"].tolist()
    fold_t      = sub["folding_s"].fillna(0).values.astype(float)
    exec_t      = sub["actual_quantum_seconds"].fillna(0).values.astype(float)
    extrap_t    = sub["extrapolation_s"].fillna(0).values.astype(float)
    gate_counts = sub["n_gates"].values.astype(float)

    x = np.arange(len(circuits))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: stacked bar (folding + QPU)
    ax = axes[0]
    ax.bar(x, fold_t, label="Circuit folding (classical)", **phase_bar_kw("folding_s"))
    ax.bar(x, exec_t, bottom=fold_t, label="QPU charge (quantum)", **qpu_bar_kw("zne_mitiq"))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels(circuits), fontsize=8)
    ax.set_ylabel("Time (seconds)")
    ax.set_title("ZNE (Mitiq): Time Breakdown per Circuit\n"
                 f"(extrapolation < {max(extrap_t.max(), 1e-3):.3f} s everywhere — omitted)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Right: folding + QPU vs gate count
    ax2 = axes[1]
    ax2.scatter(gate_counts, exec_t, s=70, zorder=3,
                label="QPU charge", **scatter_kw("zne_mitiq"))
    ax2.scatter(gate_counts, fold_t, color=PHASE_COLOURS["folding_s"], s=70, zorder=3,
                label="Circuit folding", marker="s" if ACCESSIBLE else "o",
                edgecolors=INK if ACCESSIBLE else tc("zne_mitiq"), linewidth=1)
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
    df = marrakesh(df)
    zne_ibm   = df[df["technique"] == "zne_ibm"].groupby("circuit")["mitigated_fidelity_clipped"].mean()
    zne_mitiq = df[df["technique"] == "zne_mitiq"].groupby("circuit")["mitigated_fidelity_clipped"].mean()
    unmit     = df[df["technique"] == "unmitigated"].groupby("circuit")["mitigated_fidelity_clipped"].mean()
    common = sorted(zne_ibm.index.intersection(zne_mitiq.index),
                    key=lambda c: CIRCUIT_GATE_COUNTS.get(c, 0))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: grouped bar (unmitigated, ZNE Qiskit, ZNE Mitiq)
    ax = axes[0]
    x = np.arange(len(common)); w = 0.25
    ax.bar(x - w, [unmit.get(c, 0) for c in common], width=w,
           label=tl("unmitigated"), **bar_kw("unmitigated"))
    ax.bar(x,     [float(zne_ibm[c]) for c in common], width=w,
           label=tl("zne_ibm"), **bar_kw("zne_ibm"))
    ax.bar(x + w, [float(zne_mitiq[c]) for c in common], width=w,
           label=tl("zne_mitiq"), **bar_kw("zne_mitiq"))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels(common), fontsize=8)
    ax.set_ylabel("Fidelity")
    ax.set_title("ZNE Qiskit vs ZNE Mitiq: Head-to-Head")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.3)

    # Right: scatter (diagonal = equal; above → Mitiq wins)
    ax2 = axes[1]
    ax2.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Equal")
    for t, lo, hi, lbl in [("zne_mitiq", [0, 1], [1, 1], "Mitiq better region"),
                           ("zne_ibm",   [0, 0], [0, 1], "Qiskit better region")]:
        ax2.fill_between([0, 1], lo, hi, color=tc(t), label=lbl, linewidth=0,
                         alpha=0.15 if ACCESSIBLE else 0.06,
                         hatch=TECHNIQUE_HATCHES[t] if ACCESSIBLE else None)
    for c in common:
        xi, yi = float(zne_ibm[c]), float(zne_mitiq[c])
        ax2.scatter(xi, yi, s=70, zorder=3,
                    **scatter_kw("zne_mitiq" if yi > xi else "zne_ibm"))
        ax2.annotate(c.replace("_", "\n"), (xi, yi),
                     textcoords="offset points", xytext=(5, 2), fontsize=7)
    ax2.set_xlabel("ZNE Qiskit Fidelity")
    ax2.set_ylabel("ZNE Mitiq Fidelity")
    ax2.set_xlim(0, 1.05); ax2.set_ylim(0, 1.05)
    ax2.set_title("ZNE Qiskit vs ZNE Mitiq\n(points above the diagonal → Mitiq wins)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    savefig("07_zne_ibm_vs_mitiq_fidelity.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 08 — PEC: fidelity vs circuit size, and shot budget vs QPU cost
#            "Running more shots doesn't help once the circuit is large"
# ─────────────────────────────────────────────────────────────────────────────
def plot_pec_plateau(df):
    """
    PEC Qiskit and PEC Mitiq side by side, circuits ordered by gate count.

    Left:  fidelity per circuit against the unmitigated baseline — shows where
           PEC stops buying anything, where PEC Mitiq collapses to 0 (from
           ising_n26 upwards), and where PEC Qiskit follows it (vqe_uccsd_n6/n8).
    Right: the shot budget each variant spent to get there, with the 409 600-shot
           cap marked; bars are annotated with the fidelity those shots bought.

    (The original version coloured by PEC's noise overhead γ; the CSV does not
    carry that field, so circuit size and shot budget stand in for it.)
    """
    df = marrakesh(df)
    pec_techs = ["pec_ibm", "pec_mitiq"]
    techs     = ["unmitigated"] + pec_techs
    circuits  = circuits_in(df)
    SHOT_CAP  = 409_600

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("PEC Cost vs Benefit — ibm_marrakesh  (circuits ordered by gate count)",
                 fontsize=11, fontweight="bold")

    # Left: fidelity grouped bar — unmitigated baseline vs both PEC variants
    ax = axes[0]
    x = np.arange(len(circuits)); w = 0.27
    offsets = grouped_offsets(len(techs), w)
    for i, t in enumerate(techs):
        vals = [value_for(df, c, t, "mitigated_fidelity_clipped") for c in circuits]
        ax.bar(x + offsets[i], vals, width=w,
               label=tl(t) + (" (baseline)" if t == "unmitigated" else ""),
               **bar_kw(t))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels(circuits), fontsize=8)
    ax.set_ylabel("Fidelity")
    ax.set_ylim(0, 1.1)
    ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.3)
    ax.set_title("PEC Fidelity vs Circuit Size\n"
                 "(PEC Mitiq collapses to 0 from ising_n26 up; PEC Qiskit follows on the UCCSD n6/n8)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Right: shot budget spent per circuit, annotated with the fidelity it bought
    ax2 = axes[1]
    w2 = 0.38
    offsets2 = grouped_offsets(len(pec_techs), w2)
    for i, t in enumerate(pec_techs):
        shots = [value_for(df, c, t, "num_shots") for c in circuits]
        fids  = [value_for(df, c, t, "mitigated_fidelity_clipped") for c in circuits]
        ax2.bar(x + offsets2[i], shots, width=w2, label=tl(t), **bar_kw(t))
        for xi, (s, f) in zip(x + offsets2[i], zip(shots, fids)):
            if pd.isna(s) or pd.isna(f): continue
            ax2.annotate(f"fid {f:.2f}", (xi, s * 1.15), ha="center",
                         fontsize=6.5, rotation=90,
                         color=INK if ACCESSIBLE else ("#b91c1c" if f < 0.5 else "#166534"))
    ax2.axhline(SHOT_CAP, color=INK if ACCESSIBLE else "#ef4444", lw=1.5, ls="--",
                label=f"Shot cap ({SHOT_CAP:,})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels(circuits), fontsize=8)
    ax2.set_ylabel("Number of Shots (log scale)")
    ax2.set_yscale("log")
    ax2.set_ylim(top=SHOT_CAP * 12)
    ax2.set_title("PEC: More Shots ≠ Better Fidelity\n(cap reached on the large circuits with fidelity still at 0)")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="y", alpha=0.3, which="both")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    savefig("08_pec_fidelity_plateau.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 09 — Fidelity vs gate count for ALL techniques
#            "Gate count drives fidelity more than qubit count"
# ─────────────────────────────────────────────────────────────────────────────
def plot_fidelity_vs_gate_count(df):
    df = marrakesh(df)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: x = gate count
    ax = axes[0]
    for t in TECHNIQUES:
        sub = df[(df["technique"] == t) & df["circuit_n_gates"].notna()
                 & df["mitigated_fidelity_clipped"].notna()]
        if sub.empty: continue
        grp = sub.groupby("circuit").agg(n_gates=("circuit_n_gates", "first"),
                                         fid=("mitigated_fidelity_clipped", "mean")).reset_index()
        ax.scatter(grp["n_gates"], grp["fid"], label=tl(t),
                   s=60, alpha=0.85, **scatter_kw(t))
    ax.set_xscale("log")
    ax.set_xlabel("Transpiled Gate Count (log)")
    ax.set_ylabel("Fidelity")
    ax.set_title("Fidelity vs Gate Count\n(gate count is the primary driver of quality)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which="both")

    # Right: x = transpiled qubit count
    ax2 = axes[1]
    for t in TECHNIQUES:
        sub = df[(df["technique"] == t) & df["n_qubits"].notna()
                 & df["mitigated_fidelity_clipped"].notna()]
        if sub.empty: continue
        grp = sub.groupby("circuit").agg(n_qubits=("n_qubits", "first"),
                                         fid=("mitigated_fidelity_clipped", "mean")).reset_index()
        ax2.scatter(grp["n_qubits"], grp["fid"], label=tl(t),
                    s=60, alpha=0.85, **scatter_kw(t))
    ax2.set_xlabel("Transpiled Qubit Count")
    ax2.set_ylabel("Fidelity")
    ax2.set_title("Fidelity vs Transpiled Qubit Count\n"
                  "(qubit count alone is not a good predictor: r = +0.11 vs −0.72 for gates)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    savefig("09_fidelity_vs_gate_count_and_qubits.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 10 — Quantum time estimation vs actual (discrepancy)
# ─────────────────────────────────────────────────────────────────────────────
def plot_quantum_time_estimation_discrepancy(df):
    """
    ZNE (Qiskit) reports no estimate at all and is absent from both panels.
    """
    df = marrakesh(df)
    sub = df[df["est_quantum_seconds"].notna() & df["actual_quantum_seconds"].notna()].copy()
    sub = sub[(sub["est_quantum_seconds"] > 0) & (sub["actual_quantum_seconds"] > 0)]
    sub["ratio"] = sub["actual_quantum_seconds"] / sub["est_quantum_seconds"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: scatter (estimated vs actual, per technique)
    ax = axes[0]
    max_val = max(sub["est_quantum_seconds"].max(), sub["actual_quantum_seconds"].max()) * 1.1
    ax.plot([0, max_val], [0, max_val], "k--", lw=1, alpha=0.4, label="Perfect estimate")
    ax.fill_between([0, max_val], [0, max_val * 0.5], [0, max_val * 2], alpha=0.06,
                    color="#6b7280", label="Within 2×")
    for t in TECHNIQUES:
        seg = sub[sub["technique"] == t]
        if seg.empty: continue
        ax.scatter(seg["est_quantum_seconds"], seg["actual_quantum_seconds"],
                   label=tl(t), s=55, zorder=3, **scatter_kw(t))
    ax.set_xlabel("Estimated QPU Seconds")
    ax.set_ylabel("Actual QPU Seconds")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("QPU Time: Estimated vs Actual\n(estimates are systematically off, in both directions)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which="both")

    # Right: ratio (actual / estimated) vs gate count
    ax2 = axes[1]
    for t in TECHNIQUES:
        seg = sub[sub["technique"] == t]
        if seg.empty: continue
        ax2.scatter(seg["circuit_n_gates"], seg["ratio"], label=tl(t),
                    s=60, zorder=3, **scatter_kw(t))
    ax2.axhline(1.0, color="black", lw=1.2, ls="--", alpha=0.5, label="Accurate estimate")
    ax2.axhspan(0.5, 2.0, alpha=0.06, color="#6b7280")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Gate Count (log)")
    ax2.set_ylabel("Ratio: Actual / Estimated QPU Seconds")
    ax2.set_title("Estimation Accuracy vs Circuit Size\n(no consistent pattern — estimates are unreliable)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3, which="both")
    plt.tight_layout()
    savefig("10_quantum_time_estimation_vs_actual.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 11 — TREX (Qiskit): sometimes worse than unmitigated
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
           label="Unmitigated", **bar_kw("unmitigated"))
    ax.bar(x + w/2, [float(rem[c]) for c in common], width=w,
           label=TECHNIQUE_LABELS["readout_error_mitigated"], **bar_kw("readout_error_mitigated"))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels(common), fontsize=8)
    ax.set_ylabel("Fidelity")
    ax.set_title("TREX (Qiskit) vs Unmitigated\n(TREX barely shifts fidelity — gate error, not readout error, dominates)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Right: Δ fidelity (TREX − unmitigated), coloured red/green
    ax2 = axes[1]
    deltas = [float(rem[c]) - float(unmit[c]) for c in common]
    colors = [GOOD_COLOUR if d >= 0 else BAD_COLOUR for d in deltas]
    bars = ax2.bar(range(len(common)), deltas, color=colors,
                   edgecolor=INK if ACCESSIBLE else "white")
    for b, d in zip(bars, deltas):
        if d < 0:
            b.set_hatch(BAD_HATCH)
    ax2.axhline(0, color="black", lw=1)
    ax2.set_xticks(range(len(common)))
    ax2.set_xticklabels(xlabels(common), fontsize=8)
    ax2.set_ylabel("Δ Fidelity (TREX − Unmitigated)")
    ax2.set_title("Fidelity Change from TREX (Qiskit)\n"
                  + ("(solid blue = improvement; hatched red = degradation)" if ACCESSIBLE
                     else "(green = improvement; red = degradation)"))
    ax2.grid(axis="y", alpha=0.3)
    for i, d in enumerate(deltas):
        ax2.annotate(f"{d:+.3f}", (i, d + (0.002 if d >= 0 else -0.006)),
                     ha="center", fontsize=8)
    plt.tight_layout()
    savefig("11_readout_em_vs_unmitigated.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 12 — removed
#
#  Was: PEC noise overhead γ vs gate count.  The CSV carries no noise-overhead
#  column, and γ cannot be reconstructed from the remaining fields.
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 13 — Fidelity improvement heatmap (Δ vs unmitigated)
# ─────────────────────────────────────────────────────────────────────────────
def plot_fidelity_improvement_heatmap(df):
    df = marrakesh(df)
    unmit = df[df["technique"] == "unmitigated"].groupby("circuit")["mitigated_fidelity_clipped"].mean()
    techniques = [t for t in TECHNIQUES if t != "unmitigated"]
    circuits   = circuits_in(df)

    mat = np.full((len(circuits), len(techniques)), np.nan)
    for i, c in enumerate(circuits):
        base = unmit.get(c, np.nan)
        for j, t in enumerate(techniques):
            val = df[(df["circuit"] == c) & (df["technique"] == t)]["mitigated_fidelity_clipped"]
            if len(val) > 0 and not np.isnan(base):
                mat[i, j] = val.mean() - base

    fig, ax = plt.subplots(figsize=(10, 6))
    lim = np.nanmax(np.abs(mat))
    im = ax.imshow(mat, cmap=CMAP_DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(techniques)))
    ax.set_xticklabels([tl(t) for t in techniques], rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(len(circuits)))
    ax.set_yticklabels(
        [f"{c}  ({CIRCUIT_GATE_COUNTS.get(c, 0):,}g)" for c in circuits],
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
                        fontsize=7.5, color="black" if abs(v) < 0.6 * lim else "white")
    plt.tight_layout()
    savefig("13_fidelity_improvement_heatmap.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 14 — Cost-quality Pareto scatter
# ─────────────────────────────────────────────────────────────────────────────
def plot_cost_quality_pareto(df):
    df = marrakesh(df)
    sub = df[df["actual_quantum_seconds"].notna() & df["mitigated_fidelity_clipped"].notna()]

    fig, ax = plt.subplots(figsize=(9, 6))
    for t in TECHNIQUES:
        seg = sub[sub["technique"] == t]
        if seg.empty: continue
        ax.scatter(seg["actual_quantum_seconds"], seg["mitigated_fidelity_clipped"],
                   label=tl(t), s=65, alpha=0.85, **scatter_kw(t))

    ax.set_xscale("log")
    ax.set_xlabel("QPU Time Cost, seconds (log scale)")
    ax.set_ylabel("Mitigated Fidelity (quality)")
    ax.set_title("Cost–Quality Pareto: Fidelity vs QPU Seconds\n"
                 "Top-left = best value (high fidelity, low cost)")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    savefig("14_cost_quality_pareto.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 15 — Radar chart: technique × circuit family
# ─────────────────────────────────────────────────────────────────────────────
def plot_technique_radar(df):
    df = marrakesh(df)
    families = {
        "VQE\n(n=4)":              ["vqe_n4"],
        "UCCSD\n(n≤8)":            ["vqe_uccsd_n4", "vqe_uccsd_n6", "vqe_uccsd_n8"],
        "Trotter\n(n=4)":          ["basis_trotter_n4"],
        "Ising\nSmall\n(≤n26)":    ["ising_n10", "ising_n26"],
        "Ising\nMedium\n(n34-66)": ["ising_n34", "ising_n66"],
        "Ising\nLarge\n(n98)":     ["ising_n98"],
    }
    # A circuit added to the CSV but not to a family above would be silently
    # absent from this plot only, while appearing in every other one.
    unassigned = set(df["circuit"].unique()) - {c for cs in families.values() for c in cs}
    if unassigned:
        raise ValueError(f"Circuit(s) missing from the radar families: {sorted(unassigned)}")

    cats = list(families.keys())
    N = len(cats)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist() + [0]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for t in TECHNIQUES:
        values = []
        for circuits in families.values():
            seg = df[(df["technique"] == t) & df["circuit"].isin(circuits)]["mitigated_fidelity_clipped"]
            values.append(float(seg.mean()) if len(seg) > 0 else 0.0)
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=tl(t), **line_kw(t, marker=False))
        ax.fill(angles, values, alpha=0.06, color=tc(t))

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

    ZNE:  sampling proxy = circuit folding;   post-processing = extrapolation
    PEC:  sampling       = circuit sampling;  post-processing = estimation

    Post-processing is orders of magnitude smaller than sampling in both cases,
    so it is drawn in milliseconds on a secondary y-axis.
    """
    df = marrakesh(df)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Sampling & Post-Processing Time Breakdown\n"
                 "ZNE (top) and PEC (bottom) — Mitiq only", fontsize=12, fontweight="bold")

    panels = [
        # (row, technique, sampling col, sampling label, sampling colour,
        #  post col, post label, post colour, post marker, subtitle_sampling, subtitle_scatter)
        (0, "zne_mitiq", "folding_s", "Circuit folding (sampling proxy)", "#bae6fd", "#0891b2",
         "extrapolation_s", "Extrapolation", "#7c3aed", "o",
         "ZNE (Mitiq): Circuit Folding Time per Circuit\n(scales with gate count; purely classical)",
         "ZNE (Mitiq): Folding & Extrapolation vs Gate Count\n(extrapolation is negligible at all scales)"),
        (1, "pec_mitiq", "sampling_s", "Circuit sampling", "#a7f3d0", "#059669",
         "estimation_s", "Estimation", "#b45309", "s",
         "PEC (Mitiq): Circuit Sampling Time per Circuit\n(dominant classical cost — thousands of seconds)",
         "PEC (Mitiq): Sampling & Estimation vs Gate Count\n(estimation is negligible — sub-millisecond everywhere)"),
    ]

    for (row, tech, samp_col, samp_lbl, samp_c, samp_dark,
         post_col, post_lbl, post_c, post_mk, title_bar, title_sc) in panels:

        if ACCESSIBLE:
            # Bars vs line/marker already tell the two axes apart; ink axes
            # avoid pinning that distinction on colour.
            samp_dark = post_c = INK

        sub = (df[(df["technique"] == tech) & df[samp_col].notna()]
               .sort_values("circuit_n_gates"))
        circuits = sub["circuit"].tolist()
        x        = np.arange(len(circuits))
        samp_t   = sub[samp_col].values.astype(float)
        post_t   = sub[post_col].fillna(0).values.astype(float)
        gates    = sub["n_gates"].values.astype(float)

        # Left: sampling time bar + post-processing on twin axis
        ax_bar = axes[row, 0]
        ax_bar.bar(x, samp_t, label=samp_lbl, **phase_bar_kw(samp_col))
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(xlabels(circuits), fontsize=8)
        ax_bar.set_ylabel(f"{samp_lbl.split(' (')[0]} time (seconds)", color=samp_dark)
        ax_bar.tick_params(axis="y", labelcolor=samp_dark)
        ax_bar.set_title(title_bar)
        ax_bar.grid(axis="y", alpha=0.3)

        ax_twin = ax_bar.twinx()
        ax_twin.plot(x, post_t * 1000, color=post_c, marker=post_mk,
                     linewidth=1.8, markersize=5, label=f"{post_lbl} (ms)")
        ax_twin.set_ylabel(f"{post_lbl} time (milliseconds)", color=post_c)
        ax_twin.tick_params(axis="y", labelcolor=post_c)

        l1, lb1 = ax_bar.get_legend_handles_labels()
        l2, lb2 = ax_twin.get_legend_handles_labels()
        ax_bar.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper left")

        # Right: sampling vs gate count scatter + post-processing on twin
        ax_sc = axes[row, 1]
        ax_sc.scatter(gates, samp_t, color=samp_c, s=70, zorder=3,
                      edgecolors=samp_dark, linewidth=1, label=f"{samp_lbl.split(' (')[0]} (s)")
        ax_sc2 = ax_sc.twinx()
        ax_sc2.scatter(gates, post_t * 1000, color=post_c, s=70, zorder=3,
                       edgecolors="white", linewidth=0.5, marker=post_mk,
                       label=f"{post_lbl} (ms)")
        for i, c in enumerate(circuits):
            ax_sc.annotate(c.replace("_", "\n"), (gates[i], samp_t[i]),
                           textcoords="offset points", xytext=(5, 3), fontsize=7)
        ax_sc.set_xscale("log")
        ax_sc.set_xlabel("Gate Count (log)")
        ax_sc.set_ylabel(f"{samp_lbl.split(' (')[0]} time (seconds)", color=samp_dark)
        ax_sc.tick_params(axis="y", labelcolor=samp_dark)
        ax_sc2.set_ylabel(f"{post_lbl} time (milliseconds)", color=post_c)
        ax_sc2.tick_params(axis="y", labelcolor=post_c)
        ax_sc.set_title(title_sc)
        ax_sc.grid(alpha=0.3, which="both")
        l3, lb3 = ax_sc.get_legend_handles_labels()
        l4, lb4 = ax_sc2.get_legend_handles_labels()
        ax_sc.legend(l3 + l4, lb3 + lb4, fontsize=8, loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    savefig("16_sampling_postprocessing_breakdown.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 17 — removed
#  PLOT 18 — removed
#
#  Were: ibm_fez vs ibm_marrakesh hardware comparisons for vqe_n4 (resource
#  usage and fidelity/ESP).  The CSV is ibm_marrakesh-only, so there is no
#  second backend to compare against.
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 19 — QPU seconds per technique: grouped bar + overhead multiplier
# ─────────────────────────────────────────────────────────────────────────────
def plot_qpu_seconds_per_technique(df):
    """
    Left: grouped bar of QPU seconds across all circuits, per technique.
    Right: overhead multiplier relative to unmitigated.
    """
    df = marrakesh(df)
    circuits = circuits_in(df)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("QPU Time per Technique (ibm_marrakesh)", fontsize=11, fontweight="bold")

    # Left: grouped bars — one group per circuit
    ax = axes[0]
    n_t = len(TECHNIQUES); w = 0.10
    x = np.arange(len(circuits))
    offsets = grouped_offsets(n_t, w)
    for i, t in enumerate(TECHNIQUES):
        vals = [value_for(df, c, t, "actual_quantum_seconds") for c in circuits]
        ax.bar(x + offsets[i], vals, width=w, label=tl(t), **bar_kw(t))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels(circuits), fontsize=8)
    ax.set_ylabel("QPU Seconds")
    ax.set_yscale("log")
    ax.set_title("QPU Seconds per Circuit × Technique\n(log scale — 3+ orders of magnitude range)")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(axis="y", alpha=0.3)

    # Right: overhead multiplier (qpu_s / unmitigated qpu_s) for each technique
    ax2 = axes[1]
    unmit_qpu = df[df["technique"] == "unmitigated"].groupby("circuit")["actual_quantum_seconds"].mean()
    for t in TECHNIQUES:
        if t == "unmitigated": continue
        mults, ci = [], []
        for c in circuits:
            base = unmit_qpu.get(c, np.nan)
            v = value_for(df, c, t, "actual_quantum_seconds")
            if pd.isna(base) or base == 0 or pd.isna(v): continue
            mults.append(v / base)
            ci.append(circuits.index(c))
        if mults:
            ax2.scatter(ci, mults, label=tl(t), s=55, zorder=3, **scatter_kw(t))
            ax2.plot(ci, mults, lw=1.2, alpha=0.6, **line_kw(t, marker=False))
    ax2.axhline(1.0, color="black", lw=1, ls="--", alpha=0.4, label="Unmitigated (1×)")
    ax2.set_xticks(range(len(circuits)))
    ax2.set_xticklabels(xlabels(circuits), fontsize=8)
    ax2.set_ylabel("QPU Overhead Multiplier (vs Unmitigated)")
    ax2.set_yscale("log")
    ax2.set_title("QPU Overhead Multiplier per Technique\n(PEC ≈100× unmitigated; PNA Post-heavy matches the baseline)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(axis="y", alpha=0.3, which="both")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    savefig("19_qpu_seconds_per_technique.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 20 — Hardware error rate & ESP vs fidelity (ibm_marrakesh only)
# ─────────────────────────────────────────────────────────────────────────────
def plot_hardware_error_vs_fidelity(df):
    """
    Scatter: x = CWA (circuit-weighted average gate error) / ESP (expected
    success probability), y = fidelity.  Colour = technique, size ∝ log gate count.
    """
    df = marrakesh(df)
    sub = df[df["mitigated_fidelity_clipped"].notna()].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Hardware Error Metrics vs Fidelity (ibm_marrakesh)", fontsize=11, fontweight="bold")

    for ax_i, (xcol, xlabel) in enumerate([
        ("circuit_weighted_avg_error", "Circuit-Weighted Avg Gate Error (CWA)"),
        ("expected_success_prob",      "Expected Success Probability (ESP)"),
    ]):
        ax = axes[ax_i]
        sub2 = sub[sub[xcol].notna()]
        for t in TECHNIQUES:
            seg = sub2[sub2["technique"] == t]
            if seg.empty: continue
            sz = np.clip(np.log10(seg["n_gates"].fillna(1000).astype(float) + 1) * 20, 20, 200)
            ax.scatter(seg[xcol], seg["mitigated_fidelity_clipped"],
                       label=tl(t), s=sz, alpha=0.8, zorder=3, **scatter_kw(t))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mitigated Fidelity")
        ax.set_title(f"Fidelity vs {xlabel.split(' (')[0]}\n(point size ∝ log gate count)")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.3)
        if ax_i == 1:
            ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    savefig("20_hardware_error_vs_fidelity.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 21 — Workload × technique resource heatmap + scaling
# ─────────────────────────────────────────────────────────────────────────────
def plot_workload_technique_resource_heatmap(df):
    """
    Left: heatmap of QPU seconds (log10) across circuits × techniques.
    Right: line chart of QPU seconds vs gate count, one line per technique.
    """
    df = marrakesh(df)
    circuits = circuits_in(df)

    mat = np.full((len(circuits), len(TECHNIQUES)), np.nan)
    for i, c in enumerate(circuits):
        for j, t in enumerate(TECHNIQUES):
            v = value_for(df, c, t, "actual_quantum_seconds")
            if not pd.isna(v):
                mat[i, j] = np.log10(max(v, 0.1))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Workload × Technique QPU Resource Usage (ibm_marrakesh)",
                 fontsize=11, fontweight="bold")

    # Left: heatmap
    ax = axes[0]
    im = ax.imshow(mat, cmap=CMAP_SEQUENTIAL, aspect="auto", vmin=0, vmax=np.nanmax(mat))
    ax.set_xticks(range(len(TECHNIQUES)))
    ax.set_xticklabels([tl(t) for t in TECHNIQUES], rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(circuits)))
    ax.set_yticklabels(
        [f"{c}  ({CIRCUIT_GATE_COUNTS.get(c, 0):,}g)" for c in circuits],
        fontsize=8
    )
    ax.set_title("log₁₀(QPU Seconds)\n(white = no data)")
    plt.colorbar(im, ax=ax, label="log₁₀(QPU s)", shrink=0.85)
    for i in range(len(circuits)):
        for j in range(len(TECHNIQUES)):
            v = mat[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                        fontsize=7.5, color="black" if v < 2.5 else "white")

    # Right: scaling lines (QPU s vs gate count)
    ax2 = axes[1]
    for t in TECHNIQUES:
        sub = df[(df["technique"] == t) & df["circuit_n_gates"].notna()
                 & df["actual_quantum_seconds"].notna()].copy()
        sub = sub.groupby("circuit").agg(
            n_gates=("circuit_n_gates", "first"),
            qpu_s=("actual_quantum_seconds", "mean")
        ).reset_index().sort_values("n_gates")
        if sub.empty: continue
        ax2.plot(sub["n_gates"], sub["qpu_s"],
                 label=tl(t), linewidth=1.8, markersize=6, **line_kw(t))
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("Gate Count (log)")
    ax2.set_ylabel("QPU Seconds (log)")
    ax2.set_title("QPU Time Scaling with Workload Size\n(PEC sits ~2 orders of magnitude above the rest at every size)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3, which="both")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    savefig("21_workload_technique_resource_heatmap.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 22 — Shot count analysis: per technique + shots vs QPU time
# ─────────────────────────────────────────────────────────────────────────────
def plot_shots_per_technique(df):
    """
    Left: grouped bar of shot counts per circuit × technique.
    Right: scatter of shots vs QPU seconds, coloured by technique.
    """
    df = marrakesh(df)
    circuits = circuits_in(df)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Shot Count Analysis — ibm_marrakesh", fontsize=11, fontweight="bold")

    # Left: grouped bar
    ax = axes[0]
    n_t = len(TECHNIQUES); w = 0.10
    x = np.arange(len(circuits))
    offsets = grouped_offsets(n_t, w)
    for i, t in enumerate(TECHNIQUES):
        vals = [value_for(df, c, t, "num_shots") for c in circuits]
        ax.bar(x + offsets[i], vals, width=w, label=tl(t), **bar_kw(t))
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels(circuits), fontsize=8)
    ax.set_ylabel("Number of Shots")
    ax.set_yscale("log")
    ax.set_title("Shot Count per Circuit × Technique\n(PEC Mitiq always hits the 409 600 cap)")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(axis="y", alpha=0.3)

    # Right: scatter shots vs QPU seconds
    ax2 = axes[1]
    sub = df[df["num_shots"].notna() & df["actual_quantum_seconds"].notna()]
    for t in TECHNIQUES:
        seg = sub[sub["technique"] == t]
        if seg.empty: continue
        ax2.scatter(seg["num_shots"].astype(float), seg["actual_quantum_seconds"],
                    label=tl(t), s=55, alpha=0.85, zorder=3, **scatter_kw(t))
    ax2.set_xlabel("Number of Shots")
    ax2.set_ylabel("QPU Seconds")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_title("Shots vs QPU Time\n(linear within a technique — slope varies between them)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3, which="both")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    savefig("22_shots_per_technique.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 23 — removed
#
#  Was: QPU + classical time for ZNE/PEC on ibm_fez vs ibm_marrakesh (vqe_n4).
#  Needs a second backend, which the CSV does not contain.  Plot 03 covers the
#  QPU-vs-classical split for the marrakesh runs.
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 24 — removed
#
#  Was: perf/PCM host counters per phase for ZNE and PEC Mitiq on ibm_fez,
#  vqe_n4.  Those runs are superseded by the phase-resolved profiler dataset
#  (data/qem_paper_data/qem_profiler_summary.csv); plots 33 and 34 replace it.
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 25 — ZNE Mitiq vs ZNE Qiskit vs Unmitigated: fidelity & quantum cost
# ─────────────────────────────────────────────────────────────────────────────
def plot_zne_comparison(df):
    """
    Left panel  — fidelity per workload: which ZNE variant produces better
                  output quality per circuit.
    Right panel — QPU time cost per workload.  Log scale, because QPU time
                  spans multiple orders of magnitude.
    """
    df = marrakesh(df)
    techs = ["unmitigated", "zne_ibm", "zne_mitiq"]

    fid   = {t: df[df["technique"] == t].groupby("circuit")["mitigated_fidelity_clipped"].mean()
             for t in techs}
    qtime = {t: df[df["technique"] == t].groupby("circuit")["actual_quantum_seconds"].mean()
             for t in techs}

    fid_circuits = sorted(
        fid["zne_ibm"].index.intersection(fid["zne_mitiq"].index).intersection(fid["unmitigated"].index),
        key=lambda c: CIRCUIT_GATE_COUNTS.get(c, 0),
    )
    qtime_circuits = sorted(
        qtime["zne_ibm"].index.intersection(qtime["zne_mitiq"].index),
        key=lambda c: CIRCUIT_GATE_COUNTS.get(c, 0),
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("ZNE (Qiskit) vs ZNE (Mitiq) vs Unmitigated — Fidelity & Quantum Cost",
                 fontsize=12, fontweight="bold")

    # ── Left: fidelity grouped bar ────────────────────────────────────────────
    ax = axes[0]
    w = 0.25
    x = np.arange(len(fid_circuits))
    offsets = grouped_offsets(len(techs), w)
    for i, t in enumerate(techs):
        vals = [float(fid[t].get(c, np.nan)) for c in fid_circuits]
        ax.bar(x + offsets[i], vals, width=w, label=tl(t), **bar_kw(t))

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels(fid_circuits), fontsize=8)
    ax.set_ylabel("Fidelity")
    ax.set_ylim(0, 1.15)
    ax.set_title("Fidelity per Workload")
    ax.axhline(1.0, color="black", lw=0.8, ls="--", alpha=0.3)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # ── Right: quantum time grouped bar (log scale) ───────────────────────────
    ax2 = axes[1]
    qtime_techs = [t for t in techs if not qtime[t].empty]
    offsets2 = grouped_offsets(len(qtime_techs), w)
    x2 = np.arange(len(qtime_circuits))
    for i, t in enumerate(qtime_techs):
        vals = [float(qtime[t].get(c, np.nan)) for c in qtime_circuits]
        bar_vals = [v if (v == v and v > 0) else np.nan for v in vals]
        ax2.bar(x2 + offsets2[i], bar_vals, width=w, label=tl(t), **bar_kw(t))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(xlabels(qtime_circuits), fontsize=8)
    ax2.set_ylabel("QPU Time Cost, seconds (log scale)")
    ax2.set_yscale("log")
    ax2.set_title("Quantum Time (Cost) per Workload")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3, which="both")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    savefig("25_zne_comparison_fidelity_and_cost.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 26 — Shots per unit QPU time: all techniques × all circuits
# ─────────────────────────────────────────────────────────────────────────────
def plot_shots_per_unit_time(df):
    """
    Grouped bar chart of shot throughput (shots / QPU second) for every
    circuit × technique combination.  Rows where either field is missing or QPU
    time ≤ 0 are skipped so the ratio is always valid.  Log y-axis, because
    throughput varies by several orders of magnitude across techniques.
    """
    df = marrakesh(df).copy()
    circuits = circuits_in(df)

    mask = (df["actual_quantum_seconds"].notna() & (df["actual_quantum_seconds"] > 0)
            & df["num_shots"].notna())
    df["shots_per_qpu_s"] = np.nan
    df.loc[mask, "shots_per_qpu_s"] = (df.loc[mask, "num_shots"].astype(float)
                                       / df.loc[mask, "actual_quantum_seconds"])

    fig, ax = plt.subplots(figsize=(16, 6))
    fig.suptitle("Shot Throughput per Workload & Technique  (shots / QPU second, ibm_marrakesh)",
                 fontsize=12, fontweight="bold")

    n_t = len(TECHNIQUES); w = 0.10
    x = np.arange(len(circuits))
    offsets = grouped_offsets(n_t, w)

    for i, t in enumerate(TECHNIQUES):
        vals = [value_for(df, c, t, "shots_per_qpu_s") for c in circuits]
        ax.bar(x + offsets[i], vals, width=w, label=tl(t), **bar_kw(t))

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels(circuits), fontsize=8)
    ax.set_ylabel("Shots / QPU Second (log scale)")
    ax.set_yscale("log")
    ax.set_title("Higher = more shots executed per second of QPU time\n"
                 "(TREX Qiskit and ZNE Qiskit get the fewest shots per QPU second; PEC Mitiq matches "
                 "unmitigated throughput but needs 100× the shots)")
    ax.legend(fontsize=9, ncol=4)
    ax.grid(axis="y", alpha=0.3, which="both")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    savefig("26_shots_per_unit_qpu_time.pdf")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 27 — QPU overhead multiplier per technique (paper: Finding 2, cost half)
# ─────────────────────────────────────────────────────────────────────────────
def plot_qpu_overhead_multiplier(df):
    """
    QPU seconds of each technique as a multiple of the unmitigated run on the
    same circuit, one line per technique.

    Normalising against the unmitigated run is what makes the implementation
    comparison legible: absolute QPU seconds are dominated by how big the
    circuit is, the multiplier is not, so each technique turns into a flat band
    and the vertical distance between the two members of a pair is the price of
    picking one implementation over the other.

    Single column: 3.334in wide, >= 10pt on every glyph, saved uncropped.
    """
    df = marrakesh(df)
    circuits = circuits_in(df)
    x = np.arange(len(circuits))
    base = (df[df["technique"] == "unmitigated"]
            .groupby("circuit")["actual_quantum_seconds"].mean())

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(PAPER_COL_WIDTH_IN, 2.05))
        fig.subplots_adjust(left=0.165, right=0.975, top=0.980, bottom=0.335)

        # x is the transpiled gate count, not the circuit index: the circuits
        # were already in gate-count order, so a numeric axis loses nothing and
        # replaces ten rotated names with three ticks.  It also puts the "rises
        # with gate count" claim on an axis the reader can check.
        for t in TECHNIQUES:
            if t == "unmitigated":
                continue
            xs, ys = [], []
            for c in circuits:
                b, v = base.get(c, np.nan), value_for(df, c, t, "actual_quantum_seconds")
                if pd.isna(b) or b == 0 or pd.isna(v):
                    continue
                xs.append(CIRCUIT_GATE_COUNTS[c]); ys.append(v / b)
            if xs:
                ax.plot(xs, ys, label=ts(t), lw=1.2, ms=3.6, **line_kw(t))

        ax.axhline(1.0, color=INK, lw=1.0, ls=(0, (1, 1.5)), zorder=1)
        # PNA post-heavy sits exactly on this line, which is the point of it.
        ax.text(0.995, 0.015, "unmitigated", transform=ax.transAxes,
                ha="right", va="bottom", color=INK)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.40, 330)
        ax.set_yticks([1, 10, 100])
        ax.set_yticklabels([r"1$\times$", r"10$\times$", r"100$\times$"])
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylabel("QPU cost vs unmitigated", labelpad=2)
        ax.set_xlabel("Transpiled gate count", labelpad=1)
        ax.grid(axis="y", color=GRIDLINE, lw=0.5, which="major")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        # Centred on the figure, not the axes, so the legend can use the left
        # margin too; at these label widths four columns only fit that way.
        fig.legend(ncol=4, frameon=False, loc="lower center",
                   bbox_to_anchor=(0.5, 0.005), bbox_transform=fig.transFigure,
                   handlelength=1.0, columnspacing=0.4, handletextpad=0.15,
                   labelspacing=0.2, borderpad=0.1)
        savefig("27_qpu_overhead_multiplier.pdf", tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 28 — PNA truncation sweep: fidelity and QPU cost (paper: Finding 2)
# ─────────────────────────────────────────────────────────────────────────────
def load_pna_config() -> pd.DataFrame:
    """
    The PNA configuration sweep, ordered most to least expensive.

    Its own CSV, and its own technique spellings ("PNA pre-heavy" rather than
    "PNA (Pre-heavy)"), so it is loaded here instead of through TECHNIQUE_MAP.
    """
    d = pd.read_csv(PNA_CONFIG_CSV).rename(columns={
        "Fidelity": "fidelity", "QPU time cost (s)": "qpu_s",
        "Truncation Param": "truncation", "Circuit": "circuit"})
    d["technique"] = np.where(d["Technique"].str.contains("ost"), "pna_post", "pna_pre")
    # Placement on one line, truncation on the next: stacking them keeps the
    # label column about 0.22in wide, which this wrapped figure cannot spare
    # horizontally but has room for vertically.
    def _label(tech, tr):
        if tech != "pna_pre":
            return "post"
        n = int(float(tr))
        return f"pre\n{n // 1000}k" if n >= 1000 else f"pre\n{n}"

    d["label"] = [_label(t, tr) for t, tr
                  in zip(d["technique"], d["truncation"].replace("N/A", np.nan))]
    return d.sort_values("qpu_s", ascending=False).reset_index(drop=True)


def plot_pna_config_tradeoff():
    """
    One technique, one circuit, one knob: PNA pre-heavy on ising_n10 with its
    truncation set to 10,000 and to 500, plus post-heavy on the same circuit.

    Fidelity is filled bars on the bottom axis and QPU time open bars on the
    top one, the latter on a log scale.
    Laid out horizontally and in two bands per configuration: this figure is
    wrapped into a text column, so it is tall and narrow, which is the shape a
    horizontal bar chart wants and a vertical one does not.  Stacking the two
    series in their own bands also stops the points landing inside the bars,
    where they read as part of the bar rather than as a second quantity.

    The two axes share no scale, so every value is printed and where a bar
    ends relative to a point means nothing.
    """
    d = load_pna_config()
    y = np.arange(len(d))
    BAR, DOT = -0.17, 0.17            # the two bands inside each row

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(1.76, 1.78))
        fig.subplots_adjust(left=0.178, right=0.960, top=0.800, bottom=0.215)
        ax2 = ax.twiny()

        for yi, (v, t) in enumerate(zip(d["fidelity"].values, d["technique"])):
            ax.barh(yi + BAR, v, height=0.32, zorder=3, **bar_kw(t))
            ax.annotate(f"{v:.2f}", (v, yi + BAR), xytext=(3, 0), va="center",
                        textcoords="offset points", color=INK, zorder=6)

        # QPU time is a second bar, open rather than filled, on a log axis.
        # Log keeps all three runs visible across a 162x spread, at the cost
        # of bar length no longer being proportional to value: the bars are
        # positional markers with a tail to the axis, and the printed seconds
        # are what the reader should compare.
        cost = d["qpu_s"].values.astype(float)
        for yi, v in zip(y, cost):
            ax2.barh(yi + DOT, v, height=0.32, zorder=3, color="white",
                     edgecolor=INK, linewidth=0.8)
            ax2.annotate(f"{v:.0f}s", (v, yi + DOT), xytext=(3, 0), va="center",
                         textcoords="offset points", color=INK, zorder=6)

        # Each row draws fidelity above and QPU time below, so the fidelity
        # axis goes on top and the QPU axis on the bottom: axis order then
        # matches bar order instead of crossing it.
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")
        ax2.xaxis.set_ticks_position("bottom")
        ax2.xaxis.set_label_position("bottom")

        ax.set_xlim(0, 1.34)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xticklabels(["0", ".5", "1"])
        ax.set_xlabel("Fidelity (filled bars)", labelpad=1)
        ax.set_ylim(len(d) - 0.5, -0.5)
        ax.set_yticks(y)
        # linespacing is baseline-to-baseline in multiples of the font size,
        # so the *visible* gap is roughly (8L - 7.6)pt: L=1.5 gave ~4.4pt and
        # L=1.2 halves that to ~2.2pt.
        ax.set_yticklabels(d["label"], linespacing=1.2)
        ax.grid(axis="x", color=GRIDLINE, lw=0.5, zorder=0)
        ax.set_axisbelow(True)

        ax2.set_xscale("log")
        ax2.set_xlim(1.0, 3.2e3)
        ax2.set_xticks([1, 10, 100, 1000])
        ax2.set_xticklabels(["1", "10", "100", "1k"])
        ax2.xaxis.set_minor_locator(mticker.NullLocator())
        ax2.set_xlabel("QPU time, s (open, log)", labelpad=2)
        # The technique name heads the row-label column: placed just below the
        # top spine and above "pre, 10k", so it reads as belonging to the
        # vertical axis rather than to the top axis tick row.  Every row is
        # PNA, so naming it once there beats repeating it in each tick label.
        ax.text(-0.115, 1.015, "PNA", transform=ax.transAxes, ha="center",
                va="center", color=INK)
        ax2.set_ylim(len(d) - 0.5, -0.5)
        for a_ in (ax, ax2):
            a_.spines["right"].set_visible(False)
        savefig("28_pna_config_fidelity_and_cost.pdf", tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 29 — Good vs bad qubit layout, per technique (paper: Finding 3)
# ─────────────────────────────────────────────────────────────────────────────
def load_qubit_selection() -> pd.DataFrame:
    """
    The good-layout / bad-layout contrast, one row per (technique, layout).

    The cost column is not the same resource for every technique, which is the
    point of the figure rather than an inconsistency: ZNE and PEC pay in QPU
    seconds, PNA pays in classical propagation seconds and spends no extra
    quantum time at all.  Both are carried, and `cost_kind` records which one a
    row used so a caller cannot silently average them.
    """
    d = pd.read_csv(QUBIT_SEL_CSV).rename(columns={
        "Circuit": "circuit", "Fidelity": "fidelity",
        "QPU time cost (s)": "qpu_s", "Propagation (s)": "propagation_s",
        "Qubit Selection": "layout", "ESP": "esp"})
    d["technique"] = d["Technique"].map(TECHNIQUE_MAP)
    unknown = d[d["technique"].isna()]["Technique"].unique()
    if len(unknown):
        raise ValueError(f"Unrecognised technique(s) in {QUBIT_SEL_CSV}: {list(unknown)}")
    d["cost_s"] = d["qpu_s"].fillna(d["propagation_s"])
    d["cost_kind"] = np.where(d["qpu_s"].notna(), "QPU", "classical")
    return d


def qubit_selection_esp_ratio(d: pd.DataFrame, tol: float = 0.01):
    """
    How much worse the bad layout is, as good ESP / bad ESP.

    Returns the single shared ratio when every circuit in the contrast degraded
    by the same factor, and None otherwise.  The two circuits were deliberately
    given equally bad layouts, and that is what lets a figure state one number
    and what lets ZNE/PEC on one circuit be compared with PNA on another; if a
    later export breaks the equality, the claim is no longer true and the
    caller drops it rather than quoting an average.
    """
    ratios = []
    for _, g in d.groupby("circuit"):
        good = g[g["layout"] == "Good"]["esp"]
        bad  = g[g["layout"] == "Bad"]["esp"]
        if good.empty or bad.empty or pd.isna(good.iloc[0]) or pd.isna(bad.iloc[0]):
            return None
        ratios.append(good.iloc[0] / bad.iloc[0])
    if not ratios or (max(ratios) - min(ratios)) > tol:
        return None
    return float(np.mean(ratios))


def plot_qubit_selection(techniques=("zne_ibm", "pec_ibm", "pna_pre", "pna_post")):
    """
    What a bad qubit layout costs each technique, in fidelity and in compute.

    Layout quality is faceted, not encoded: the two fidelity panels are
    titled "good layout" and "bad layout" and hold the same four bars, so the
    contrast is read off the panel a bar is in rather than off its fill.  That
    leaves colour and hatch free to mean what they mean everywhere else in the
    paper, which is the technique, via bar_kw and the accessible markers.

    The cost panel plots a ratio rather than seconds so ZNE and PEC, which pay
    in QPU time, sit on the same axis as PNA, which pays in classical
    propagation time.  Absolute seconds belong in the caption; two different
    resources on one seconds axis would not mean anything.
    """
    d = load_qubit_selection()
    rows = [t for t in techniques if t in set(d["technique"])]
    y = np.arange(len(rows))

    def cell(t, layout, col):
        r = d[(d["technique"] == t) & (d["layout"] == layout)]
        return float(r[col].iloc[0]) if len(r) else np.nan

    with plt.rc_context(PAPER_RC):
        # One row of three panels sharing a single column of technique labels.
        # The previous two-row layout printed those labels twice, which was the
        # largest block of white space in the figure.
        fig = plt.figure(figsize=(PAPER_COL_WIDTH_IN, 1.74))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.22], wspace=0.14)
        ax_good = fig.add_subplot(gs[0, 0])
        ax_bad  = fig.add_subplot(gs[0, 1], sharey=ax_good)
        ax_cost = fig.add_subplot(gs[0, 2], sharey=ax_good)
        fig.subplots_adjust(left=0.218, right=0.975, top=0.800, bottom=0.220)

        # Titles name the layouts by what actually distinguishes them, their
        # ESP, rather than by a verdict.  Two lines because a panel is 0.72in
        # wide and "higher-ESP layout" sets 0.82in on one.
        TITLE = {"Good": "higher-ESP\nlayout", "Bad": "lower-ESP\nlayout"}
        for ax, layout in ((ax_good, "Good"), (ax_bad, "Bad")):
            for yi, t in enumerate(rows):
                v = cell(t, layout, "fidelity")
                ax.barh(yi, v, height=0.68, zorder=3, **bar_kw(t))
                ax.annotate(f"{v:.2f}", (v, yi), xytext=(2, 0), va="center",
                            textcoords="offset points", color=INK)
            ax.set_title(TITLE[layout], pad=2, linespacing=1.0)
            ax.set_xlim(0, 1.52)
            ax.set_xticks([0, 1.0])
            ax.set_xticklabels(["0", "1"])
            ax.grid(axis="x", color=GRIDLINE, lw=0.5, zorder=0)
        ax_good.set_xlabel("Fidelity", labelpad=1)
        ax_bad.set_xlabel("Fidelity", labelpad=1)

        for yi, t in enumerate(rows):
            m = cell(t, "Bad", "cost_s") / cell(t, "Good", "cost_s")
            ax_cost.plot([1.0, m], [yi, yi], color=GRIDLINE, lw=0.8, zorder=2)
            ax_cost.plot(m, yi, ms=5, ls="none", zorder=3, **scatter_kw_line(t))
            lab = f"{m:.2f}" if m < 1.1 else f"{m:.1f}"
            ax_cost.annotate(lab + r"$\times$", (m, yi), xytext=(4, 0),
                             va="center", textcoords="offset points", color=INK)
        ax_cost.axvline(1.0, color=INK, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
        ax_cost.set_title("cost, lower vs\nhigher ESP", pad=2, linespacing=1.0)
        ax_cost.set_xlim(0.3, 7.4)
        ax_cost.set_xticks([1, 3])
        ax_cost.set_xticklabels([r"1$\times$", r"3$\times$"])
        ax_cost.set_xlabel("Compute cost", labelpad=1)
        ax_cost.grid(axis="x", color=GRIDLINE, lw=0.5, zorder=0)

        for a_ in (ax_good, ax_bad, ax_cost):
            a_.set_ylim(len(rows) - 0.5, -0.5)
            a_.set_axisbelow(True)
            for side in ("top", "right"):
                a_.spines[side].set_visible(False)
        for a_ in (ax_bad, ax_cost):
            plt.setp(a_.get_yticklabels(), visible=False)
        ax_good.set_yticks(y)
        ax_good.set_yticklabels([ts(t) for t in rows])
        savefig("29_qubit_selection.pdf", tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 30 — Classical share of a run (paper: Findings 5 and 6)
# ─────────────────────────────────────────────────────────────────────────────
def classical_share(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per (technique, circuit): classical seconds, QPU seconds, and the classical
    share of the two together.

    Only the phases a technique actually instruments count, which is exactly
    PHASE_SPECS.  "Executions (s)" is excluded because it is wall clock for the
    execution stage and carries IBM queue wait, so it would make a job look
    classical in proportion to how busy the queue was.  ZNE (Qiskit) and PEC (Qiskit)
    run inside the Qiskit Runtime primitives, which expose no phase timings, so
    they cannot appear; PNA can, because qiskit-addon-pna is open source and
    instrumented even though it is also IBM code.
    """
    rows = []
    for t, phases in PHASE_SPECS.items():
        cols = [c for c, _ in phases if c != QPU_PHASE]
        for _, r in df[df["technique"] == t].iterrows():
            q = r[QPU_PHASE]
            c = float(np.nansum([r[col] for col in cols]))
            if not np.isfinite(q) or (q + c) <= 0:
                continue
            rows.append(dict(technique=t, circuit=r["circuit"],
                             n_gates=r["circuit_n_gates"], classical_s=c,
                             quantum_s=q, share=100.0 * c / (c + q)))
    return pd.DataFrame(rows).sort_values(["technique", "n_gates"])


def plot_classical_share(df):
    """
    How much of a mitigation run is classical, against the two variables that
    might be thought to determine it.

    Top: against circuit size.  If the split were a property of the technique
    each series would be flat; instead every one of them climbs, and three of
    the four wander, so the share cannot be tabulated per technique nor read
    off a gate count.

    Bottom: against the QPU overhead the same run paid.  If the two costs were
    the same cost seen twice, the series would fall on a line; instead PNA
    post-heavy sits at 1x QPU while nearly all classical, and ZNE sits at
    ~16x QPU while nearly all quantum, which is the claim that the quantum and
    classical axes are independent.

    One y axis serves both panels, which is why these are one figure and not
    the four per-technique breakdowns they replace.
    """
    d = classical_share(marrakesh(df))
    techs = [t for t in TECHNIQUES if t in set(d["technique"])]

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, 1, figsize=(PAPER_COL_WIDTH_IN, 3.60))
        fig.subplots_adjust(left=0.185, right=0.985, top=0.955, bottom=0.185,
                            hspace=0.75)

        base = (marrakesh(df)[marrakesh(df)["technique"] == "unmitigated"]
                .set_index("circuit")["actual_quantum_seconds"])

        for t in techs:
            g = d[d["technique"] == t]
            axes[0].plot(g["n_gates"], g["share"], lw=1.3, ms=4.5, **line_kw(t))
            axes[1].plot(g["quantum_s"], g["classical_s"], ls="none", ms=5,
                         label=ts(t).replace(" (Mitiq)", "").replace("(", "").replace(")", ""),
                         **scatter_kw_line(t))

        axes[0].set_xscale("log")
        axes[0].set_xlabel("Transpiled gate count", labelpad=1)
        axes[0].set_ylim(-4, 104)
        axes[0].set_yticks([0, 50, 100])
        axes[0].set_ylabel("Classical share (%)", labelpad=2)

        # Absolute seconds rather than the share again: the share alone says PNA
        # post-heavy (99.7%) is more classical than PEC (98.2%), when PEC in fact
        # does 16x more classical work.  On log-log axes the distance above the
        # y=x line is the share, so nothing is lost by showing magnitude too.
        lim = (2, 900)
        axes[1].plot(lim, lim, color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
        # Below the line, at the right edge: the only corner the data leaves free.
        axes[1].annotate("equal cost", (lim[1], lim[1]), xytext=(-3, -5),
                         textcoords="offset points", ha="right", va="top",
                         color=MUTED)
        axes[1].set_xscale("log"); axes[1].set_yscale("log")
        axes[1].set_xlim(*lim); axes[1].set_ylim(0.2, 6e4)
        axes[1].set_xlabel("QPU time (s)", labelpad=1)
        axes[1].set_ylabel("Classical time (s)", labelpad=2)
        for ax in (axes[1].xaxis, axes[1].yaxis):
            ax.set_minor_formatter(mticker.NullFormatter())

        for ax, tag in zip(axes, ("(a)", "(b)")):
            ax.grid(color=GRIDLINE, lw=0.5)
            ax.set_axisbelow(True)
            ax.set_title(tag, loc="left", pad=2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)


        fig.legend(ncol=4, frameon=False, loc="lower center",
                   bbox_to_anchor=(0.55, -0.025), handlelength=1.2,
                   columnspacing=0.9, handletextpad=0.3)
        savefig("30_classical_share.pdf", tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 31 — Which circuit property predicts quality (paper: Finding 8)
# ─────────────────────────────────────────────────────────────────────────────
def plot_predictor_contrast(df):
    """
    Fidelity against the two circuit properties a scheduler could admit on:
    the transpiled gate count and the transpiled qubit count.

    The two panels are the same measurements plotted twice, so the only thing
    that differs between them is the x variable and the comparison is therefore
    a comparison of predictors rather than of datasets.  Against gate count the
    points fall into a decaying band; against qubit count they do not, because
    on heavy-hex hardware width has already been spent as gates by the time the
    circuit is transpiled.

    Spearman rho is annotated rather than left to the prose: the claim is that
    one panel is ordered and the other is not, and rank correlation is what
    that means.  Spearman and not Pearson because neither relationship is
    claimed to be linear and gate count spans three decades.

    Text width, side by side, so both panels share a y axis and a single
    legend row, and every label stays at 10pt.
    """
    d = marrakesh(df).dropna(subset=["mitigated_fidelity_clipped"])
    techs = [t for t in TECHNIQUES if t in set(d["technique"])]

    def rho(xcol):
        """Spearman rho over every (circuit, technique) point, as (rho, p)."""
        x = d[xcol].astype(float).to_numpy()
        y = d["mitigated_fidelity_clipped"].astype(float).to_numpy()
        try:
            from scipy.stats import spearmanr
            r = spearmanr(x, y)
            return float(r.statistic), float(r.pvalue)
        except ImportError:
            rx = pd.Series(x).rank().to_numpy()
            ry = pd.Series(y).rank().to_numpy()
            return float(np.corrcoef(rx, ry)[0, 1]), float("nan")

    def rho_label(r, p):
        if not np.isfinite(p):
            return rf"$\rho={r:+.2f}$"
        if p < 1e-3:
            return rf"$\rho={r:+.2f}$, $p<10^{{{int(np.floor(np.log10(p)))}}}$"
        return rf"$\rho={r:+.2f}$, $p={p:.2f}$"

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(PAPER_WIDTH_IN, 2.60))
        fig.subplots_adjust(left=0.095, right=0.975, top=0.935, bottom=0.315,
                            wspace=0.175)

        for t in techs:
            g = (d[d["technique"] == t]
                 .groupby("circuit")
                 .agg(gates=("circuit_n_gates", "first"),
                      qubits=("n_qubits", "first"),
                      fid=("mitigated_fidelity_clipped", "mean")))
            axes[0].plot(g["gates"], g["fid"], ls="none", ms=5.5,
                         label=ts(t), **scatter_kw_line(t))
            axes[1].plot(g["qubits"], g["fid"], ls="none", ms=5.5,
                         **scatter_kw_line(t))

        rg, pg = rho("circuit_n_gates")
        rq, pq = rho("n_qubits")

        axes[0].set_xscale("log")
        axes[0].set_xlim(300, 2.6e5)
        axes[0].set_xticks([1e3, 1e4, 1e5])
        axes[0].set_xticklabels(["1k", "10k", "100k"])
        axes[0].xaxis.set_minor_formatter(mticker.NullFormatter())
        axes[0].set_xlabel("Transpiled gate count", labelpad=1)

        # 125 is left unlabelled: the tick sits at the canvas edge and its
        # label would be clipped when the figure is placed at \textwidth.
        axes[1].set_xlim(-6, 126)
        axes[1].set_xticks([0, 25, 50, 75, 100])
        axes[1].set_xlabel("Transpiled qubit count", labelpad=1)

        for ax, tag, lab in ((axes[0], "(a)", rho_label(rg, pg)),
                             (axes[1], "(b)", rho_label(rq, pq))):
            ax.set_ylim(-0.06, 1.12)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(["0", "", "0.5", "", "1"])
            ax.set_ylabel("Fidelity", labelpad=2)
            ax.grid(color=GRIDLINE, lw=0.5)
            ax.set_axisbelow(True)
            ax.set_title(tag, loc="left", pad=2)
            # Upper right of each panel: empty in (a) because fidelity decays
            # with gate count, and empty in (b) because the widest circuits are
            # not the best ones either.
            ax.annotate(lab, (0.985, 0.95), xycoords="axes fraction",
                        ha="right", va="top", color=MUTED)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

        # Eight entries no longer fit on one row at these label lengths.
        fig.legend(ncol=4, frameon=False, loc="lower center",
                   bbox_to_anchor=(0.50, -0.030), handlelength=1.0,
                   columnspacing=1.2, handletextpad=0.25)
        savefig("31_predictor_contrast.pdf", tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 32 — PEC (Mitiq): how long the noise model is asked to stay valid
#            (paper: Finding 9)
# ─────────────────────────────────────────────────────────────────────────────
def plot_pec_model_validity(df):
    """
    For every PEC (Mitiq) run: the three intervals that sit between learning a
    noise model and using it, against the fidelity the run returned.

    Noise-model learning scales with how much of the chip the circuit occupies,
    sampling with how many gates it has, and the queue wait with whatever else
    was on the device.  Each is an independent way for the same snapshot to go
    stale, which is why they are drawn as three bars rather than one total: a
    run can be killed by any one of them.

    Grouped rather than stacked, on a log axis, because the three span three
    decades (8s of learning against 21,474s of sampling) and a stacked linear
    bar would render the learning segment invisible on exactly the circuits
    where it matters most.  The sum is drawn as a separate marker instead:
    the intervals are consecutive, so it is the age of the calibration
    snapshot when the circuits finally execute, and it is the quantity the
    outcome tracks.  Every run whose snapshot aged past about an hour returned
    0.00, and one that aged only 51 minutes did too, so the total bounds the
    failures without cleanly separating them.

    The returned fidelity is printed at the right, bold where the run produced
    a usable result, so the reader can see which side of the pipeline each
    failure sits on without cross-referencing the heatmap.
    """
    d = marrakesh(df)
    d = d[d["technique"] == "pec_mitiq"].set_index("circuit")
    circuits = [c for c in CIRCUIT_ORDER if c in d.index]
    circuits = [c for c in circuits if pd.notna(d.loc[c, "sampling_s"])]

    # Queue wait is the executions phase minus the metered QPU time: the
    # executions column is wall clock for that stage and carries the wait.
    series = [
        ("noise_model_gen_s", "Noise-model learning",
         lambda r: r["noise_model_gen_s"]),
        ("sampling_s", "Circuit sampling",
         lambda r: r["sampling_s"]),
        ("wait", "Queue wait",
         lambda r: r["executions_s"] - r["actual_quantum_seconds"]),
    ]
    WAIT_COLOUR, WAIT_HATCH = "#cbd5e1", "//"

    y = np.arange(len(circuits))
    h = 0.26

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(PAPER_COL_WIDTH_IN, 4.30))
        fig.subplots_adjust(left=0.375, right=0.845, top=0.940, bottom=0.250)

        for k, (col, label, get) in enumerate(series):
            vals = [get(d.loc[c]) for c in circuits]
            off = (k - 1) * h   # learning, sampling, wait read top-down
            colour = WAIT_COLOUR if col == "wait" else PHASE_COLOURS[col]
            hatch = WAIT_HATCH if col == "wait" else PHASE_HATCHES[col]
            kw = (dict(color=colour, edgecolor=INK, linewidth=0.6, hatch=hatch)
                  if ACCESSIBLE else dict(color=colour, edgecolor=INK, linewidth=0.5))
            ax.barh(y + off, vals, height=h, label=label, zorder=3, **kw)

        # The three intervals are consecutive, so their sum is how old the
        # calibration snapshot is by the time the circuits reach the device.
        # That total is what the outcome tracks, and grouped bars hide it, so
        # mark it explicitly rather than leaving the reader to add three
        # logarithmic bar lengths in their head.
        totals = [sum(get(d.loc[c]) for _, _, get in series) for c in circuits]
        ax.plot(totals, y, ls="none", marker="D", ms=4.5, zorder=5,
                markerfacecolor=INK, markeredgecolor="white", markeredgewidth=0.7,
                label="Total: snapshot age at execution")

        ax.set_xscale("log")
        ax.set_xlim(4, 6e4)
        ax.set_xticks([10, 100, 1000, 10000])
        ax.set_xticklabels(["10s", "100s", "1000s", r"10$^4$s"])
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel("Measured elapsed time", labelpad=1)

        ax.set_yticks(y)
        ax.set_yticklabels([f"{c}  ({int(d.loc[c, 'n_qubits'])}q)" for c in circuits])
        ax.set_ylim(len(circuits) - 0.5, -0.5)   # gate-count order, top down
        ax.tick_params(length=0, pad=2)

        # Fidelity column, just outside the axes.
        ax.text(1.015, 1.012, "fid.", transform=ax.transAxes, ha="left",
                va="bottom", color=MUTED)
        for i, c in enumerate(circuits):
            f = d.loc[c, "mitigated_fidelity_clipped"]
            ax.text(1.015, (len(circuits) - 1 - i + 0.5) / len(circuits),
                    f"{f:.2f}", transform=ax.transAxes, ha="left", va="center",
                    color=INK if f > 0 else MUTED,
                    fontweight="bold" if f > 0 else "normal")

        ax.grid(axis="x", color=GRIDLINE, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        ax.legend(ncol=1, frameon=False, loc="upper center",
                  bbox_to_anchor=(0.36, -0.095), handlelength=1.4,
                  handletextpad=0.4, labelspacing=0.22)
        savefig("32_pec_model_validity.pdf", tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  Phase-resolved host profiling  (paper: Findings 7 and 12)
#
#  Source: data/qem_paper_data/qem_profiler_summary.csv — one row per
#  (circuit, technique, phase) for two circuits x four instrumented techniques
#  on ibm_marrakesh.  See PROFILING.md beside it for provenance and caveats.
#
#  Two caveats the plots below are built around:
#
#   1. The sampler runs at 1 Hz, so a phase shorter than ~2s has no counter
#      data at all.  Rows are filtered on Samples / Sample Coverage rather
#      than plotted as if their one sample meant something.
#   2. IPC, cache and DRAM counters are host-wide (perf -a, PCM uncore); the
#      CPU and RAM columns are process-scoped.  The runs had the machine to
#      themselves, so the host-wide numbers are the workload plus an idle
#      baseline, but they are only safe to read as differences between phases
#      of the same run.  Both plots do exactly that.
# ─────────────────────────────────────────────────────────────────────────────

PROFILER_CSV = os.path.join(DATA_DIR, "qem_profiler_summary.csv")

# The profiling host: dual-socket, 96 physical cores, 192 hardware threads.
# Quoted in the paper's methodology and drawn as the capacity reference in
# plot 34.
HOST_CORES   = 96
HOST_THREADS = 192

# A phase needs at least this many 1 Hz samples, covering at least this much
# of its window, before its counters mean anything.  Both thresholds have to
# hold: a 0.8s phase can report 8% coverage from a single sample.
MIN_PHASE_SAMPLES  = 3
MIN_PHASE_COVERAGE = 80.0

# Bytes of DRAM traffic per retired instruction above which a phase is moving
# memory rather than computing.  The observed values straddle this by an order
# of magnitude in both directions — the largest non-streaming phase is 0.76 and
# the smallest streaming one 7.15 — so the exact threshold is not load-bearing.
STREAMING_B_PER_INSTR = 2.0

# Retire rate below which a phase is not doing classical work at the rate its
# compute phases do.  Same story: the compute phases sit at 2.3-8.2 G instr/s
# and the executions phases at 0.11-1.02, so the line has an order of magnitude
# of slack on each side.
COMPUTE_G_INSTR_PER_S = 2.0

# Three kinds of phase, with a light / mid / dark ramp so the stacked bars of
# plot 33(b) survive greyscale, plus a hatch each so they survive it without
# colour at all.
PHASE_KIND_STYLE = {
    "compute":   ("Mitigation compute",       "#cfe3f7", ""),
    "streaming": ("Executions, memory-heavy", "#e34948", "xx"),
    "idle":      ("Executions, low activity", "#4a4a4a", "//"),
}
PHASE_KIND_ORDER = ["compute", "streaming", "idle"]


def load_profiler_summary() -> pd.DataFrame:
    """
    Phase-level profiler rows, with the technique column mapped to the internal
    keys the rest of this script uses and two derived columns added:

      kind      — compute / streaming / idle, per the thresholds above.
      measured  — whether the row has enough 1 Hz samples to plot a counter.

    Every phase keeps its duration whether or not it was sampled, because the
    wall-time composition of plot 33(b) must add to the whole run; only the
    counter columns are gated on `measured`.
    """
    d = pd.read_csv(PROFILER_CSV)
    d["technique"] = d["Technique"].map(TECHNIQUE_MAP)
    d = d[d["technique"].notna()].copy()

    d["measured"] = (
        (d["Profiler Samples"].fillna(0) >= MIN_PHASE_SAMPLES)
        & (d["Profiler Coverage (%)"].fillna(0) >= MIN_PHASE_COVERAGE)
        & d["Bytes per Instruction"].notna()
        & d["Instruction Rate (G instr/s)"].notna()
    )

    def kind(r):
        if r["Phase"] != "Executions":
            return "compute"
        # An unsampled executions phase cannot happen: they all run for
        # seconds at least.  Guard anyway rather than mislabel one.
        if not r["measured"]:
            return "idle"
        return ("streaming" if r["Bytes per Instruction"] >= STREAMING_B_PER_INSTR
                else "idle")

    d["kind"] = d.apply(kind, axis=1)
    return d


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 33 — Phases differ in kind, and the mix differs per run (Finding 7)
# ─────────────────────────────────────────────────────────────────────────────
def plot_phase_kinds():
    """
    (a) Retire rate against DRAM bytes per retired instruction, one point per
        instrumented phase.  The two axes are what separates a phase that is
        computing from one that is only moving memory, and on this data they
        separate it completely: the phases land in three corners with nothing
        between them, so no per-job average sits on any of them.

        The encoding carries the surprise.  Filled markers are phases that do
        classical work; hollow markers are the executions phase, where the
        circuits are at the QPU and the scheduler believes the host is idle.
        The hollow markers do not cluster — they split between the
        low-activity corner and the memory-heavy one, which is the claim.
        Neither corner is a wait: the executions phase transpiles, serialises,
        submits and retrieves once per dispatched circuit, and PEC dispatches
        100 of them where ZNE dispatches 3.

    (b) The same runs as time composition, normalised to each run's phased
        time (the sum of its named phases, which the dataset also reports as
        `Run Phased Time (s)`).  If the mix were a property of the technique,
        the two bars of each pair would match; PNA pre-heavy goes from 12%
        classical on one circuit to 44% on the other, and its executions phase
        changes kind between them.
    """
    d = load_profiler_summary()
    techs = [t for t in TECHNIQUES if t in set(d["technique"])]

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(PAPER_WIDTH_IN, 3.05),
                                 gridspec_kw={"width_ratios": [1.0, 1.06]})
        fig.subplots_adjust(left=0.077, right=0.882, top=0.935, bottom=0.315,
                            wspace=0.26)

        # ── (a) retire rate vs memory intensity ──────────────────────────────
        ax = axes[0]
        m = d[d["measured"]]

        # Quadrant guides first, so no mark sits under a rule.
        ax.axvline(COMPUTE_G_INSTR_PER_S, color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
        ax.axhline(STREAMING_B_PER_INSTR, color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)

        for t in techs:
            g = m[m["technique"] == t]
            for is_exec, face in ((False, tc(t)), (True, "none")):
                sel = g[(g["Phase"] == "Executions") == is_exec]
                if sel.empty:
                    continue
                ax.plot(sel["Instruction Rate (G instr/s)"],
                        sel["Bytes per Instruction"],
                        ls="none", ms=7.5, zorder=3,
                        marker=TECHNIQUE_MARKERS[t],
                        markerfacecolor=face,
                        markeredgecolor=INK if not ACCESSIBLE and not is_exec else INK,
                        markeredgewidth=0.7 if not is_exec else 1.1)

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.07, 16); ax.set_ylim(0.011, 30)
        ax.set_xticks([0.1, 1, 10])
        ax.set_xticklabels(["0.1", "1", "10"])
        ax.set_yticks([0.01, 0.1, 1, 10])
        ax.set_yticklabels(["0.01", "0.1", "1", "10"])
        for a in (ax.xaxis, ax.yaxis):
            a.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel("Retire rate (G instr/s)", labelpad=1)
        ax.set_ylabel("DRAM bytes per instruction", labelpad=1)

        # One label per occupied corner.  The fourth corner — retiring fast and
        # streaming — is empty, which is itself worth leaving visible.
        ax.text(0.085, 22, "memory-heavy", ha="left", va="top", color=INK)
        ax.text(0.085, 0.0135, "low activity", ha="left", va="bottom", color=INK)
        ax.text(15, 0.95, "computing", ha="right", va="top", color=INK)

        # ── (b) wall-time composition per run ────────────────────────────────
        ax = axes[1]
        runs = (d.groupby(["technique", "Circuit"])
                 .apply(lambda g: pd.Series(
                     {k: g[g["kind"] == k]["Phase Duration (s)"].sum()
                      for k in PHASE_KIND_ORDER}), include_groups=False)
                 .reset_index())
        runs["total"] = runs[PHASE_KIND_ORDER].sum(axis=1)

        circuits = ["ising_n98", "vqe_uccsd_n6"]
        rows, ylab = [], []
        for i, t in enumerate(techs):
            for j, c in enumerate(circuits):
                r = runs[(runs["technique"] == t) & (runs["Circuit"] == c)]
                if r.empty:
                    continue
                rows.append((i + (j - 0.5) * 0.42, r.iloc[0], c))
            ylab.append((i, ts(t).replace(" (Mitiq)", "")))

        for y, r, c in rows:
            left = 0.0
            for k in PHASE_KIND_ORDER:
                w = 100.0 * r[k] / r["total"]
                if w <= 0:
                    continue
                label, colour, hatch = PHASE_KIND_STYLE[k]
                kw = (dict(color=colour, edgecolor=INK, linewidth=0.6, hatch=hatch)
                      if ACCESSIBLE else dict(color=colour, edgecolor=INK, linewidth=0.6))
                ax.barh(y, w, left=left, height=0.32, label=label, zorder=3, **kw)
                left += w

        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_xticklabels(["0", "50", "100"])
        ax.set_xlabel("Share of phased time (%)", labelpad=1)
        ax.set_yticks([i for i, _ in ylab])
        ax.set_yticklabels([s for _, s in ylab])
        ax.set_ylim(len(techs) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0, pad=2)

        # Circuit and wall time, just outside the axes: the bars are normalised
        # so the panel would otherwise hide that these runs differ by 400x in
        # length, and hide which bar of a pair is which circuit.
        def ks(s):
            return f"{s/1000:.1f}k" if s >= 1000 else f"{s:.0f}"
        for y, r, c in rows:
            tag = "n98" if c == "ising_n98" else "n6"
            ax.text(1.022, y, f"{tag}, {ks(r['total'])}s", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", color=MUTED)

        for a, tag in zip(axes, ("(a)", "(b)")):
            a.grid(color=GRIDLINE, lw=0.5, zorder=0)
            a.set_axisbelow(True)
            a.set_title(tag, loc="left", pad=2)
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
        axes[1].grid(axis="y", visible=False)

        # One legend for both panels: technique and fill state from (a), phase
        # kind from (b).  Drawn by hand so the two halves stay in order.
        handles = [plt.Line2D([], [], ls="none", ms=7.5, marker=TECHNIQUE_MARKERS[t],
                              markerfacecolor=tc(t), markeredgecolor=INK,
                              markeredgewidth=0.7, label=ts(t).replace(" (Mitiq)", ""))
                   for t in techs]
        handles.append(plt.Line2D([], [], ls="none", ms=7.5, marker="o",
                                  markerfacecolor="none", markeredgecolor=INK,
                                  markeredgewidth=1.1, label="executions phase"))
        for k in PHASE_KIND_ORDER:
            label, colour, hatch = PHASE_KIND_STYLE[k]
            handles.append(mpatches.Patch(facecolor=colour, edgecolor=INK, linewidth=0.6,
                                          hatch=hatch if ACCESSIBLE else None, label=label))
        fig.legend(handles=handles, ncol=4, frameon=False, loc="lower center",
                   bbox_to_anchor=(0.5, -0.028), handlelength=1.3,
                   columnspacing=1.0, handletextpad=0.4, labelspacing=0.3)
        savefig("33_phase_kinds.pdf", tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 34 — Where the headroom is (paper: Finding 12)
# ─────────────────────────────────────────────────────────────────────────────
def plot_parallel_headroom():
    """
    Cores a phase actually keeps busy, against how long it runs.

    Both mitigation libraries run their classical phases on one core, and the
    longest phases are the ones that hold it: PEC's sampling phase is six hours
    of independent per-circuit work at 1.7 active cores.  Drawing the host's
    capacity on the same axis is the whole plot — every phase in the dataset
    sits a hundredfold below it, so the slack a scheduler can sell is not the
    queue bubble, it is the 94 idle cores underneath a running job.

    Executions phases are hollow, as in plot 33, because their low core count
    means something different: they are not under-parallelised classical work,
    they are one core pulling DRAM while the circuits are at the QPU.
    """
    d = load_profiler_summary()
    d = d[d["Profiler Samples"].fillna(0) >= MIN_PHASE_SAMPLES]
    techs = [t for t in TECHNIQUES if t in set(d["technique"])]

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(PAPER_COL_WIDTH_IN, 2.85))
        fig.subplots_adjust(left=0.175, right=0.975, top=0.955, bottom=0.315)

        ax.axhspan(HOST_CORES, HOST_THREADS, color=GRIDLINE, alpha=0.75, lw=0, zorder=1)
        ax.axhline(HOST_CORES, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=2)
        ax.text(0.98, HOST_THREADS * 1.15, f"host: {HOST_CORES} cores / {HOST_THREADS} threads",
                transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=INK)

        for t in techs:
            g = d[d["technique"] == t]
            for is_exec, face in ((False, tc(t)), (True, "none")):
                sel = g[(g["Phase"] == "Executions") == is_exec]
                if sel.empty:
                    continue
                ax.plot(sel["Phase Duration (s)"], sel["Mean Active Cores (>20%)"],
                        ls="none", ms=7, zorder=3,
                        marker=TECHNIQUE_MARKERS[t],
                        markerfacecolor=face, markeredgecolor=INK,
                        markeredgewidth=0.7 if not is_exec else 1.1,
                        label=ts(t).replace(" (Mitiq)", "") if not is_exec else None)

        # The single most parallelisable phase in the dataset, called out because
        # the point is not that one core is slow but that the work was already
        # in 409,600 independent pieces.
        pec = d[(d["technique"] == "pec_mitiq") & (d["Phase"] == "Sampling")
                & (d["Circuit"] == "vqe_uccsd_n6")].iloc[0]
        ax.annotate("6.1 h of sampling,\n1.7 cores",
                    xy=(pec["Phase Duration (s)"], pec["Mean Active Cores (>20%)"]),
                    xytext=(-6, 40), textcoords="offset points",
                    ha="right", va="top", color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.7,
                                    shrinkA=0, shrinkB=3))

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(2, 1.2e5); ax.set_ylim(0.008, 700)
        ax.set_xticks([10, 1e2, 1e3, 1e4])
        ax.set_xticklabels(["10s", "100s", "1000s", r"10$^4$s"])
        ax.set_yticks([0.01, 0.1, 1, 10, 100])
        ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
        for a in (ax.xaxis, ax.yaxis):
            a.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel("Phase duration", labelpad=1)
        ax.set_ylabel("Cores kept busy", labelpad=1)

        ax.grid(color=GRIDLINE, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        handles, labels = ax.get_legend_handles_labels()
        handles.append(plt.Line2D([], [], ls="none", ms=7, marker="o",
                                  markerfacecolor="none", markeredgecolor=INK,
                                  markeredgewidth=1.1, label="executions"))
        labels.append("executions")
        fig.legend(handles=handles, labels=labels, ncol=3, frameon=False,
                   loc="lower center", bbox_to_anchor=(0.55, -0.03),
                   handlelength=1.0, columnspacing=0.8, handletextpad=0.25,
                   labelspacing=0.25)
        savefig("34_parallel_headroom.pdf", tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 36 — What each cost axis buys (paper: Finding 5)
#
#  The paper has a figure for quality (the fidelity matrix), one for QPU cost
#  (the overhead multiplier) and one for cost against cost (classical share),
#  but none that puts quality and cost on the same axes.  This is that figure.
#
#  It has to carry three quantities, not two, and the reason is a trap worth
#  recording: a single fidelity-against-QPU-time Pareto puts PNA post-heavy
#  alone in the top-left corner, at a 1x multiplier with the best mean fidelity
#  in the suite, and reads as though it dominates.  It does not.  On
#  vqe_uccsd_n6 that 0.39 costs 4 QPU seconds and 1,309 classical ones.  Drawing
#  only the quantum axis would contradict the very finding this figure supports,
#  so both axes get a panel and the fidelity axis is shared between them.
# ─────────────────────────────────────────────────────────────────────────────
def plot_cost_versus_quality(df):
    """
    Fidelity against each cost axis separately, sharing the fidelity scale.

    (a) every mitigated run against the QPU overhead it paid, so all seven
        configurations appear.  (b) the same runs against the classical seconds
        they spent, so only the four that expose phase timings appear; the
        Runtime primitives behind ZNE (Qiskit) and PEC (Qiskit) report none.

    Read across the pair rather than down either panel.  ZNE (Mitiq) sits low
    on both axes and high on fidelity; PNA post-heavy sits at 1x in (a) and at
    the right-hand edge of (b); PEC sits at the right of both with a column of
    runs at zero.  A configuration that looks cheap in one panel is not cheap,
    it is cheap in one currency.
    """
    d = marrakesh(df)
    base = (d[d["technique"] == "unmitigated"]
            .groupby("circuit")["actual_quantum_seconds"].mean())
    m = d[(d["technique"] != "unmitigated")
          & d["mitigated_fidelity_clipped"].notna()].copy()
    m["qx"] = m["actual_quantum_seconds"] / m["circuit"].map(base)

    cl = classical_share(d).set_index(["technique", "circuit"])["classical_s"]
    techs = [t for t in TECHNIQUES if t != "unmitigated" and t in set(m["technique"])]

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(PAPER_WIDTH_IN, 2.62))
        fig.subplots_adjust(left=0.075, right=0.995, top=0.945, bottom=0.270,
                            wspace=0.155)

        for t in techs:
            g = m[m["technique"] == t]
            axes[0].plot(g["qx"], g["mitigated_fidelity_clipped"], ls="none",
                         ms=5.5, label=ts(t), **scatter_kw_line(t))
            cs = [cl.get((t, c), np.nan) for c in g["circuit"]]
            if np.isfinite(cs).any():
                axes[1].plot(cs, g["mitigated_fidelity_clipped"], ls="none",
                             ms=5.5, **scatter_kw_line(t))

        axes[0].set_xscale("log")
        axes[0].set_xlim(0.7, 300)
        axes[0].set_xticks([1, 10, 100])
        axes[0].set_xticklabels([r"1$\times$", r"10$\times$", r"100$\times$"])
        axes[0].set_xlabel("QPU time vs unmitigated", labelpad=1)

        axes[1].set_xscale("log")
        axes[1].set_xlim(0.2, 6e4)
        axes[1].set_xticks([1, 100, 10000])
        axes[1].set_xticklabels(["1s", "100s", r"10$^4$s"])
        axes[1].set_xlabel("Classical time", labelpad=1)

        for ax, tag in zip(axes, ("(a)", "(b)")):
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.set_ylim(-0.06, 1.12)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(["0", "", "0.5", "", "1"])
            ax.set_ylabel("Fidelity", labelpad=2)
            ax.grid(color=GRIDLINE, lw=0.5)
            ax.set_axisbelow(True)
            ax.set_title(tag, loc="left", pad=2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

        # The unmitigated reference is a vertical line in (a) only: at 1x the
        # QPU cost is the baseline's, so anything left of it does not exist.
        axes[0].axvline(1.0, color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
        axes[0].annotate("unmitigated cost", (1.0, 1.10), xytext=(3, 0),
                         textcoords="offset points", ha="left", va="top",
                         color=MUTED)

        # Anchor the legend in figure coordinates: an axes-relative offset
        # moves with the axes box and has twice pushed this legend off-canvas.
        fig.legend(ncol=4, frameon=False, loc="lower center",
                   bbox_to_anchor=(0.5, 0.004), bbox_transform=fig.transFigure,
                   handlelength=1.0, columnspacing=1.2, handletextpad=0.25)
        savefig("36_cost_versus_quality.pdf", tight=False)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 37 — The absolute resource bill (paper: Section 5, Finding 4)
# ─────────────────────────────────────────────────────────────────────────────

# The two contrasting case studies Section 5 uses throughout: the widest
# circuit every configuration completed, and the deepest one.  Each gets one
# colour, plus a hatch on the second so the pair survives greyscale (the two
# colours are 107 and 137 out of 255 in luma, too close to rely on alone).
# Validated as a 2-slot categorical palette: CVD ΔE 24.7, normal ΔE 33.6.
CASE_STUDY_CIRCUITS = ["ising_n98", "vqe_uccsd_n6"]
CASE_STUDY_STYLE = {
    "ising_n98":    ("#2a78d6", ""),
    "vqe_uccsd_n6": ("#eb6834", "////"),
}

# Rows of plot 37, grouped by family.  The extra 0.35 between families is what
# makes ZNE / PEC / PNA read as pairs without a separator rule.
RESOURCE_BILL_ROWS = [
    ("readout_error_mitigated", 0.0),
    ("zne_ibm",   1.35), ("zne_mitiq", 2.35),
    ("pec_ibm",   3.70), ("pec_mitiq", 4.70),
    ("pna_pre",   6.05), ("pna_post",  7.05),
]


def resource_bill(df: pd.DataFrame, techniques=None) -> pd.DataFrame:
    """
    One row per (technique, case-study circuit): QPU seconds, host CPU-seconds,
    end-to-end wall clock and peak resident memory.

    The four open-source configurations take all four numbers from the same
    profiled run, so they describe one job rather than a mix of two: QPU time
    from that run's metering, CPU-seconds summed over its phases (executions
    included, since dispatching circuits is host work the job causes), wall
    clock from `Run Wall Time (s)`, and peak RSS as the largest per-phase peak.
    Phases under the 1 Hz sampling floor report no CPU-seconds and are
    sub-second, so they add nothing.

    The three Qiskit Runtime configurations run their mitigation server-side,
    so host CPU and memory are not observable.  Their billed QPU seconds and
    client-side wall clock come from the main dataset, again one run per row.
    The unmitigated run, when asked for, comes from there too: it was never
    profiled, so its host CPU and memory were not measured.
    """
    prof = load_profiler_summary()
    prof = prof[prof["Circuit"].isin(CASE_STUDY_CIRCUITS)]
    d = marrakesh(df)
    rows = []
    for t in (techniques or [t for t, _ in RESOURCE_BILL_ROWS]):
        for c in CASE_STUDY_CIRCUITS:
            g = prof[(prof["technique"] == t) & (prof["Circuit"] == c)]
            if g.empty:
                rows.append(dict(technique=t, circuit=c,
                                 qpu_s=value_for(d, c, t, "actual_quantum_seconds"),
                                 cpu_s=np.nan, ram_gb=np.nan,
                                 wall_s=value_for(d, c, t, "run_wall_s"),
                                 profiled=False))
                continue
            rows.append(dict(technique=t, circuit=c,
                             qpu_s=float(g["QPU Time Cost (s)"].iloc[0]),
                             cpu_s=float(g["CPU-seconds"].sum(min_count=1)),
                             wall_s=float(g["Run Wall Time (s)"].iloc[0]),
                             ram_gb=float(g["Peak RAM (GB)"].max()),
                             profiled=True))
    return pd.DataFrame(rows)


# Panels of plot 37, in reading order.  End-to-end time first: it is the one
# number every configuration has, and the three resource columns after it are
# what that time is spent on.  The tick lists are (full, sparse); the sparse
# ones are for the column layout, where five labels do not fit a panel.
RESOURCE_BILL_PANELS = [
    ("wall_s", "(a) Wall-clock time (s)",   "log", (4.0, 3e5),
     ([10, 100, 1e3, 1e4, 1e5], ["10", "100", "1k", "10k", "100k"]),
     ([10, 1e3, 1e5], ["10", "1k", "100k"])),
    ("qpu_s",  "(b) QPU time (s)",          "log", (1.0, 4e3),
     ([1, 10, 100, 1000], ["1", "10", "100", "1k"]),
     ([1, 10, 100, 1000], ["1", "10", "100", "1k"])),
    ("cpu_s",  "(c) Host CPU time (CPU-s)", "log", (4.0, 3e5),
     ([10, 100, 1e3, 1e4, 1e5], ["10", "100", "1k", "10k", "100k"]),
     ([10, 1e3, 1e5], ["10", "1k", "100k"])),
    # Memory tops out at 3.1 GB; the axis stops just past the room its
    # value label needs, so no 4 GB gridline promises headroom that is unused.
    ("ram_gb", "(d) Peak memory (GB)",      "linear", (0.0, 3.6),
     ([0, 1, 2, 3], ["0", "1", "2", "3"]),
     ([0, 1, 2, 3], ["0", "1", "2", "3"])),
]


def _bill_value(v, col):
    if col == "ram_gb":
        return f"{v:.1f}"
    if v >= 1e4:
        return f"{v/1e3:.0f}k"
    if v >= 1e3:
        return f"{v/1e3:.1f}k"
    return f"{v:.0f}"


def _bill_panel(ax, d, base, spec, ys, off, h, sparse=False, title_pad=10,
                band=True, bottom=False):
    """
    One resource panel of plot 37: a bar per (configuration, circuit), its
    value at the end, an italic note across Qiskit rows that the resource is
    not observable, and for wall clock and QPU time the unmitigated band.
    """
    col, title, scale, lim, full, sp = spec
    ticks, labels = sp if sparse else full
    ax.set_xscale(scale)
    lo = lim[0]
    for r in d.itertuples():
        v = getattr(r, col)
        if not np.isfinite(v):
            continue
        y = ys[r.technique] + off[r.circuit]
        colour, hatch = CASE_STUDY_STYLE[r.circuit]
        # Bars on a log axis must start at the axis floor, not at 0.
        ax.barh(y, v - lo, left=lo, height=h, color=colour, edgecolor=INK,
                linewidth=0.5, hatch=hatch or None, zorder=3)
        ax.annotate(_bill_value(v, col), (v, y), xytext=(2, 0),
                    textcoords="offset points", va="center", color=INK, zorder=6)

    # Unprofiled rows: one note per row across both bars, so the gap reads
    # as "no visibility" and not as a zero.  Qiskit mitigates server-side, so
    # its host cost cannot be seen; the unmitigated run does no mitigation,
    # so it has no mitigation host cost to show, which is a different
    # statement.
    if col in ("cpu_s", "ram_gb"):
        for t, y in ys.items():
            if not d[d["technique"] == t]["profiled"].any():
                x = (np.sqrt(lim[0] * lim[1]) if scale == "log"
                     else 0.5 * (lim[0] + lim[1]))
                ax.text(x, y, "not applicable" if t == "unmitigated" else "not observable",
                        ha="center", va="center", color=MUTED, style="italic",
                        zorder=4)

    # The unmitigated run of the two circuits, in the currency it was
    # measured in: the floor the mitigated bars sit on.
    base_col = {"wall_s": "run_wall_s", "qpu_s": "actual_quantum_seconds"}.get(col)
    if base_col and band:
        b = [base.loc[c, base_col] for c in CASE_STUDY_CIRCUITS]
        ax.axvspan(min(b), max(b), color=MUTED, alpha=0.35, lw=0, zorder=1)

    ax.set_xlim(*lim)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    if scale == "log":
        ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.tick_params(axis="x", pad=1, length=2)
    ax.tick_params(axis="y", length=0, pad=2)
    if bottom:
        # Ticks under the axis, the panel name still on top.
        ax.set_title(title, loc="left", pad=6)
        hide = ("right", "top")
    else:
        # Ticks on top, beside the title, so the bottom margin is free.
        ax.xaxis.set_ticks_position("top")
        ax.set_title(title, loc="left", pad=title_pad)
        hide = ("right", "bottom")
    ax.grid(axis="x", color=GRIDLINE, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in hide:
        ax.spines[side].set_visible(False)


def _bill_handles(df, sizes=True, floor=True):
    def label(c):
        if not sizes:
            return c
        q = int(value_for(marrakesh(df), c, "unmitigated", "n_qubits"))
        return f"{c} ({q} qubits, {CIRCUIT_GATE_COUNTS[c]/1000:.1f}k gates)"
    hs = [mpatches.Patch(facecolor=CASE_STUDY_STYLE[c][0], edgecolor=INK,
                         linewidth=0.5, hatch=CASE_STUDY_STYLE[c][1] or None,
                         label=label(c))
          for c in CASE_STUDY_CIRCUITS]
    if floor:
        hs.append(mpatches.Patch(facecolor=MUTED, alpha=0.35, linewidth=0,
                                 label="no QEM"))
    return hs


def _bill_rows(techniques=None, pair_step=0.88, family_gap=0.22):
    """Row positions for plot 37: pairs within a family, a gap between them."""
    ys, y, prev = {}, 0.0, None
    fam = lambda t: t.split("_")[0] if t != "readout_error_mitigated" else "trex"
    for t in (techniques or [t for t, _ in RESOURCE_BILL_ROWS]):
        if prev is not None:
            y += pair_step + (family_gap if fam(t) != fam(prev) else 0.0)
        ys[t] = y
        prev = t
    return ys


def plot_resource_bill(df):
    """
    What a mitigated job asks the system for, in absolute units: four
    resources side by side, for the two case-study circuits.

    Absolute rather than normalised on purpose.  Section 4 already gave the
    QPU multiplier; what an admission controller needs is the reservation
    itself, and the point of the figure is that the four columns do not rank
    the configurations the same way.  PNA (post) sits at baseline QPU time in
    (b) and near the top of (c); ZNE (Mitiq) is the cheapest open-source run on
    every host axis while paying 6 to 16x the baseline on the QPU.

    QPU, CPU and wall clock span four decades so they are on log axes, with
    each value printed at the bar end because a log bar's length is not
    proportional to the number.  Memory spans one decade from a ~0.5 GB
    interpreter floor and stays linear.

    The Qiskit rows are not left blank in (c) and (d): the mitigation runs on
    IBM's servers, and an empty cell would read as zero host cost.

    Three layouts of the same panels:
      37_resource_bill.pdf          — full width, legend row underneath.
      37a_resource_bill_compact.pdf — full width, tighter rows, the legend in
                                      the empty corner above the row labels,
                                      circuit sizes and the no-QEM band left
                                      to the caption.
      37b_resource_bill_column.pdf  — one column, panels in a 2 x 2 grid.
    """
    d = resource_bill(df)
    base = (marrakesh(df)[marrakesh(df)["technique"] == "unmitigated"]
            .set_index("circuit"))

    # ── Original full-width layout ────────────────────────────────────────
    ys = dict(RESOURCE_BILL_ROWS)
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 4, figsize=(PAPER_WIDTH_IN, 2.30), sharey=True)
        fig.subplots_adjust(left=0.107, right=0.990, top=0.825, bottom=0.120,
                            wspace=0.10)
        for ax, spec in zip(axes, RESOURCE_BILL_PANELS):
            _bill_panel(ax, d, base, spec, ys,
                        {"ising_n98": -0.205, "vqe_uccsd_n6": 0.205}, 0.38)
        axes[0].set_yticks(list(ys.values()))
        axes[0].set_yticklabels([ts(t) for t in ys])
        axes[0].set_ylim(7.75, -0.55)
        fig.legend(handles=_bill_handles(df), ncol=3, frameon=False,
                   loc="lower center", bbox_to_anchor=(0.55, 0.0),
                   handlelength=1.6, columnspacing=2.0, handletextpad=0.4)
        savefig("37_resource_bill.pdf", tight=False)

    # ── A: compact full width ─────────────────────────────────────────────
    # The unmitigated run is a row of its own at the top rather than a band
    # behind the bars, so its two measured numbers are printed like every
    # other configuration's.  Panel names on top; ticks and the legend under
    # the panels.
    techs_a = ["unmitigated"] + [t for t, _ in RESOURCE_BILL_ROWS]
    d_a = resource_bill(df, techs_a)
    ys = _bill_rows(techs_a)
    off = {"ising_n98": -0.19, "vqe_uccsd_n6": 0.19}
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 4, figsize=(PAPER_WIDTH_IN, 2.10), sharey=True)
        fig.subplots_adjust(left=0.122, right=0.990, top=0.899, bottom=0.138,
                            wspace=0.10)
        for ax, spec in zip(axes, RESOURCE_BILL_PANELS):
            _bill_panel(ax, d_a, base, spec, ys, off, 0.36, band=False, bottom=True)
        axes[0].set_yticks(list(ys.values()))
        axes[0].set_yticklabels([ts(t) for t in ys])
        axes[0].set_ylim(max(ys.values()) + 0.48, -0.48)
        # One row under the tick labels, with each circuit's transpiled size
        # (as in Table 1).
        fig.legend(handles=_bill_handles(df, sizes=True, floor=False), ncol=2,
                   frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0),
                   handlelength=1.4, handletextpad=0.35, columnspacing=2.0,
                   borderpad=0.1, borderaxespad=0.05)
        savefig("37a_resource_bill_compact.pdf", tight=False)

    # ── B: one column, 2 x 2 ──────────────────────────────────────────────
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, 2, figsize=(PAPER_COL_WIDTH_IN, 3.45),
                                 sharey=True)
        fig.subplots_adjust(left=0.235, right=0.975, top=0.880, bottom=0.070,
                            wspace=0.10, hspace=0.44)
        for ax, spec in zip(axes.flat, RESOURCE_BILL_PANELS):
            _bill_panel(ax, d, base, spec, ys, off, 0.36, sparse=True, title_pad=9)
        for ax in axes[:, 0]:
            ax.set_yticks(list(ys.values()))
            ax.set_yticklabels([ts(t) for t in ys])
        axes[0, 0].set_ylim(max(ys.values()) + 0.48, -0.48)
        fig.legend(handles=_bill_handles(df, sizes=False), ncol=3, frameon=False,
                   loc="lower center", bbox_to_anchor=(0.55, 0.0),
                   handlelength=1.4, columnspacing=1.2, handletextpad=0.35)
        savefig("37b_resource_bill_column.pdf", tight=False)



# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 38 — Phase-level resource profile (paper: Section 5, Finding 5)
# ─────────────────────────────────────────────────────────────────────────────

# The phases plot 38 shows, in the order the profiler recorded them, with
# where each sits relative to the QPU.  Extrapolation, estimation and PNA's
# noise-model generation are all sub-second, too short for the 1 Hz sampler,
# so they carry a duration and nothing else.  PNA post-heavy builds its noise
# model after execution (phase index 3 in the profiler data), not before.
# The only phase left out is PNA post-heavy's measurement plan (under 0.06 s).
PHASE_PROFILE_ROWS = [
    ("zne_mitiq", "Folding",                "Folding",          "pre"),
    ("zne_mitiq", "Executions",             "Executions",       "QPU"),
    ("zne_mitiq", "Extrapolation",          "Extrapolation",    "post"),
    ("pec_mitiq", "Noise Model Generation", "Noise model gen.", "pre"),
    ("pec_mitiq", "Sampling",               "Sampling",         "pre"),
    ("pec_mitiq", "Executions",             "Executions",       "QPU"),
    ("pec_mitiq", "Estimation",             "Estimation",       "post"),
    ("pna_pre",   "Noise Model Generation", "Noise model gen.", "pre"),
    ("pna_pre",   "Propagation",            "Propagation",      "pre"),
    ("pna_pre",   "Executions",             "Executions",       "QPU"),
    ("pna_post",  "Executions",             "Executions",       "QPU"),
    ("pna_post",  "Noise Model Generation", "Noise model gen.", "post"),
    ("pna_post",  "Propagation",            "Propagation",      "post"),
]

# Phase classes, decided in units a reader can check against the figure:
# a phase that keeps at least half a core busy is computing; one that does
# not, but still moves at least 1 GB/s of DRAM traffic, is moving memory; the
# rest are waiting on the QPU or dispatching to it.  Both rules have wide
# slack on this data: busy phases hold 0.91 to 1.25 cores and the others at
# most 0.29, and among the latter, traffic is either 1.2 to 2.7 GB/s or at
# most 0.19.  The split matches the retire-rate / bytes-per-instruction
# classification of plot 33 exactly.
PHASE_CLASS_CORES   = 0.5
PHASE_CLASS_DRAM_GB = 1.0
# "mem. traffic", not "memory": these phases move memory relative to the CPU
# work they do, but at 1.2 to 2.7 GB/s they are nowhere near saturating it.
PHASE_CLASS_LABEL = {"compute": "compute", "memory": "mem. traffic", "wait": "wait"}


def phase_class(cores: float, dram_gbs: float) -> str:
    if cores >= PHASE_CLASS_CORES:
        return "compute"
    if dram_gbs >= PHASE_CLASS_DRAM_GB:
        return "memory"
    return "wait"


def phase_profile() -> pd.DataFrame:
    """
    One row per (phase row of plot 38, case-study circuit): duration, mean
    cores the job's own processes kept busy, peak resident memory, mean
    host DRAM bandwidth, and the phase class derived from the middle two.

    Cores and memory are process-scoped; DRAM bandwidth is host-wide (PCM has
    no per-process mode), so it is the workload plus an idle floor that the
    quietest phases put at about 0.04 GB/s.

    Counters, and so the class, are kept only where the phase was actually
    sampled (load_profiler_summary's `measured`).  PNA's noise-model phases
    on vqe_uccsd_n6 have one sample covering 4 to 8% of the phase, which is
    not a measurement; every other sub-second phase has none.
    """
    prof = load_profiler_summary()
    rows = []
    for i, (t, phase, label, stage) in enumerate(PHASE_PROFILE_ROWS):
        for c in CASE_STUDY_CIRCUITS:
            g = prof[(prof["technique"] == t) & (prof["Circuit"] == c)
                     & (prof["Phase"] == phase)]
            if g.empty:
                continue
            r = g.iloc[0]
            ok = bool(r["measured"])
            cores = float(r["Mean Cores Used"]) if ok else np.nan
            dram  = float(r["DRAM Total Bandwidth Mean (GB/s)"]) if ok else np.nan
            rows.append(dict(row=i, technique=t, phase=label, stage=stage,
                             circuit=c,
                             duration_s=float(r["Phase Duration (s)"]),
                             # The run's metered QPU time, all of which falls
                             # inside its executions phase.
                             qpu_s=(float(r["QPU Time Cost (s)"])
                                    if phase == "Executions" else np.nan),
                             cores=cores,
                             ram_gb=float(r["Peak RAM (GB)"]) if ok else np.nan,
                             dram_gbs=dram,
                             cls=phase_class(cores, dram) if ok else None))
    return pd.DataFrame(rows)


def plot_phase_profile():
    """
    The resource bill of plot 37 taken apart by phase: how long each phase
    runs, how many cores it keeps busy, how much memory it holds and how much
    DRAM traffic it generates, for the two case-study circuits.

    Four resources on shared phase rows, so a row reads as one sentence:
    "PEC sampling runs for six hours on one core, holds 3 GB and moves 2.7
    GB/s".  The class column at the right is that sentence's verdict, and the
    two dotted rules in (b) and (d) are the thresholds that produce it, so a
    reader can re-derive every label from the bars.

    Duration spans nine decades (0.4 ms of PEC estimation to six hours of PEC
    sampling) and is on a log axis with printed values; the
    other three span at most one and stay linear.  Each executions bar carries
    a thinner dark bar for the QPU time inside it, so the QPU column of plot
    37 lands on a phase and the rest of that bar reads as host-side dispatch
    and queue wait.  A bar inside the bar rather than two stacked segments,
    because stacked lengths do not add on a log axis.  For the same reason
    the inner bar overstates its share (11 of 876 s draws as about half the
    bar), so the share is printed beside the duration.  The QPU seconds
    themselves are not: they are the same runs, and plot 37(b) prints them.

    The dashed rule in (c) is the smallest footprint any phase reaches, which
    is the Python and Qiskit process itself, so a bar at the rule allocates
    nothing of its own.  The stage column says
    where the phase sits relative to the QPU, which is what separates the two
    PNA placements: the same propagation phase, before or after execution.
    """
    d = phase_profile()
    n = len(PHASE_PROFILE_ROWS)
    # Row pitch and the extra space between techniques match plot 37's
    # compact layout, so the two figures read as one style.
    gaps = np.cumsum([0.0] + [0.22 if PHASE_PROFILE_ROWS[i][0] != PHASE_PROFILE_ROWS[i - 1][0]
                              else 0.0 for i in range(1, n)])
    ypos = 0.88 * np.arange(n) + gaps
    OFF = {"ising_n98": -0.19, "vqe_uccsd_n6": 0.19}
    H = 0.36

    panels = [
        ("duration_s", "(a) Duration\n(s)",        "log",    (1e-4, 1e7),
         [1e-3, 1e-1, 10, 1e3, 1e5], ["0.001", "0.1", "10", "1k", "100k"]),
        ("cores",      "(b) CPU cores\nused",      "linear", (0.0, 1.75),
         [0, 0.5, 1.0, 1.5], ["0", "0.5", "1", "1.5"]),
        ("ram_gb",     "(c) Peak memory\n(GB)",    "linear", (0.0, 4.3),
         [0, 1, 2, 3, 4], ["0", "1", "2", "3", "4"]),
        ("dram_gbs",   "(d) DRAM traffic\n(GB/s)", "linear", (0.0, 3.9),
         [0, 1, 2, 3], ["0", "1", "2", "3"]),
    ]

    def fmt(v, col):
        if col == "duration_s":
            if v >= 1e4:
                return f"{v/1e3:.0f}k"
            if v >= 1e3:
                return f"{v/1e3:.1f}k"
            return f"{v:.0f}" if v >= 1 else f"{v:.2g}"
        if col == "ram_gb":
            return f"{v:.1f}"
        if col == "cores":
            return f"{v:.2f}"
        return f"{v:.2f}" if v < 1 else f"{v:.1f}"

    # A white halo keeps a value legible where it crosses a threshold rule.
    halo = [mpe.withStroke(linewidth=2.2, foreground="white")]

    with plt.rc_context(PAPER_RC):
        # Two-line panel titles: on one line, (c) and (d) are wider than
        # their panels and run into the next one.
        fig = plt.figure(figsize=(PAPER_WIDTH_IN, 3.15))
        gs = fig.add_gridspec(1, 5, width_ratios=[1.45, 0.85, 0.85, 0.85, 1.0],
                              wspace=0.10)
        axes = [fig.add_subplot(gs[0, 0])]
        axes += [fig.add_subplot(gs[0, k], sharey=axes[0]) for k in (1, 2, 3)]
        ax_cls = fig.add_subplot(gs[0, 4], sharey=axes[0])
        fig.subplots_adjust(left=0.215, right=0.995, top=0.826, bottom=0.013)

        for ax, (col, title, scale, lim, ticks, labels) in zip(axes, panels):
            ax.set_xscale(scale)
            lo = lim[0]
            for r in d.itertuples():
                v = getattr(r, col)
                if not np.isfinite(v):
                    continue
                y = ypos[r.row] + OFF[r.circuit]
                colour, hatch = CASE_STUDY_STYLE[r.circuit]
                ax.barh(y, v - lo, left=lo, height=H, color=colour,
                        edgecolor=INK, linewidth=0.5, hatch=hatch or None,
                        zorder=3)
                text = fmt(v, col)
                if col == "duration_s" and np.isfinite(r.qpu_s):
                    text += f" ({100 * r.qpu_s / v:.0f}%)"
                ax.annotate(text, (v, y), xytext=(2, 0),
                            textcoords="offset points", va="center",
                            color=INK, zorder=6, path_effects=halo)
                if col == "duration_s" and np.isfinite(r.qpu_s):
                    ax.barh(y, r.qpu_s - lo, left=lo, height=H * 0.45,
                            color=INK, edgecolor="white", linewidth=0.4,
                            zorder=4)
            # Unsampled rows: one note across both bars, so an empty cell
            # reads as "too short to measure" and not as zero.
            if col != "duration_s":
                for i, y in enumerate(ypos):
                    if d[d["row"] == i][col].isna().all():
                        ax.text(0.5 * (lim[0] + lim[1]), y, "not sampled",
                                ha="center", va="center", color=MUTED,
                                style="italic", zorder=4, path_effects=halo)
            ax.set_xlim(*lim)
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels)
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            if scale == "log":
                ax.xaxis.set_minor_locator(mticker.NullLocator())
            ax.xaxis.set_ticks_position("top")
            ax.tick_params(axis="x", pad=1, length=2)
            ax.set_title(title, loc="left", pad=10, linespacing=1.0)
            ax.grid(axis="x", color=GRIDLINE, lw=0.5, zorder=0)
            ax.set_axisbelow(True)

        # The two classification thresholds, where the reader can see which
        # bars clear them.
        for ax, x in ((axes[1], PHASE_CLASS_CORES), (axes[3], PHASE_CLASS_DRAM_GB)):
            ax.axvline(x, color=INK, lw=0.8, ls=(0, (1, 1.5)), zorder=2)

        # Process floor: the smallest peak RSS of any phase.
        floor_gb = float(d["ram_gb"].min())
        axes[2].axvline(floor_gb, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=2)

        # Stage and class columns.  Stage is a property of the phase, so it
        # is printed once per row; class is measured, so once per bar, and the
        # one row where the two circuits disagree (PNA pre-heavy executions)
        # shows it.
        for y, (_, _, _, stage) in zip(ypos, PHASE_PROFILE_ROWS):
            ax_cls.text(0.09, y, stage, ha="left", va="center", color=INK)
        for i, y in enumerate(ypos):
            if d[d["row"] == i]["cls"].isna().all():
                ax_cls.text(0.41, y, "< 1 s", ha="left", va="center",
                            color=MUTED, style="italic")
        for r in d[d["cls"].notna()].itertuples():
            ax_cls.text(0.41, ypos[r.row] + OFF[r.circuit],
                        PHASE_CLASS_LABEL[r.cls], ha="left", va="center",
                        color=INK if r.cls != "wait" else MUTED,
                        style="normal" if r.cls != "wait" else "italic")
        ax_cls.set_xlim(0, 1)
        ax_cls.set_xticks([])

        for ax in axes + [ax_cls]:
            ax.tick_params(axis="y", length=0, pad=2)
            for side in ("right", "bottom"):
                ax.spines[side].set_visible(False)
        ax_cls.spines["top"].set_visible(False)
        ax_cls.spines["left"].set_visible(False)
        for ax in axes[1:] + [ax_cls]:
            plt.setp(ax.get_yticklabels(), visible=False)

        # Two-level row labels: phase name as the tick label, and the
        # technique once per group at the figure's left edge.
        a0 = axes[0]
        a0.set_yticks(ypos)
        a0.set_yticklabels([p for _, _, p, _ in PHASE_PROFILE_ROWS])
        a0.set_ylim(ypos[-1] + 0.48, ypos[0] - 0.48)
        lab_tr = mpl_transforms.blended_transform_factory(fig.transFigure, a0.transData)
        for t in dict.fromkeys(t for t, *_ in PHASE_PROFILE_ROWS):
            ys_t = [y for y, row in zip(ypos, PHASE_PROFILE_ROWS) if row[0] == t]
            a0.text(0.006, 0.5 * (ys_t[0] + ys_t[-1]), ts(t), transform=lab_tr,
                    ha="left", va="center", color=INK, fontweight="bold")
        handles = [mpatches.Patch(facecolor=CASE_STUDY_STYLE[c][0], edgecolor=INK,
                                  linewidth=0.5, hatch=CASE_STUDY_STYLE[c][1] or None,
                                  label=c)
                   for c in CASE_STUDY_CIRCUITS]
        handles.append(mpatches.Patch(facecolor=INK, edgecolor="white",
                                      linewidth=0.4, label="QPU time (share of phase)"))
        # In the empty corner above the row labels, as in plot 37a, instead
        # of a legend row underneath.  The dashed process-floor rule and the
        # dotted class thresholds are left to the caption, which defines both.
        fig.legend(handles=handles, ncol=1, frameon=False, loc="upper left",
                   bbox_to_anchor=(0.0, 1.0), handlelength=1.2,
                   handletextpad=0.3, labelspacing=0.2, borderpad=0.1,
                   borderaxespad=0.05)

        # The stage/class axes has no tick row, so its headers cannot be
        # titles; they are set on the first line of the panel titles, read
        # off the drawn layout rather than guessed as an offset.
        fig.canvas.draw()
        top = a0._left_title.get_window_extent(fig.canvas.get_renderer()).y1
        y_top = fig.transFigure.inverted().transform((0, top))[1]
        hdr_tr = mpl_transforms.blended_transform_factory(ax_cls.transAxes, fig.transFigure)
        for x, head in ((0.09, "Stage"), (0.41, "Class")):
            ax_cls.text(x, y_top, head, transform=hdr_tr, ha="left", va="top",
                        color=INK)
        savefig("38_phase_profile.pdf", tight=False)



# ─────────────────────────────────────────────────────────────────────────────
#  TABLE — Phase-level resource profile (paper: Section 5, Finding 5)
#
#  Replaces plot 38 in the paper.  Every bar of that figure carried its value,
#  so it was already being read as a table; this is that table.  Same data
#  (phase_profile), same classes, same thresholds.
# ─────────────────────────────────────────────────────────────────────────────

TABLES_DIR = os.path.join(OUTPUTS_ROOT, "tables")

PHASE_CLASS_TEXT = {"compute": "compute", "memory": "memory traffic", "wait": "wait"}


def write_phase_profile_table() -> str:
    """
    Write the tabular body of the phase-profile table to
    outputs/tables/phase_profile_table.tex.  The paper keeps its tables
    inline (tab:phase-profile in sections/resource.tex, since reworded by
    hand), so this is a source of numbers to paste, not a file it inputs.

    One row per phase of plot 38, in the same order.  The sub-second phases
    (extrapolation, estimation, PNA noise-model generation) were too short
    for the 1 Hz profiler, so they carry a duration and dashes, and "not
    sampled" in place of a class.  Each metric is a pair of
    columns joined by a slash, ising_n98 then vqe_uccsd_n6, so both circuits'
    values align.  The class is printed once where the two circuits agree.
    """
    d = phase_profile()
    dash = r"\multicolumn{2}{c}{--}"

    def dur(v):
        if v >= 1e4:
            return f"{v/1e3:.0f}k"
        if v >= 1e3:
            return f"{v/1e3:.1f}k"
        if v >= 10:
            return f"{v:.0f}"
        return f"{v:.1f}" if v >= 1 else f"{v:.2g}"

    fmts = {
        "duration_s": dur,
        "cores":      lambda v: f"{v:.2f}",
        "ram_gb":     lambda v: f"{v:.1f}",
        "dram_gbs":   lambda v: f"{v:.2f}" if v < 1 else f"{v:.1f}",
    }

    def pair(a, b, col):
        if col == "qpu_share":
            if not np.isfinite(a["qpu_s"]):
                return dash
            return (rf"{100 * a['qpu_s'] / a['duration_s']:.0f}\% & "
                    rf"{100 * b['qpu_s'] / b['duration_s']:.0f}\%")
        if not (np.isfinite(a[col]) and np.isfinite(b[col])):
            return dash
        return f"{fmts[col](a[col])} & {fmts[col](b[col])}"

    lines = []
    prev_t = None
    for row in sorted(d["row"].unique()):
        g = d[d["row"] == row].set_index("circuit")
        a, b = (g.loc[c] for c in CASE_STUDY_CIRCUITS)
        t = a["technique"]
        if prev_t is not None and t != prev_t:
            lines.append(r"\addlinespace[3pt]")
        tech = ts(t) if t != prev_t else ""
        prev_t = t
        if a["cls"] is None or b["cls"] is None:
            cls = r"\textit{not sampled}"
        elif a["cls"] == b["cls"]:
            cls = PHASE_CLASS_TEXT[a["cls"]]
        else:
            cls = f"{PHASE_CLASS_TEXT[a['cls']]} / {PHASE_CLASS_TEXT[b['cls']]}"
        cells = [tech, a["phase"], a["stage"],
                 pair(a, b, "duration_s"), pair(a, b, "qpu_share"),
                 pair(a, b, "cores"), pair(a, b, "ram_gb"),
                 pair(a, b, "dram_gbs"), cls]
        lines.append(" & ".join(cells) + r" \\")

    sep = r"@{\,/\,}"
    spec = "@{}lll" + (r"r" + sep + "l") * 5 + "l@{}"
    head = (r"\multicolumn{1}{@{}l}{Technique} & Phase & Stage"
            r" & \multicolumn{2}{c}{Duration (s)}"
            r" & \multicolumn{2}{c}{QPU share}"
            r" & \multicolumn{2}{c}{CPU cores}"
            r" & \multicolumn{2}{c}{Peak mem.\ (GB)}"
            r" & \multicolumn{2}{c}{DRAM (GB/s)}"
            r" & \multicolumn{1}{l@{}}{Class} \\")
    body = "\n".join([
        "% Generated by plot_motivational_experiments.py:write_phase_profile_table().",
        "% Do not edit by hand; rerun the script.  Cells: ising_n98 / vqe_uccsd_n6.",
        rf"\begin{{tabular}}{{{spec}}}",
        r"\toprule",
        head,
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ])
    os.makedirs(TABLES_DIR, exist_ok=True)
    path = os.path.join(TABLES_DIR, "phase_profile_table.tex")
    with open(path, "w") as f:
        f.write(body)
    print(f"  Saved: {path}")
    return path



# ─────────────────────────────────────────────────────────────────────────────
#  PLOT 39 + TABLE — What each phase's duration scales with (Finding 6)
#
#  One power law per phase, log T = b0 + bG log G + bQ log Q, fitted three
#  ways: qubit count only, gate count only, both.  The plot shows how well
#  each generalises (leave one circuit out); the table gives the exponents of
#  the both-predictor fit on all circuits next to the same held-out errors.
#  G and Q are uncorrelated across the suite (r = 0.00 in log space), which
#  is what lets the two exponents be told apart.
# ─────────────────────────────────────────────────────────────────────────────

# (technique, column, label).  PNA is post-heavy only: pre-heavy runs the same
# noise-model and propagation computations and matches within 4% (20% for
# the noise model) on every circuit but the 5-second vqe_n4.  Extrapolation
# and estimation are left out: they take 0.3 to 34 ms, at the level of timer
# noise, so a power law fitted to them describes nothing.
PREDICTOR_PHASES = [
    ("zne_mitiq", "folding_s",         "ZNE folding"),
    ("pec_mitiq", "noise_model_gen_s", "PEC noise model"),
    ("pec_mitiq", "sampling_s",        "PEC sampling"),
    ("pna_post",  "noise_model_gen_s", "PNA noise model"),
    ("pna_post",  "propagation_s",     "PNA propagation"),
]

# Top of plot 39's error axis.  Every bar but one ends below it; that one
# (PNA propagation from qubit count, 115x) gets an arrowhead and a caption
# number instead of five times the axis height.
PREDICTOR_Y_CAP = 25.0

# (key, label, features, marker, fill).  Colour stays the technique's, as in
# every other figure; the predictor set is the marker shape and its fill, so
# a marker reads without colour.
PREDICTOR_SETS = [
    ("Q",  "Qubit count", ("Q",),     "o", "hollow"),
    ("G",  "Gate count",  ("G",),     "s", "tint"),
    ("GQ", "Both",        ("G", "Q"), "^", "solid"),
]


def phase_predictor_fits(df) -> pd.DataFrame:
    """
    One row per (phase, predictor set): the coefficients fitted on every
    circuit the phase completed on, and the leave-one-circuit-out
    multiplicative errors, max(pred, actual) / min(pred, actual).

    G and Q are each circuit's canonical transpiled gate and qubit count (its
    unmitigated transpilation), as in every other cross-technique plot.
    """
    d = marrakesh(df)
    base = d[d["technique"] == "unmitigated"].set_index("circuit")
    size = {"G": base["n_gates"].astype(float), "Q": base["n_qubits"].astype(float)}
    rows = []
    for t, col, label in PREDICTOR_PHASES:
        s = d[d["technique"] == t].set_index("circuit")[col].dropna()
        s = s[s > 0]
        y = np.log(s.to_numpy(float))
        n = len(y)
        for key, _, feats, *_ in PREDICTOR_SETS:
            X = np.column_stack([np.ones(n)] +
                                [np.log(size[f].loc[s.index].to_numpy()) for f in feats])
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            errs = []
            for i in range(n):
                keep = np.arange(n) != i
                b = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
                errs.append(float(np.exp(abs(X[i] @ b - y[i]))))
            coef = dict(zip(("b0",) + feats, beta))
            rows.append(dict(technique=t, column=col, phase=label, predictor=key,
                             n=n, bG=coef.get("G", np.nan), bQ=coef.get("Q", np.nan),
                             errs=errs, median=float(np.median(errs)),
                             worst=float(np.max(errs)), best=float(np.min(errs))))
    return pd.DataFrame(rows)


def _predictor_style(t, fill, ms, legend=False):
    """Technique colour (or neutral grey in the legend), predictor fill."""
    hue = "#8c8c8c" if legend else tc(t)
    if fill == "solid":
        face, edge, ew = hue, INK, 0.5
    elif fill == "tint":
        r, g, b = mcolors.to_rgb(hue)
        face = (r + (1 - r) * 0.55, g + (1 - g) * 0.55, b + (1 - b) * 0.55)
        edge, ew = _darken(hue), 0.9
    else:
        face, edge, ew = "white", _darken(hue), 0.9
    return dict(markerfacecolor=face, markeredgecolor=edge, markeredgewidth=ew, ms=ms)


def _darken(colour, k=0.38):
    r, g, b = mcolors.to_rgb(colour)
    return (r * (1 - k), g * (1 - k), b * (1 - k))


def plot_phase_predictors(df):
    """
    Held-out error of three submission-time size predictors for each phase's
    duration, one column wide.

    Each group is a phase, coloured by its technique as everywhere else in
    the paper; within it the three predictor sets are marker shapes (qubit
    count circle, gate count square, both triangle) with fills hollow, tint,
    solid, so the predictor reads in greyscale too.  The marker is the median
    error over held-out circuits and the bar spans best to worst on a log
    axis capped at PREDICTOR_Y_CAP.  Only one bar exceeds it (PNA propagation
    from qubit count alone, 115x); it ends in an arrowhead at the cap and the
    caption gives its value, so the worst case is reported rather than hidden
    while the 1-5x band, where the comparison happens, gets the height.  The
    dotted rule is 2x.  No text in the plot.
    """
    fits = phase_predictor_fits(df)
    off = {"Q": -0.24, "G": 0.0, "GQ": 0.24}
    over = fits[fits["worst"] > PREDICTOR_Y_CAP]
    for r in over.itertuples():
        print(f"  plot 39: {r.phase} / {r.predictor} worst {r.worst:.0f}x exceeds the "
              f"{PREDICTOR_Y_CAP:.0f}x cap; quote it in the caption")

    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(PAPER_COL_WIDTH_IN, 2.05))
        fig.subplots_adjust(left=0.150, right=0.985, top=0.970, bottom=0.285)

        ax.axhline(2.0, color=INK, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
        for i, (t, col, label) in enumerate(PREDICTOR_PHASES):
            for key, _, _, marker, fill in PREDICTOR_SETS:
                r = fits[(fits["column"] == col) & (fits["technique"] == t)
                         & (fits["predictor"] == key)].iloc[0]
                x = i + off[key]
                top = min(r["worst"], PREDICTOR_Y_CAP)
                ax.plot([x, x], [r["best"], top], color=_darken(tc(t), 0.15),
                        lw=0.9, solid_capstyle="butt", zorder=2)
                if r["worst"] > PREDICTOR_Y_CAP:
                    # Continues past the axis: an arrowhead at the cap.
                    ax.annotate("", xy=(x, PREDICTOR_Y_CAP),
                                xytext=(x, PREDICTOR_Y_CAP / 1.35),
                                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18",
                                                color=_darken(tc(t), 0.15), lw=0.9,
                                                shrinkA=0, shrinkB=0),
                                annotation_clip=False, zorder=3)
                ax.plot(x, r["median"], ls="none", marker=marker, zorder=4,
                        **_predictor_style(t, fill, 5.0 if marker != "^" else 5.6))

        ax.set_yscale("log")
        ax.set_ylim(0.82, PREDICTOR_Y_CAP)
        ax.set_yticks([1, 2, 5, 10, 20])
        ax.set_yticklabels([r"1$\times$", r"2$\times$", r"5$\times$",
                            r"10$\times$", r"20$\times$"])
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylabel("Prediction factor", labelpad=2)
        ax.set_xlim(-0.5, len(PREDICTOR_PHASES) - 0.5)
        ax.set_xticks(range(len(PREDICTOR_PHASES)))
        ax.set_xticklabels([lab.replace(" ", "\n", 1) for *_, lab in PREDICTOR_PHASES],
                           linespacing=1.0)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.grid(axis="y", color=GRIDLINE, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        handles = [plt.Line2D([], [], ls="none", marker=m, label=lab,
                              **_predictor_style(None, f, 5.0 if m != "^" else 5.6, legend=True))
                   for _, lab, _, m, f in PREDICTOR_SETS]
        fig.legend(handles=handles, ncol=3, frameon=False, loc="lower center",
                   bbox_to_anchor=(0.56, 0.0), handlelength=1.0,
                   columnspacing=1.6, handletextpad=0.35)
        savefig("39_phase_predictors.pdf", tight=False)


def write_phase_predictor_table(df) -> str:
    """
    Write the tabular body of the predictor table to
    outputs/tables/phase_predictor_table.tex.  The paper keeps its tables
    inline, so after a data change the rows are pasted over the tabular in
    sections/resource.tex; the caption lives there.

    Per phase: the exponents of the both-predictor fit on every circuit, then
    the held-out error of each predictor set as median / worst.
    """
    fits = phase_predictor_fits(df)

    def num(v):
        s = f"{v:.2f}"
        return s.replace("-", "$-$")

    def err(med, worst):
        w = f"{worst:.1f}" if worst < 10 else f"{worst:.0f}"
        return rf"{med:.2f}\,/\,{w}"

    lines = []
    for t, col, label in PREDICTOR_PHASES:
        f = fits[(fits["technique"] == t) & (fits["column"] == col)].set_index("predictor")
        cells = [label, num(f.loc["GQ", "bG"]), num(f.loc["GQ", "bQ"])]
        cells += [err(f.loc[k, "median"], f.loc[k, "worst"]) for k, *_ in PREDICTOR_SETS]
        lines.append(" & ".join(cells) + r" \\")

    body = "\n".join([
        r"\begin{tabular}{@{}lrrccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Exponent} & \multicolumn{3}{c}{Prediction factor, median\,/\,worst} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-6}",
        r"Phase & $\beta_G$ & $\beta_Q$ & Qubits & Gates & Both \\",
        r"\midrule",
        *lines,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ])
    os.makedirs(TABLES_DIR, exist_ok=True)
    path = os.path.join(TABLES_DIR, "phase_predictor_table.tex")
    with open(path, "w") as fh:
        fh.write(body)
    print(f"  Saved: {path}")
    return path



# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the QEM motivational experiments from the ibm_marrakesh CSV.")
    parser.add_argument(
        "--accessible", "--colorblind", "--greyscale", dest="accessible",
        action="store_true",
        help="colourblind- and greyscale-safe rendering: CVD-validated palette, "
             "plus hatches / marker shapes / dash patterns per technique. "
             "Writes to outputs/plots_accessible/.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.accessible:
        apply_accessible_style()
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Loading data from {DATA_CSV} …")
    df = load_data()
    print(f"  {len(df)} records  |  {df['circuit'].nunique()} circuits  |  "
          f"{df['technique'].nunique()} techniques\n")

    print("Generating plots …")
    plot_fidelity_bar(df)                        # 01
    plot_fidelity_heatmap(df)                    # 01b — same matrix, exact values
    plot_fidelity_heatmap(df, columns=techniques_by_mean_gain(df),
                          name="01c_fidelity_heatmap_gain_ordered.pdf")  # 01c
    plot_fidelity_delta_heatmap(df)              # 01d — change vs baseline
    # 02 removed — needs raw un-clipped mitigated value
    plot_quantum_classical_breakdown(df)         # 03 — Q vs C time breakdown per technique
    plot_runtime_scaling_gatecounts(df)          # 04 — runtime vs gate count
    plot_runtime_scaling_qubits(df)              # 05 — runtime vs qubit count (contrast)
    plot_zne_mitiq_time_scaling(df)              # 06 — ZNE Mitiq time components
    plot_zne_ibm_vs_mitiq_fidelity(df)           # 07 — ZNE Qiskit vs Mitiq fidelity
    plot_pec_plateau(df)                         # 08 — PEC plateau + shot saturation
    plot_fidelity_vs_gate_count(df)              # 09 — fidelity vs gates vs qubits
    plot_quantum_time_estimation_discrepancy(df) # 10 — est vs actual quantum seconds
    plot_rem_vs_unmitigated(df)                  # 11 — REM sometimes worse
    # 12 removed — needs PEC noise overhead γ
    plot_fidelity_improvement_heatmap(df)        # 13 — Δ fidelity heatmap
    plot_cost_quality_pareto(df)                 # 14 — cost–quality Pareto
    plot_technique_radar(df)                     # 15 — radar per family
    plot_sampling_postprocessing_breakdown(df)   # 16 — sampling + post-processing breakdown
    # 17, 18 removed — need ibm_fez rows
    plot_qpu_seconds_per_technique(df)           # 19 — QPU seconds + overhead multiplier
    plot_hardware_error_vs_fidelity(df)          # 20 — CWA / ESP vs fidelity
    plot_workload_technique_resource_heatmap(df) # 21 — workload × technique QPU heatmap
    plot_shots_per_technique(df)                 # 22 — shots analysis
    # 23 removed — needs ibm_fez rows
    # 24 removed — superseded by the profiler dataset (plots 33, 34)
    plot_zne_comparison(df)                      # 25 — ZNE Qiskit vs Mitiq vs Unmitigated
    plot_shots_per_unit_time(df)                 # 26 — shots per QPU second
    plot_qpu_overhead_multiplier(df)             # 27 — QPU overhead multiplier
    plot_pna_config_tradeoff()                   # 28 — PNA truncation sweep
    plot_qubit_selection()                       # 29 — good vs bad qubit layout
    plot_classical_share(df)                     # 30 — classical share of a run
    plot_predictor_contrast(df)                  # 31 — gate count vs qubit count as predictor
    plot_pec_model_validity(df)                  # 32 — PEC (Mitiq) snapshot validity window
    plot_phase_kinds()                           # 33 — phase kinds + wall-time composition
    plot_parallel_headroom()                     # 34 — cores kept busy vs phase duration
    plot_cost_versus_quality(df)                 # 36 — fidelity against each cost axis
    plot_resource_bill(df)                       # 37 — absolute resource bill (Finding 4)
    plot_phase_profile()                         # 38 — per-phase resource profile (Finding 5)
    write_phase_profile_table()                  # table — same data as 38 (Finding 5)
    plot_phase_predictors(df)                    # 39 — size predictors per phase (Finding 6)
    write_phase_predictor_table(df)              # table — exponents + held-out errors (Finding 6)

    print(f"\nDone. All plots written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
