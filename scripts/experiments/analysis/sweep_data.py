#!/usr/bin/env python3
"""Loading and derived quantities for an SQD shot sweep.

A sweep directory is what ``sqd_shot_sweep.sh`` writes: one batch per shot
budget, each holding a per-backend summary CSV and one directory per run::

    <sweep>/<timestamp>_<shots>shots/<backend>/<instance>_<strategy>_run<n>/

This module turns that tree into a single DataFrame and attaches the quantities
the summary CSV does not record - chiefly how much of the *reference* ground
state each run's subspace actually spans, which is what predicts the energy
error. Both analysis scripts in this directory import from here.
"""

import json
import re

from pathlib import Path

import numpy as np
import pandas as pd

# --- Loading --------------------------------------------------------------


def load_summary(sweep_dir):
    """Concatenate the per-batch summary CSVs into one frame, one row per run.

    Only the batch-level CSV is read; each backend directory carries a copy of
    the same rows, and globbing both would double every run.
    """

    sweep_dir = Path(sweep_dir)
    files = sorted(sweep_dir.glob("*/sqd_layout_summary_*shots.csv"))

    if not files:
        raise FileNotFoundError(f"no batch summary CSVs under {sweep_dir}")

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.sort_values(["shots", "strategy", "repeat"]).reset_index(drop=True)


def run_directories(sweep_dir):
    """Map (shots, backend, instance, strategy, repeat) -> run directory.

    The identity fields come out of each result JSON rather than the directory
    name, so an instance whose name contains an underscore cannot confuse the
    parse. Only the shot budget is taken from the batch directory, where the
    sweep script puts it.
    """

    index = {}

    for path in sorted(Path(sweep_dir).glob("*/*/*/sqd_ibm_result.json")):
        match = re.search(r"_(\d+)shots", path.parts[-4])

        if not match:
            continue

        data = json.loads(path.read_text())
        key = (int(match.group(1)), path.parts[-3], data["instance"],
               data["layout_strategy"], data["repeat"])
        index[key] = path.parent

    return index


def load_sci_state(run_dir):
    """Return (amplitudes, alpha strings, beta strings) for one run.

    ``amplitudes`` is the SCI eigenvector on the run's own subspace, shaped
    (len(alpha), len(beta)).
    """

    with np.load(Path(run_dir) / "sci_state.npz", allow_pickle=True) as z:
        return z["amplitudes"], list(z["ci_strs_a"]), list(z["ci_strs_b"])


# --- Reference state ------------------------------------------------------


# Where instances live. Generator v3 ships `<name>.fciref.npz` beside each one:
# the exact ground state of the sector, which is a far better reference than
# anything a sweep can bootstrap from itself.
INSTANCE_DIR = Path(__file__).resolve().parents[3] / "experiments" / "sqd"


def reference_weights(sweep_dir, df, instance_dir=INSTANCE_DIR):
    """Determinant weights of the exact ground state.

    Prefers the reference vector the instance ships (`<name>.fciref.npz`, from
    generator v3 onward). Falls back to lifting the eigenvector out of any run
    whose subspace spanned the whole sector, which is exact for the same reason
    - a subspace containing every determinant is the full sector - but is only
    available when some run saturated.

    That fallback is precisely what fails on a well-designed sweep. Saturation
    is the failure mode the experiment is trying to avoid: it means the sector
    was small enough for random sampling to enumerate, which is what made the
    19 Aug h6 result uninterpretable. So the reference had to stop coming from
    the data being analysed.

    Returns (weights, alpha strings, beta strings), weights normalised to 1.
    """

    instance = str(df.instance.iloc[0])
    shipped = Path(instance_dir) / f"{instance}.fciref.npz"

    if shipped.exists():
        with np.load(shipped) as data:
            amplitudes = np.asarray(data["ci_vector"], dtype=float)
            alpha = np.asarray(data["ci_strs_a"])
            beta = np.asarray(data["ci_strs_b"])
        weights = amplitudes ** 2
        return weights / weights.sum(), alpha, beta

    saturated = df[df.subspace_dimension >= df.sector_dimension]

    if saturated.empty:
        raise ValueError(
            f"no reference vector at {shipped}, and no run spanned the full "
            "sector, so this sweep carries no exact reference state. "
            "Regenerate the instance with scripts/gen_sqd_programs.py (v3+) to "
            "ship one alongside it.")

    index = run_directories(sweep_dir)
    row = saturated.iloc[0]

    # Indexed by label, not attribute: a Series exposes .repeat as a method, so
    # row.repeat would silently hand back a bound method instead of the column.
    run_dir = index[(row["shots"], row["backend"], row["instance"],
                     row["strategy"], row["repeat"])]

    amplitudes, alpha, beta = load_sci_state(run_dir)
    amplitudes = amplitudes / np.linalg.norm(amplitudes)

    return amplitudes ** 2, alpha, beta


def mixed_baseline(df):
    """Survival fraction expected from uniformly random bitstrings.

    Postselection keeps a shot when it lands in the (n_alpha, n_beta) sector,
    so a maximally mixed state survives at |sector| / 2**n_qubits. This is the
    floor every survival number in the sweep has to be read against.
    """

    sector = int(df.sector_dimension.iloc[0])
    qubits = int(df.num_qubits.iloc[0])

    return sector / 2 ** qubits


# --- Derived per-run quantities -------------------------------------------


def augment(df, sweep_dir):
    """Attach the columns the summary CSV does not record.

    Adds, per run:

    ``captured_weight``   share of the reference ground state the run's
                          subspace spans - the quantity that actually predicts
                          the energy error
    ``n_alpha``           distinct alpha strings collected (the subspace is
                          spin-symmetrised, so dimension is this squared)
    ``has_dominant``      whether the largest-weight alpha string was collected
    ``missing_alpha``     the alpha strings that were not
    """

    weights, ref_alpha, ref_beta = reference_weights(sweep_dir, df)
    index = run_directories(sweep_dir)

    alpha_pos = {s: i for i, s in enumerate(ref_alpha)}
    beta_pos = {s: i for i, s in enumerate(ref_beta)}
    dominant = ref_alpha[int(np.argmax(weights.sum(axis=1)))]

    captured, n_alpha, has_dominant, missing = [], [], [], []

    for row in df.itertuples():
        run_dir = index[(row.shots, row.backend, row.instance, row.strategy, row.repeat)]
        _, alpha, beta = load_sci_state(run_dir)

        rows = [alpha_pos[s] for s in alpha if s in alpha_pos]
        cols = [beta_pos[s] for s in beta if s in beta_pos]

        captured.append(float(weights[np.ix_(rows, cols)].sum()))
        n_alpha.append(len(alpha))
        has_dominant.append(dominant in set(alpha))
        missing.append([s for s in ref_alpha if s not in set(alpha)])

    out = df.copy()
    out["captured_weight"] = captured
    out["n_alpha"] = n_alpha
    out["has_dominant"] = has_dominant
    out["missing_alpha"] = missing

    return out


def alpha_marginals(weights, alpha_strings):
    """Weight carried by each alpha string, summed over its beta partners."""

    return {s: float(w) for s, w in zip(alpha_strings, weights.sum(axis=1))}


def as_bits(string, norb):
    """Format a CI string as an occupation bitstring, e.g. 7 -> '000111'."""

    return format(int(string), f"0{norb}b")
