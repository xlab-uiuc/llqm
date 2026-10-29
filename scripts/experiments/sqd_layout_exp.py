"""
SQD qubit-mapping experiment.

A variant of ``motivational_exp.py`` that runs *only* the SQD arm, but runs each
instance several times over on deliberately different sets of physical qubits:
the best-calibrated connected patch the device has, the worst-calibrated one,
and (as a control) whatever the transpiler picks on its own.

The question it answers is why so few SQD samples survive ``(n_alpha, n_beta)``
postselection. Survival is a product of per-shot bit-flip probabilities, so if
the mapping is what is hurting us, moving the same circuit from the worst
qubits to the best ones should move survival by a large, systematic factor. If
best and worst land on top of each other, the mapping is exonerated and the
loss is coming from somewhere else (circuit depth, the ansatz's two-qubit
count, or simply the width of the sector).

Everything else - instance discovery, the result JSON schema, the profiler
hooks - is kept identical to ``motivational_exp.py`` so the outputs of the two
scripts are directly comparable and both feed ``scripts/plot_sqd.py``
unchanged. Results land in

    <output-dir>/<timestamp>_<shots>shots/<backend>/<instance>_<strategy>/sqd_ibm_result.json

with a ``layout`` block recording which physical qubits were used and how noisy
they are, plus a per-backend ``sqd_layout_summary_<shots>shots.{json,csv}``
holding one row per (instance, strategy) run for plotting. The shot budget is
in the batch and summary names so a sweep over budgets
(``scripts/experiments/sqd_shot_sweep.sh``) is readable on disk.

Typical use, against a locally simulated device (no queue time, no API key):

    python scripts/experiments/sqd_layout_exp.py --fake --backend-name fake_fez \
        --instances h10_r0.95_n20 beh2_4e5o_n10 --sqd-shots 8192
"""

import argparse
import csv
import json
import logging
import os
import pathlib
import time
from datetime import datetime

import jsonpickle
import numpy as np

from qem_profiler.backends.ibm import IBMBackendProvider
from qem_profiler.profiler.profile import ResourceProfiler, load_defaults
from qem_profiler.techniques.sqd.ibm import SQD_IBM
from qem_profiler.techniques.sqd.ideal import SQD_Ideal
from qem_profiler.techniques.sqd.uniform import SQD_Uniform
from qem_profiler.utils.config import (
    BackendConfig,
    BackendType,
    ProblemConfig,
    QEMProvider,
    QEMTechnique,
    REMConfig,
    TechniqueConfig,
    WorkloadType,
)
from qem_profiler.utils.qubit_selection import (
    extract_device_errors,
    score_layout,
    select_layouts,
    select_layouts_for_circuit,
)
from qem_profiler.workloads.applications.sqd import SQDGenerator, discover

logger = logging.getLogger(__name__)

###
# Circuit Generation Parameters
###

# Directory of SQD instances. SQD needs a Hamiltonian alongside the circuit, so
# its problems are (.qasm, .ham.json) pairs rather than bare QASM files.
sqd_problems_dir = "experiments/sqd"

###
# Qubit Mapping Parameters
###

# Which patches of the device to run each instance on. "default" is the
# control: no initial_layout, the transpiler's own choice - i.e. exactly what
# motivational_exp.py does today.
#
# "uniform" is not a patch at all: it runs no circuit and draws bitstrings from
# a uniform distribution, then pushes them through the identical postselection
# and solver. It is the null, run as an arm. Without it a sweep's headline
# numbers - survival, subspace dimension, energy - have no scale: a 9.4%
# survival and an exact FCI energy both look like the method working until the
# same table shows random bitstrings doing as well. See
# qem_profiler.techniques.sqd.uniform.
UNIFORM_STRATEGY = "uniform"

# "ideal" is not a patch either, and is the other half of the same argument. It
# runs the instance's circuit on a noiseless statevector simulator - no noise
# model, no coupling map, no routing - and pushes those shots through the same
# postselection and solver. Where "uniform" is the floor, this is the ceiling,
# and a hardware arm only becomes interpretable between the two: sitting on the
# floor means nothing until the ceiling is known to be somewhere else. On the
# 19 Aug ibm_fez sweep every hardware arm matched the null on every test, but
# the circuits had an expected success probability of 8.7e-4, so "SQD's premise
# fails here" and "this device cannot run this circuit" fit the data equally
# well and no arm could separate them. See qem_profiler.techniques.sqd.ideal.
IDEAL_STRATEGY = "ideal"

# The two reference arms, neither of which is a qubit patch and neither of which
# costs QPU time. Grouped because every place that special-cases one of them
# special-cases both.
# The in-sector null, as its own arm rather than a mode switch on the one
# above. These are two different classical competitors and an experiment needs
# both in the same sweep:
#
#   uniform         draws over all 2^n and is the *naive* null - it spends most
#                   of its shots leaking out of the sector, which is only a fair
#                   comparison if you believe a classical sampler is obliged to
#                   imitate the device's leakage. It is not.
#   uniform-sector  draws inside (n_alpha, n_beta) directly, so every shot
#                   survives. This is the null that actually competes: the
#                   electron counts are not privileged information, since SQD's
#                   own postselection step already requires them.
#
# On h10_local_nr1 at 400 shots the two land at 0.007 and 0.990 captured weight
# against the device's 0.930 - i.e. they answer opposite questions, and running
# only the first overstates the device by two orders of magnitude.
#
# `--uniform-mode` still sets the mode for the plain "uniform" arm, so existing
# sweeps reproduce; this arm pins sector regardless.
UNIFORM_SECTOR_STRATEGY = "uniform-sector"

REFERENCE_STRATEGIES = (UNIFORM_STRATEGY, UNIFORM_SECTOR_STRATEGY,
                        IDEAL_STRATEGY)

# Arms served by the uniform sampler, whichever distribution they draw from.
UNIFORM_ARMS = (UNIFORM_STRATEGY, UNIFORM_SECTOR_STRATEGY)

all_layout_strategies = ["best", "worst", "default",
                         UNIFORM_STRATEGY, UNIFORM_SECTOR_STRATEGY,
                         IDEAL_STRATEGY]

default_layout_strategies = ["best", "worst", "default",
                             UNIFORM_STRATEGY, UNIFORM_SECTOR_STRATEGY,
                             IDEAL_STRATEGY]

# Weight on the two-qubit (coupling) term when scoring a candidate patch,
# relative to the per-qubit readout + single-qubit terms. 1.0 counts each
# spanning-tree coupling once, like one entangling gate per edge.
default_two_qubit_weight = 1.0

###
# Resource Profiling Parameters
###

# Sampling interval in seconds
profiler_interval_s = 1.0
# Directory to store profiling CSV files
profiler_output_dir_base = "out"
# Enable/disable specific collectors
profiler_use_perf = True
profiler_use_pcm = True
profiler_use_gpu = True

###
# Backend Configuration
###

# Name of the backend to execute on
backends = ["ibm_kingston", "ibm_fez", "ibm_marrakesh"]

apikey_file = "apikey.json"

###
# Temporary global variables
###

profiler: ResourceProfiler = ResourceProfiler()
working_dir: str = ""


def stop_profile(*args, **kwargs):
    """
    Stops the profiler operation and moves the CSV file to the final location
    with a name that reflects the parameters of the experiment.
    """

    global profiler

    logger.warning("Stopping profiler...")

    profiler.stop()


def start_profile_sqd(strategy: str, shots: int):
    """
    Starts a profiler operation in the background.

    The strategy and the shot budget are baked into the CSV name so the
    profiles of runs on different qubit patches, or at different budgets, do
    not overwrite each other.
    """

    global profiler, working_dir

    final_csv_name = f"sqd_layout_exp_sqd_{strategy}_{shots}shots.csv"

    profiler = ResourceProfiler(
        interval_s=profiler_interval_s,
        output=final_csv_name,
        output_dir=working_dir,
        pid=os.getpid(),
        include_children=True,
    )
    load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm, use_gpu=profiler_use_gpu)

    logger.info("Starting SQD profiler in background...")

    profiler.start_background()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run SQD over deliberately good and bad qubit mappings."
    )
    parser.add_argument("--api-file", type=str, default=apikey_file, help="File containing the API key for IBM Quantum Cloud.")
    parser.add_argument("--output-dir", type=str, default=profiler_output_dir_base, help="Directory to store results and profiling CSV files.")
    parser.add_argument("--sqd-path", type=str, default=sqd_problems_dir, help="Directory of SQD instances (.ham.json sidecars with their .qasm circuits).")
    parser.add_argument("--sqd-shots", type=int, default=8192, help="Shots per SQD run; this is the sampling budget that determines the subspace size.")
    parser.add_argument("--instances", type=str, nargs="*", default=None, help="Only run instances whose name contains one of these substrings (default: all discovered).")
    parser.add_argument("--layouts", type=str, nargs="+", default=default_layout_strategies, choices=all_layout_strategies, help="Which qubit patches to run each instance on. 'uniform' is not a patch: it is the classical null, drawing bitstrings uniformly and running no circuit, and it costs no QPU time.")
    parser.add_argument("--uniform-mode", type=str, default="full", choices=["full", "sector"], help="Distribution for the 'uniform' control arm. 'full' draws over all 2^n bitstrings and so reproduces the survival fraction too; 'sector' draws only in-sector strings, isolating subspace growth from leakage.")
    parser.add_argument("--uniform-seed", type=int, default=0, help="Base RNG seed for the 'uniform' control arm. The repeat index is added to it, so repeats differ and the sweep as a whole reproduces.")
    parser.add_argument("--ideal-seed", type=int, default=0, help="Base RNG seed for the 'ideal' reference arm. The repeat index is added to it, exactly as for the uniform control.")
    parser.add_argument("--config-recovery", action="store_true", default=False, help="Repair out-of-sector samples with self-consistent configuration recovery (S-CORE) instead of discarding them. Applied to every arm, including the classical controls: recovery emits in-sector configurations from any input, so giving it only to the device would be comparing a postprocessed device against unpostprocessed nulls.")
    parser.add_argument("--recovery-iterations", type=int, default=5, help="Recovery iterations past the seed solve. Iteration 0 is plain postselection, so the unrecovered control for every run is the first entry of its own trace.")
    parser.add_argument("--recovery-batches", type=int, default=1, help="Batches per recovery iteration. The default of 1 means no subsampling, which keeps the comparison about recovery rather than about batching.")
    parser.add_argument("--recovery-samples-per-batch", type=int, default=None, help="Configurations per recovery batch. Unset sends every recovered configuration to the solver.")
    parser.add_argument("--recovery-seed", type=int, default=0, help="Base seed for the recovery repair rule; the repeat index is added to it.")
    parser.add_argument("--recovery-mode", type=str, default="occupancy", choices=["occupancy", "flat"], help="Where the repair rule gets its occupancies. 'occupancy' is S-CORE proper, guided by the previous solve. 'flat' is the ablation: the prior is pinned at the naive filling ratio and never updated, so the Hamming weight is repaired at random. The difference between the two is the value of the occupancy information and nothing else.")
    parser.add_argument("--two-qubit-weight", type=float, default=default_two_qubit_weight, help="Weight of the coupling error term when scoring candidate qubit patches.")
    parser.add_argument("--max-edge-error", type=float, default=None, help="Exclude couplings whose 2q error exceeds this from qubit selection. Devices carry a few effectively dead couplings that otherwise dominate the 'worst' patch; try 0.1 to keep that arm to plausible hardware.")
    parser.add_argument("--seed-transpiler", type=int, default=0, help="Transpiler seed. Fixed so the routed circuit that --layout-selection circuit scored is the one that runs.")
    parser.add_argument("--layout-selection", type=str, default="circuit", choices=["circuit", "patch"], help="'circuit' picks best/worst by the ESP of the routed circuit (select_layouts_for_circuit); 'patch' by the circuit-independent patch score alone.")
    parser.add_argument("--max-layout-candidates", type=int, default=None, help="Proxy-ranked patches tried per strategy under --layout-selection circuit (default: all).")
    parser.add_argument("--optimization-level", type=int, default=0, choices=[0, 1, 2, 3], help="Qiskit transpiler optimization level. The default of 0 matches motivational_exp.py, where the 'default' arm is the trivial layout (physical qubits 0..n-1); levels 2 and 3 bring in Qiskit's own noise-aware layout, which makes the control arm a real competitor rather than a fixed choice.")
    parser.add_argument("--repeats", type=int, default=1, help="Repeat each (instance, layout) run this many times; survival is a sampled statistic and benefits from more than one run.")
    parser.add_argument("--real", action="store_true", default=False, help="Running on real QPUs instead of simulation.")
    parser.add_argument("--fake", action="store_true", default=False, help="Run on a local FakeBackend. Noisy, needs no IBM account or API key, and consumes no queue time.")
    parser.add_argument("--backend-name", type=str, default="", help="Name of the backend to execute on.")
    parser.add_argument("--profile", action="store_true", default=False, help="Run the resource profiler alongside each SQD run (off by default: this experiment measures survival, not resource use).")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()


def summary_row(
    instance_name: str,
    backend_name: str,
    strategy: str,
    repeat: int,
    layout,
    data: dict,
) -> dict:
    """One flat record per run, for the summary CSV / JSON."""

    postselection = data.get("postselection") or {}
    metrics = ((data.get("layout") or {}).get("metrics")) or {}
    realized = data.get("realized_patch") or {}
    times = data.get("execution_time_milestones") or {}
    overlap = data.get("reference_overlap") or {}
    recovery = data.get("configuration_recovery") or {}

    # The energy the same shots would have given without the repair step.
    # Iteration 0 of the recovery loop is plain postselection by construction,
    # so this is a genuine paired control rather than a second run.
    trace = recovery.get("trace") or []
    recovery_seed_energy = trace[0].get("energy") if trace else None

    # Survival against the only baseline that makes it readable.
    #
    # Postselection keeps the sector's share of *any* distribution, so a raw
    # survival fraction is a statement about |sector| / 2^n before it is a
    # statement about the device. On h6 that baseline is 400/4096 = 9.77%,
    # and a measured 9.449% - which reads like a weak signal - is an
    # enrichment of 0.97x, i.e. very slightly worse than random. Every
    # instance has its own baseline, so normalising costs nothing and the
    # null becomes visible in the column itself.
    survival = postselection.get("survival_fraction")
    baseline = postselection.get("random_baseline")
    enrichment = None
    if survival is not None and baseline:
        enrichment = survival / baseline

    # How much of the electron-number sector the sampled subspace spans. This
    # is what decides whether the energy can say anything about the layout at
    # all: SQD's subspace is the *product* of the unique alpha and beta strings
    # sampled, so on a small instance a hundred surviving shots routinely cover
    # the whole sector. Diagonalizing the whole sector is exact FCI by
    # construction, and every arm then returns the identical energy no matter
    # how noisy its qubits were. Saturated coverage means: read survival, not
    # energy error.
    sector_dimension = (data.get("reference") or {}).get("sector_dimension")
    subspace_dimension = (data.get("eigen") or {}).get("subspace_dimension")
    subspace_coverage = None
    if sector_dimension and subspace_dimension:
        subspace_coverage = subspace_dimension / sector_dimension

    return {
        "backend": backend_name,
        "instance": instance_name,
        "strategy": strategy,
        "repeat": repeat,
        "status": data.get("status", "ok"),
        "num_qubits": data.get("num_qubits"),
        "shots": data.get("shots"),
        # Carried per row rather than left in run_config.json alone, so a
        # summary from one batch stays comparable when it is concatenated with
        # summaries taken at other optimization levels.
        "optimization_level": data.get("optimization_level"),
        # The ansatz depth axis. An n_reps ladder is the lever for getting
        # circuit ESP off the floor, so the rung has to travel in the row
        # rather than being recoverable only by parsing the instance name.
        "n_reps": (data.get("ansatz") or {}).get("n_reps"),
        "interaction_pairs": (data.get("ansatz") or {}).get("interaction_pairs"),
        "ansatz_two_qubit_gates": (data.get("ansatz") or {}).get("two_qubit_gates"),
        # When the run happened. Shot budget was fully confounded with
        # wall-clock time in the 19 Aug sweep - batches ran in ascending order
        # over 20 minutes - so any apparent shot effect was equally consistent
        # with calibration drift. Randomising the batch order breaks the
        # confound; recording the timestamp is what lets it be *tested*.
        "started_at": data.get("started_at"),
        # Null on the hardware arms; set on the classical control.
        "uniform_mode": (data.get("uniform_control") or {}).get("mode"),
        "uniform_seed": (data.get("uniform_control") or {}).get("seed"),
        # Null everywhere except the ideal reference arm.
        "ideal_seed": (data.get("ideal_reference") or {}).get("seed"),
        # The patch that was asked for, and how the calibration data scored it.
        "requested_qubits": (
            " ".join(str(q) for q in layout.qubits) if layout else ""
        ),
        "patch_esp": layout.expected_success_probability if layout else None,
        "patch_score": layout.score if layout else None,
        "mean_readout_error": layout.mean_readout_error if layout else None,
        "max_readout_error": layout.max_readout_error if layout else None,
        "mean_single_qubit_error": layout.mean_single_qubit_error if layout else None,
        "mean_two_qubit_error": layout.mean_two_qubit_error if layout else None,
        # The same patch metric applied to the qubits the circuit actually ran
        # on. Unlike the columns above it is populated for every arm, so the
        # transpiler's own layout can be compared against the chosen ones.
        # ESP and score are one quantity in two forms: ESP = exp(-score).
        "realized_patch_esp": realized.get("expected_success_probability"),
        "realized_patch_score": realized.get("score"),
        "realized_mean_readout_error": realized.get("mean_readout_error"),
        "realized_max_readout_error": realized.get("max_readout_error"),
        "realized_mean_two_qubit_error": realized.get("mean_two_qubit_error"),
        # The layout that was actually executed, scored gate-by-gate after
        # routing. This is the number to trust when the two disagree.
        "final_qubits": " ".join(
            str(q) for q in ((data.get("layout") or {}).get("final") or [])
        ),
        "circuit_esp": metrics.get("expected_success_probability"),
        "circuit_weighted_avg_error": metrics.get("circuit_weighted_avg_error"),
        "circuit_depth": (data.get("layout") or {}).get("depth"),
        # What we came for.
        "survival_fraction": survival,
        # |sector| / 2^n: what a uniformly random bitstring achieves, and the
        # scale `survival_fraction` has to be read on.
        "random_baseline": baseline,
        # survival / baseline. 1.0 is "indistinguishable from random"; this is
        # the number to plot and the number to report.
        "survival_enrichment": enrichment,
        "kept": postselection.get("kept"),
        "unique_kept": postselection.get("unique_kept"),
        "subspace_dimension": subspace_dimension,
        "sector_dimension": sector_dimension,
        # Dimensional coverage. Retained for continuity with earlier sweeps,
        # but it is the *wrong* diagnostic and `captured_weight` below is the
        # right one: on h6 this called a 361-dimensional subspace "90% covered"
        # while it was missing 92% of the ground state, because one determinant
        # carries 90.3% of the wavefunction and 390 of them share 2.5%.
        # Measured across the 19 Aug sweep it barely correlated with energy
        # error (Spearman -0.36, p = 0.11) where captured weight correlated at
        # -0.99 over two decades.
        "subspace_coverage": subspace_coverage,
        # The share of the exact ground state the sampled subspace spans. None
        # when the instance ships no reference CI vector.
        "captured_weight": overlap.get("captured_weight"),
        "unspanned_weight": overlap.get("unspanned_weight"),
        # Losing the dominant determinant is the single largest failure mode a
        # run has - on h6 it is a 0.54 Ha error by itself, and it accounted for
        # the entire spread of the 19 Aug sweep - so it gets its own column
        # rather than being left implicit in the weight.
        "dominant_determinant_captured": overlap.get("dominant_determinant_captured"),
        "dominant_determinant_weight": overlap.get("dominant_determinant_weight"),
        # Two different things, kept apart because conflating them is easy and
        # wrong. `ansatz_fci_overlap` is |<FCI|ansatz>|^2, ansatz quality as a
        # wavefunction; `ansatz_support_captured_weight` is roughly the
        # reference weight a run sampling the *ideal* state reaches.
        #
        # Neither bounds `captured_weight` above. Spanning a determinant is a
        # yes/no question, so an ansatz with 0.87 overlap yields a subspace
        # holding 0.997 of the ground-state weight - measured on
        # h10_local_nr1, which also exceeded its own 0.970 reach estimate
        # because noise broadens the sampled support. Read captured weight
        # against these as a scale, not as a limit, and do not treat it as a
        # quality score: the uniform control reaches ~1.0 on these instances
        # whenever it catches the dominant determinant.
        #
        # Both are properties of the instance, not of the run, and are constant
        # down a repeat group. They travel per row so a concatenated sweep over
        # several n_reps rungs stays self-describing.
        "ansatz_fci_overlap": (data.get("state") or {}).get("fci_overlap"),
        "ansatz_support_captured_weight": (
            (data.get("state") or {}).get("support_captured_weight")),
        # True when the samples spanned the entire sector, i.e. the energy is
        # exact FCI regardless of the layout and carries no signal here.
        "subspace_saturated": (
            None if subspace_coverage is None else subspace_coverage >= 0.999
        ),
        "sqd_energy": data.get("sqd_energy"),
        "reference_energy": data.get("reference_energy"),
        "energy_error": data.get("energy_error"),
        "below_reference": data.get("below_reference"),
        # Null unless --config-recovery was given. `recovery_energy_error` and
        # `energy_error` above are then the same quantity with and without the
        # repair step, on the same shots: iteration 0 of the trace is plain
        # postselection, so every recovered run carries its own control and the
        # two columns can be differenced row by row.
        "recovery_iterations": recovery.get("iterations_run"),
        "recovery_best_iteration": recovery.get("best_iteration"),
        # What the survival fraction became. Recovery repairs rather than
        # discards, so this is normally 1.0 and `survival_fraction` above stays
        # the untouched measurement of what the device did.
        "recovery_recovered_weight": recovery.get("recovered_weight"),
        "unrecovered_energy": recovery_seed_energy,
        "unrecovered_energy_error": (
            None if recovery_seed_energy is None
            or data.get("reference_energy") is None
            else recovery_seed_energy - data["reference_energy"]
        ),
        "quantum_time_s": times.get("quantum_execution_time"),
        # Disjoint: the selected-CI solves, and the recovery repair step (null
        # without --config-recovery). `postprocessing_time_s` spans both.
        "diagonalization_time_s": times.get("diagonalization_time"),
        "recovery_time_s": times.get("configuration_recovery_time"),
        "postprocessing_time_s": times.get("postprocessing_time"),
        "total_time_s": times.get("total"),
    }


def write_summary(rows: list[dict], directory: pathlib.Path, name: str) -> None:
    """Write the collected rows as both JSON and CSV."""

    if not rows:
        return

    with open(directory / f"{name}.json", "w") as f:
        json.dump(rows, f, indent=4)

    with open(directory / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.warning(f"Wrote summary for {len(rows)} run(s) to {directory / name}.*")


def log_comparison(instance_name: str, rows: list[dict]) -> None:
    """Print the survival numbers for one instance, side by side."""

    logger.warning(f"--- {instance_name}: survival by qubit patch ---")
    for row in rows:
        survival = row["survival_fraction"]
        esp = row["circuit_esp"]
        enrichment = row["survival_enrichment"]
        captured = row["captured_weight"]
        logger.warning(
            "  %-8s run %d  survival=%-9s enrich=%-7s kept=%-6s "
            "circuit ESP=%-10s captured=%-9s qubits=%s",
            row["strategy"], row["repeat"],
            f"{survival:.4%}" if survival is not None else f"n/a ({row['status']})",
            # The headline. 1.00x is "no better than random bitstrings", and
            # seeing it here means the rest of the row cannot be read as a
            # property of the device.
            f"{enrichment:.3f}x" if enrichment is not None else "n/a",
            row["kept"] if row["kept"] is not None else "-",
            f"{esp:.4g}" if esp is not None else "n/a",
            f"{captured:.4%}" if captured is not None else "n/a",
            row["requested_qubits"] or row["final_qubits"] or "(no circuit)",
        )

    # The comparison the control exists to make, stated rather than left to be
    # noticed. If the hardware arms are not clear of the null there is nothing
    # in the rest of the sweep to interpret, and that should be visible while
    # the sweep is still running.
    control = [r for r in rows if r["strategy"] == UNIFORM_STRATEGY
               and r["survival_enrichment"] is not None]
    ideal = [r for r in rows if r["strategy"] == IDEAL_STRATEGY
             and r["survival_enrichment"] is not None]
    hardware = [r for r in rows if r["strategy"] not in REFERENCE_STRATEGIES
                and r["survival_enrichment"] is not None]

    if control and hardware:
        control_mean = sum(r["survival_enrichment"] for r in control) / len(control)
        hardware_mean = sum(r["survival_enrichment"] for r in hardware) / len(hardware)
        logger.warning(
            "  NULL: uniform control enrichment %.3fx vs hardware %.3fx. %s",
            control_mean, hardware_mean,
            "Hardware is not distinguishable from random bitstrings at this "
            "budget; survival, subspace dimension and energy below are "
            "properties of the sector, not of the device."
            if abs(hardware_mean - control_mean) < 0.1
            else "Hardware is clear of the null - the sweep has signal to "
                 "compare arms with.",
        )

        # Where the hardware sits *between* the two reference arms, which is the
        # only framing in which "hardware matches the null" is interpretable.
        # Captured ground-state weight is the axis, not survival: survival is
        # bounded by the sector and so compresses the ceiling into the floor,
        # while captured weight is what the subspace is actually for.
        if ideal:
            def mean_captured(subset):
                vals = [r["captured_weight"] for r in subset
                        if r["captured_weight"] is not None]
                return sum(vals) / len(vals) if vals else None

            floor, roof = mean_captured(control), mean_captured(ideal)
            measured = mean_captured(hardware)

            if None not in (floor, roof, measured):
                span = roof - floor
                # How far the device carried the subspace from "no information"
                # to "everything the ansatz has". Undefined when the two
                # references coincide, which is itself the finding: an instance
                # whose ansatz does no better than random needs no device to
                # explain a null.
                logger.warning(
                    "  SPAN: captured weight - uniform floor %.4f, ideal "
                    "ceiling %.4f, hardware %.4f. %s",
                    floor, roof, measured,
                    "The two reference arms coincide, so this instance cannot "
                    "distinguish a failing device from an ansatz with nothing "
                    "to offer at this budget - lower --sqd-shots or pick an "
                    "instance whose sector random sampling cannot enumerate."
                    if abs(span) < 0.05 else
                    f"Hardware recovered {100 * (measured - floor) / span:.1f}% "
                    "of the distance between them; a null here is a statement "
                    "about the device, because the ceiling is elsewhere.",
                )

        # The competitor that actually matters. The floor above draws over all
        # 2^n and mostly measures leakage; this one draws inside the sector at
        # the same shot count, which is what a classical method would really
        # do. On h10_local_nr1 at 400 shots it beat the device 0.990 to 0.930
        # and reached a 10x better energy, so a sweep that reports only the
        # naive floor overstates the device by two orders of magnitude.
        #
        # Median, not mean: near the crossover this arm is bimodal - it either
        # collects the string carrying most of the ground state or it does not
        # - and a mean over that lottery understates it while hiding that the
        # spread, not the average, is what separates it from the device.
        in_sector = [r for r in rows
                     if r["strategy"] == UNIFORM_SECTOR_STRATEGY
                     and r["captured_weight"] is not None]
        if in_sector and hardware:
            def med(subset, key="captured_weight"):
                vals = sorted(r[key] for r in subset if r[key] is not None)
                if not vals:
                    return None
                mid = len(vals) // 2
                return (vals[mid] if len(vals) % 2
                        else 0.5 * (vals[mid - 1] + vals[mid]))

            cls_med, dev_med = med(in_sector), med(hardware)
            cls_err, dev_err = med(in_sector, "energy_error"), med(hardware, "energy_error")
            if cls_med is not None and dev_med is not None:
                logger.warning(
                    "  COMPETITOR: in-sector uniform at the same budget - "
                    "captured %.4f vs device %.4f (median); energy %.4g vs "
                    "%.4g Ha. %s",
                    cls_med, dev_med, cls_err or float("nan"),
                    dev_err or float("nan"),
                    "The classical sampler wins here, so this budget is past "
                    "the crossover and the device has nothing to show."
                    if cls_med >= dev_med else
                    "The device is ahead at this budget - this is the side of "
                    "the crossover where the ansatz is worth running.",
                )

        # The other half of the null: an energy that matches the control is a
        # statement about the sector being enumerable, not about the ansatz.
        control_exact = [r for r in control if r["subspace_saturated"]]
        if control_exact:
            logger.warning(
                "  NULL: the uniform control spanned the full %s-dimensional "
                "sector in %d/%d draws, so exact energies in *any* arm at this "
                "budget are a coupon-collection result. Lower --sqd-shots, or "
                "move to an instance with more alpha strings.",
                control_exact[0]["sector_dimension"],
                len(control_exact), len(control),
            )

    # Energy error is only a measurement of the layout while the subspace is
    # still incomplete. Once every arm spans the whole sector they all return
    # the same exact eigenvalue -- identical to the last digit, because it is
    # literally the same matrix -- and reading that as "the mapping makes no
    # difference" would be backwards. Say so rather than leaving it to be
    # noticed in the summary.
    saturated = [row for row in rows if row["subspace_saturated"]]
    if saturated and len(saturated) == len([r for r in rows if r["status"] == "ok"]):
        # What makes a sector hard to exhaust is *not* its dimension. The
        # subspace is spin-symmetrised: every kept sample donates one alpha and
        # one beta string to a shared pool, and the dimension is the square of
        # how many distinct strings have been seen. So the coupon problem runs
        # over C(norb, n_alpha) strings, not over |sector| determinants, and
        # the budget that exhausts it grows with the square root of the
        # dimension. h6 has 400 determinants and 20 strings (~72 draws); h10
        # has 63,504 determinants and only 252 strings, which uniform sampling
        # exhausts in ~1,540 draws - about 10k shots at a 6% survival rate.
        # Picking an instance by sector dimension therefore overestimates its
        # resistance badly, and h10 is *not* the escape it looks like.
        num_strings = round((saturated[0]["sector_dimension"] or 0) ** 0.5)
        logger.warning(
            "  NOTE: every run spanned the full %s-dimensional sector, so the "
            "energy is exact FCI in all arms and cannot separate them. The "
            "layout signal is in survival/enrichment above. This sector is "
            "spanned by ~%d alpha strings, so uniform sampling collects it in "
            "roughly %d kept samples - pick an instance by its *string* count "
            "C(norb, n_alpha), not by sector dimension, or drop --sqd-shots "
            "below that threshold.",
            saturated[0]["sector_dimension"], num_strings,
            # Coupon collection over m strings takes m*H_m draws, and each kept
            # sample donates two.
            round(num_strings * sum(1 / i for i in range(1, num_strings + 1)) / 2),
        )


if __name__ == "__main__":

    # Parse command-line arguments
    args = parse_args()

    # Load the API key

    # A FakeBackend is built entirely from local calibration snapshots, so no
    # credentials are needed (and none should be required to run offline).
    if args.fake:
        token = None
        logger.info("Fake backend mode; skipping API key.")
    else:
        with open(args.api_file, "r") as f:
            data = json.load(f)

        token = data["apikey"]
        logger.info("API Key fetched successfully.")

    # Create the batch directory first; it will contain one subdirectory per
    # backend, and one per (instance, layout strategy) run below that.

    # The shot budget is in the batch name, not just in the files inside it. A
    # sweep over budgets (scripts/experiments/sqd_shot_sweep.sh) otherwise
    # produces a row of timestamps that can only be told apart by opening them,
    # and the budget is the one thing that differs between them.
    output_base_dir = (
        pathlib.Path(args.output_dir)
        / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.sqd_shots}shots"
    )

    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir, exist_ok=True)

    # Carried in the summary and log names as well, so files pulled out of
    # several batches into one folder stay distinguishable.
    summary_name = f"sqd_layout_summary_{args.sqd_shots}shots"

    # Set logging level based on verbose flag and configure file logging
    log_file = os.path.join(
        output_base_dir, f"sqd_layout_experiments_{args.sqd_shots}shots.log")
    log_level = logging.INFO if args.verbose else logging.WARNING

    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    logger.info(f"Logging to file: {log_file}")
    logger.info(f"Output directory: {output_base_dir}")

    # The knobs that change what the numbers mean (shots, optimization level,
    # which patches were run) recorded next to the results they produced.
    with open(output_base_dir / "run_config.json", "w") as f:
        json.dump(
            {k: v for k, v in vars(args).items() if k != "api_file"},
            f, indent=4,
        )

    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    ###
    # Backend Setup
    ###

    if args.backend_name:
        backends = [args.backend_name]

    all_rows: list[dict] = []

    for backend_name in backends:
        if args.fake:
            logger.warning("Fake backend mode enabled. Circuits will be executed on a local FakeBackend with no IBM account.")
            backend_type = BackendType.IBM.FAKE_IBM
        elif not args.real:
            logger.warning("Simulation mode enabled. Circuits will be executed on a local simulator instead of real QPUs.")
            backend_type = BackendType.IBM.AER_FROM_NOISE
        else:
            logger.warning("Real QPU mode enabled. Circuits will be executed on real quantum hardware.")
            backend_type = BackendType.IBM.REAL_IBM

        backend_config = BackendConfig(
            backend_name=backend_name,
            apikey=token,
            backend_type=backend_type,
            optimization_level=args.optimization_level,
            seed_transpiler=args.seed_transpiler,
            qubit_picking_strategy=",".join(args.layouts),
        )

        backend_info = IBMBackendProvider(backend_config).get_backend()
        logger.info(f"Backend Name: {backend_info.name}")


        ################################################################################################################
        ################################################################################################################
        ################################################################################################################


        ###
        # Device Calibration
        ###

        # Qubits are chosen from the device that actually supplies the noise.
        # For AER_FROM_NOISE that is `source_backend`, not the AerSimulator:
        # the simulator has neither a coupling map nor calibration data, but
        # its noise model is indexed by the source device's physical qubits, so
        # a patch chosen there is exactly the patch Aer will simulate.
        calibration_backend = backend_info.source_backend or backend_info.backend

        try:
            device_errors = extract_device_errors(calibration_backend)
            if args.max_edge_error is not None:
                device_errors = device_errors.drop_couplings_above(args.max_edge_error)
        except ValueError as exc:
            logger.warning(
                f"Cannot select qubits on {backend_name}: {exc} "
                "Falling back to the transpiler's own layout for every run."
            )
            device_errors = None

        backend_dir = output_base_dir / os.path.basename(backend_name)
        os.makedirs(backend_dir, exist_ok=True)

        if device_errors is not None:
            with open(backend_dir / "device_errors.json", "w") as f:
                json.dump(
                    {
                        "source": device_errors.source,
                        "num_qubits": device_errors.num_qubits,
                        "readout": {str(q): e for q, e in sorted(device_errors.readout.items())},
                        "single_qubit": {str(q): e for q, e in sorted(device_errors.single_qubit.items())},
                        "two_qubit": {f"{a}-{b}": e for (a, b), e in sorted(device_errors.two_qubit.items())},
                        "imputed_qubits": list(device_errors.imputed_qubits),
                    },
                    f, indent=4,
                )


        ################################################################################################################
        ################################################################################################################
        ################################################################################################################


        ##
        # SQD over each instance, on each qubit patch.
        #
        # SQD runs over its own instance set rather than QASM programs. It does
        # not measure a fixed observable: it samples computational-basis
        # configurations and diagonalizes a Hamiltonian in the subspace they
        # span, so each problem is a (circuit, Hamiltonian) pair that a bare
        # .qasm file cannot express. Instances come from
        # `scripts/gen_sqd_problems.py`.
        ##

        sqd_instances = discover(args.sqd_path)

        if args.instances:
            sqd_instances = [
                s for s in sqd_instances
                if any(pattern in s.name for pattern in args.instances)
            ]

        if not sqd_instances:
            logger.warning(
                f"No SQD instances found in {args.sqd_path}. "
                "Generate them with: python scripts/gen_sqd_problems.py"
            )

        backend_rows: list[dict] = []

        for sidecar in sqd_instances:

            instance_name = sidecar.name.replace(".ham.json", "")

            logger.warning(f"\n\n=== Running SQD for instance: {instance_name} ===")

            ###
            # Qubit Selection
            ###

            # SQDGenerator reads num_qubits from the sidecar, and sets
            # ideal_measurement_value to the exact ground-state energy in the
            # correct electron-number sector. No mirroring: a mirrored circuit
            # prepares |0..0>, whose sampled subspace holds no chemistry.
            sqd_problem_config = ProblemConfig(
                problem_type=WorkloadType.Application.SQD,
                shots=args.sqd_shots,
                generate_mirror=False,
            )

            probe_problem = SQDGenerator(
                config=sqd_problem_config, problem_file=str(sidecar)
            ).generate()
            instance_num_qubits = probe_problem.circuit.num_qubits

            # The patches are chosen once per instance and reused across
            # repeats, so every run of an instance on a given strategy sits on
            # exactly the same physical qubits.
            #
            # Neither reference arm touches the device, so both are held out of
            # qubit selection entirely and re-inserted afterwards - asking for a
            # patch for them would either fail or, worse, quietly succeed and
            # record a layout the run did not use.
            device_strategies = [s for s in args.layouts
                                 if s not in REFERENCE_STRATEGIES]

            if device_errors is None:
                layouts = {strategy: None for strategy in device_strategies}
            else:
                try:
                    if not device_strategies:
                        layouts = {}
                    elif args.layout_selection == "circuit":
                        layouts = select_layouts_for_circuit(
                            device_errors,
                            probe_problem.circuit,
                            calibration_backend,
                            device_strategies,
                            optimization_level=args.optimization_level,
                            seed_transpiler=args.seed_transpiler,
                            two_qubit_weight=args.two_qubit_weight,
                            max_candidates=args.max_layout_candidates,
                        )
                    else:
                        layouts = select_layouts(
                            device_errors,
                            instance_num_qubits,
                            device_strategies,
                            two_qubit_weight=args.two_qubit_weight,
                        )
                except ValueError as exc:
                    logger.warning(f"Skipping {instance_name}: {exc}")
                    continue

            for reference in REFERENCE_STRATEGIES:
                if reference in args.layouts:
                    layouts[reference] = None

            for strategy, layout in layouts.items():
                if layout is not None:
                    logger.warning(
                        "%s / %s patch: qubits=%s, patch ESP=%.4g, "
                        "mean readout=%.4g, mean 2q=%.4g",
                        instance_name, strategy, layout.qubits,
                        layout.expected_success_probability,
                        layout.mean_readout_error, layout.mean_two_qubit_error,
                    )

            instance_rows: list[dict] = []

            for strategy, layout in layouts.items():

                for repeat in range(args.repeats):

                    run_name = f"{instance_name}_{strategy}"
                    if args.repeats > 1:
                        run_name = f"{run_name}_run{repeat}"

                    # Kept at the same depth as motivational_exp.py's layout
                    # (<batch>/<backend>/<run>/) so scripts/plot_sqd.py reads
                    # these results without changes.
                    working_dir = str(backend_dir / run_name)

                    if not os.path.exists(working_dir):
                        os.makedirs(working_dir, exist_ok=True)

                    # Regenerated per run: `initial_layout` is written into
                    # extra_params, and a shared problem object would carry one
                    # strategy's patch into the next strategy's run.
                    sqd_problem = SQDGenerator(
                        config=sqd_problem_config, problem_file=str(sidecar)
                    ).generate()

                    if layout is not None:
                        sqd_problem.extra_params["initial_layout"] = layout.qubits

                    is_control = strategy in UNIFORM_ARMS
                    is_ideal = strategy == IDEAL_STRATEGY
                    is_reference = strategy in REFERENCE_STRATEGIES

                    if is_control:
                        # "uniform-sector" pins the distribution; plain
                        # "uniform" honours --uniform-mode so older sweeps
                        # reproduce unchanged.
                        sqd_problem.extra_params["uniform_mode"] = (
                            "sector" if strategy == UNIFORM_SECTOR_STRATEGY
                            else args.uniform_mode)
                        # Offset by the repeat so the repeats of a control are
                        # different draws rather than the same one N times -
                        # which would report a standard deviation of zero and
                        # look like a suspiciously stable arm. The two uniform
                        # arms are offset from each other as well, so the
                        # in-sector arm is not a filtered copy of the full one.
                        sqd_problem.extra_params["uniform_seed"] = (
                            args.uniform_seed + repeat
                            + (10_000 if strategy == UNIFORM_SECTOR_STRATEGY
                               else 0))

                    if is_ideal:
                        # Offset for the same reason. The ideal arm is a
                        # sampling arm too: the ansatz is not a computational
                        # basis state, so repeats of it differ, and on an
                        # instance with real support they differ meaningfully.
                        sqd_problem.extra_params["ideal_seed"] = (
                            args.ideal_seed + repeat)

                    if args.config_recovery:
                        # Applied to *every* arm, deliberately. Recovery emits
                        # in-sector configurations from whatever it is given,
                        # so on a sector small enough to enumerate it lowers
                        # the energy for reasons that have nothing to do with
                        # the device. Giving it only to the hardware arm would
                        # hand the device the benefit of a postprocessing step
                        # the classical controls were denied, and the resulting
                        # comparison would say nothing. See
                        # qem_profiler.techniques.sqd.recovery.
                        sqd_problem.extra_params["configuration_recovery"] = {
                            "iterations": args.recovery_iterations,
                            "num_batches": args.recovery_batches,
                            "samples_per_batch": args.recovery_samples_per_batch,
                            "repair_mode": args.recovery_mode,
                            # Same offsetting logic as the sampling arms: the
                            # repair rule is stochastic, so repeats must not
                            # share a seed.
                            "seed": args.recovery_seed + repeat,
                        }

                    source = ("the uniform control" if is_control
                              else "the ideal reference" if is_ideal
                              else "IBM")
                    logging.warning(
                        f"Running SQD with {source} on "
                        f"{instance_name} "
                        f"[{strategy}{'' if is_reference else ' qubits'}, "
                        f"repeat {repeat}] "
                        f"({sqd_problem.circuit.num_qubits} qubits, "
                        f"{args.sqd_shots} shots)..."
                    )

                    technique_config = TechniqueConfig(
                        technique=QEMTechnique.SQD,
                        provider=QEMProvider.Qiskit.SQD,
                        technique_config=None,
                        rem_config=REMConfig(
                            enabled=False,
                            technique=None
                        )
                    )

                    if args.profile:
                        start_profile_sqd(strategy, args.sqd_shots)

                    baseline_time = time.perf_counter()
                    started_at = datetime.now().isoformat(timespec="seconds")

                    failure = None
                    mitigated_result = None

                    # The control shares the postselection, the solver, the
                    # spin constraint and every metric with the hardware arm;
                    # only the source of the bitstrings differs. See
                    # qem_profiler.techniques.sqd.uniform.
                    runner = (SQD_Uniform if is_control
                              else SQD_Ideal if is_ideal
                              else SQD_IBM)

                    try:
                        mitigated_result = runner(backend_info, technique_config).run(sqd_problem)
                    except ValueError as e:
                        # Every shot leaking out of the sector is a result, not
                        # an error to be skipped over: on the worst patch it is
                        # the very outcome the experiment is looking for.
                        logger.warning(f"{run_name}: {e}")
                        failure = str(e)
                    finally:
                        stop_time = time.perf_counter() - baseline_time
                        if args.profile:
                            stop_profile()

                    if failure is not None:
                        data = {
                            "instance": instance_name,
                            "layout_strategy": strategy,
                            "repeat": repeat,
                            "status": "no_survivors",
                            "error": failure,
                            "num_qubits": instance_num_qubits,
                            "shots": args.sqd_shots,
                            "optimization_level": args.optimization_level,
                            "seed_transpiler": args.seed_transpiler,
                            "layout": {
                                "requested": layout.qubits if layout else None,
                                "final": None,
                                "metrics": None,
                            },
                            "patch": layout.to_dict() if layout else None,
                            "started_at": started_at,
                            "ansatz": sqd_problem.extra_params.get("ansatz"),
                            "postselection": {
                                "shots": args.sqd_shots,
                                "kept": 0,
                                "survival_fraction": 0.0,
                                # Carried even here, so a total wipeout reports
                                # an enrichment of 0.0 against a real baseline
                                # rather than a blank cell that reads as
                                # missing data.
                                "random_baseline": (
                                    (sqd_problem.extra_params["reference"]
                                     .get("sector_dimension") or 0)
                                    / 2 ** instance_num_qubits
                                ),
                            },
                            "execution_time_milestones": {
                                "start": 0, "end": stop_time, "total": stop_time,
                            },
                        }
                        with open(f"{working_dir}/sqd_ibm_result.json", "w") as f:
                            f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore

                        row = summary_row(instance_name, backend_name, strategy, repeat, layout, data)
                        instance_rows.append(row)
                        continue

                    # `time_milestones` is a list of perf_counter stamps, rebased onto
                    # the start of the run so phases are comparable across instances.
                    milestones = mitigated_result.metadata.get("time_milestones", [])
                    execution_time_milestones: dict[str, float | None] = {"start": 0.0}

                    # Compute the quantum execution time

                    execution_time_milestones["quantum_execution_time"] = milestones[1] - milestones[0]

                    # Get the diagonalization time

                    # Everything after the shots come back: postselection, any
                    # configuration recovery, and the selected-CI solves.
                    execution_time_milestones["postprocessing_time"] = milestones[3] - milestones[2]

                    # Recovery interleaves repair and solves inside that span,
                    # so the two are split out of it and reported disjointly:
                    # `configuration_recovery_time` is the repair step alone
                    # and `diagonalization_time` the solves alone, summed over
                    # every recovery iteration. Without recovery there is one
                    # solve and nothing to separate, so diagonalization is the
                    # whole span.
                    recovery_timing = (
                        (mitigated_result.results[0].metadata.get(
                            "configuration_recovery") or {}).get("timing") or {})
                    execution_time_milestones["diagonalization_time"] = recovery_timing.get(
                        "solve_s", execution_time_milestones["postprocessing_time"])
                    execution_time_milestones["configuration_recovery_time"] = recovery_timing.get("repair_s")

                    for i, stamp in enumerate(milestones):
                        execution_time_milestones[f"phase_{i}"] = stamp - baseline_time
                    execution_time_milestones["end"] = stop_time
                    execution_time_milestones["total"] = stop_time

                    result = mitigated_result.results[0]

                    sqd_energy = result.measurement_value

                    # The SCIState is a live object holding the full solution
                    # vector, which is indexed by (alpha, beta) determinant pairs
                    # and so grows as the *square* of the unique strings sampled -
                    # 88,804 amplitudes on a 28-qubit run. It is popped out of the
                    # metadata before serializing (jsonpickle would inline all of
                    # it) and written beside the result, where SCIState.load reads
                    # it straight back.
                    sci_state = result.metadata.pop("sci_state", None)
                    sci_state_file = None
                    if sci_state is not None:
                        sci_state_file = f"{working_dir}/sci_state.npz"
                        sci_state.save(sci_state_file)

                    # Every shot, one bit per qubit, packed.
                    #
                    # The 19 Aug sweep retained no per-shot data, so whether
                    # the samples were uniform could only be argued
                    # *indirectly* - through kept, unique_kept and the
                    # determinant labels recovered from the solution vector.
                    # Those supported the conclusion but could not deliver a
                    # goodness-of-fit test against the uniform distribution,
                    # and could not say anything about which bit positions were
                    # flipping. This costs a few kilobytes per run and settles
                    # both directly.
                    raw_samples = result.metadata.pop("raw_samples", None)
                    raw_samples_file = None
                    if raw_samples is not None:
                        raw_samples_file = f"{working_dir}/samples.npz"
                        np.savez_compressed(
                            raw_samples_file,
                            packed_bits=raw_samples,
                            # np.packbits pads the last byte, so the width is
                            # needed to unpack: np.unpackbits(packed_bits,
                            # axis=1, count=num_qubits).astype(bool)
                            num_qubits=np.array(
                                result.metadata.pop("raw_samples_num_qubits",
                                                    instance_num_qubits)),
                        )

                    # Leakage, measured directly rather than inferred from the
                    # energy - and the quantity this whole experiment turns on.
                    postselection = result.metadata.get("postselection", {})
                    survival = postselection.get("survival_fraction")
                    if survival is not None and survival < 0.999:
                        logger.warning(
                            f"{run_name}: only {survival:.1%} of "
                            f"{postselection.get('shots')} shots survived "
                            f"(n_alpha, n_beta) postselection; "
                            f"{postselection.get('kept')} kept."
                        )

                    reference = sqd_problem.extra_params["reference"]
                    fci_energy = sqd_problem.ideal_measurement_value

                    energy_error = None
                    below_reference = None
                    if sqd_energy is not None and fci_energy is not None:
                        energy_error = sqd_energy - fci_energy
                        # SQD is variational *within the correct electron sector*, so a
                        # result below the reference means samples leaked into another
                        # sector and the fidelity number is not trustworthy. See
                        # experiments/sqd/README.md.
                        below_reference = bool(energy_error < -1e-9)
                        if below_reference:
                            logger.warning(
                                f"{run_name}: SQD energy {sqd_energy:.6f} is below the "
                                f"reference {fci_energy:.6f}; samples likely leaked out of "
                                "the correct electron-number sector."
                            )

                    # Score the layout that actually ran, with the same
                    # calibration metric the patches were chosen by. `patch`
                    # below is what we *asked* for and exists only for the
                    # best/worst arms; this is what the circuit got, routing
                    # included, and it exists for the default arm too - which
                    # is the only way the transpiler's own choice can be put on
                    # the same scale as ours.
                    executed_qubits = (result.metadata.get("layout") or {}).get("final")
                    realized_patch = None

                    if device_errors is not None and executed_qubits:
                        try:
                            realized_patch = score_layout(
                                device_errors, executed_qubits,
                                strategy=f"{strategy}_realized",
                                two_qubit_weight=args.two_qubit_weight,
                                # Already executed: the qubit order is a fact
                                # about this run, not a proposal to improve.
                                reorder=False,
                            ).to_dict()
                        except KeyError as exc:
                            logger.warning(
                                f"{run_name}: could not score the executed layout "
                                f"(no calibration data for qubit {exc})."
                            )

                    data = {
                        "instance": instance_name,
                        # The two fields this script adds on top of
                        # motivational_exp.py's schema.
                        "layout_strategy": strategy,
                        "repeat": repeat,
                        "status": "ok",
                        "layout": result.metadata.get("layout"),
                        "patch": layout.to_dict() if layout else None,
                        "realized_patch": realized_patch,
                        "eigen": result.metadata,
                        "num_qubits": sqd_problem.circuit.num_qubits,
                        "shots": args.sqd_shots,
                        "sqd_energy": sqd_energy,
                        "reference_energy": fci_energy,
                        "energy_error": energy_error,
                        "below_reference": below_reference,
                        "postselection": postselection,
                        # Null unless --config-recovery ran. Hoisted out of
                        # `eigen` so the trace is where a reader looks for it,
                        # beside the postselection counts it replaces.
                        "configuration_recovery": result.metadata.get(
                            "configuration_recovery"),
                        "reference_overlap": result.metadata.get("reference_overlap"),
                        "uniform_control": result.metadata.get("uniform_control"),
                        "started_at": started_at,
                        "sci_state_file": sci_state_file,
                        "raw_samples_file": raw_samples_file,
                        "reference": reference,
                        "state": sqd_problem.extra_params.get("state"),
                        "chemistry": sqd_problem.extra_params.get("chemistry"),
                        "ansatz": sqd_problem.extra_params.get("ansatz"),
                        "job_id": result.job_id,
                        "quantum_usage_data": result.quantum_usage_data,
                        "backend_data": result.backend_data,
                        "num_circuits_executed": mitigated_result.num_circuits_executed,
                        "total_shots": mitigated_result.total_shots,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                        "optimization_level": args.optimization_level
                    }

                    with open(f"{working_dir}/sqd_ibm_result.json", "w") as f:
                        f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore

                    instance_rows.append(
                        summary_row(instance_name, backend_name, strategy, repeat, layout, data)
                    )

            log_comparison(instance_name, instance_rows)
            backend_rows.extend(instance_rows)

            # Written after every instance, so a long run that is interrupted
            # still leaves a usable summary behind.
            write_summary(backend_rows, backend_dir, summary_name)

        all_rows.extend(backend_rows)

    write_summary(all_rows, output_base_dir, summary_name)
