#!/home/ayushb/.pyenv/versions/qem-profiler-0.1/bin/python

"""
End-to-end experiment for PNA (pre-heavy) on the mirrored ``ising_n10`` circuit.

Four runs, each profiled, separate the contributions of LLQM's optimizations:

  ============  ===================  ==============  ==========================
  Run           PNA-pre variant      Layout          Configuration
  ============  ===================  ==============  ==========================
  baseline      vanilla (PNA_Open)   default         default
  basic         optimized            default         default
  basic_9       optimized            best (F9)       default
  basic_9_10    optimized            best (F9)       cost-quality model (F10)
  ============  ===================  ==============  ==========================

  * The default layout is the transpiler's own at optimization level 0.
  * The default configuration measures ``default_num_terms`` terms of the
    mitigating observable with ``default_reference_shots`` reference shots per
    measurement group. Vanilla PNA spends exactly that on every group; optimized
    PNA derives its tier precisions from it with its own allocation policy, so
    its actual total is recorded rather than forced.
  * Finding 9: the layout with the highest routed-circuit ESP among the
    candidates of ``qubit_selection.py`` and the transpiler's own layout, every
    candidate compiled at ``best_layout_optimization_level`` (3), CWA recorded.
    basic_9, basic_9_10 and the model are compiled at that level too; baseline
    and basic stay at level 0, so finding 9's gain includes level 3's gate
    optimization as well as its layout.
  * Finding 10: an offline cost-quality model of the best layout, built from
    simulator runs over ``model_term_budgets`` x ``model_reference_shots``
    before any run and stored as its own file. The cheapest configuration
    within ``fidelity_tolerance`` of the highest modeled fidelity is chosen.
    basic_9 and basic_9_10 run on exactly the layout the model was built on.
  * Finding 11 (artifact freshness) is a separate experiment, ``--finding-11-runs``
    with ``--wait-times``, run after any of the runs above. For every wait time,
    baseline, basic, basic_9, basic_9_10 and Full each do their classical
    preparation and then wait that long at the submission boundary, once, before
    any raw or mitigated job. The first four then submit what they prepared. Full
    prepares exactly as basic_9_10 does, but after the wait discards that
    preparation unexecuted, fetches fresh calibration, re-selects the layout (level
    3, under the overhead cap) and the configuration (cost-quality model), prepares
    again from scratch and submits at once. In simulation every run executes on a
    simulator of the calibration fetched after its wait, as the QPU would be. Each
    wait and variant writes to ``finding_11/wait_<w>s/<variant>/``.

All preparation happens before the first run:

  1. Layouts: the default and best layouts, scored once and saved to
     ``layouts.json``. ``--layout-file`` reuses them, which is how the layout
     stays frozen between the model build and later runs (e.g. on hardware).
  2. Cost-quality model (no profiler): every configuration is run
     ``--model-repetitions`` times on the best layout, on a simulator of the
     device whose calibration snapshot is saved with the model. The
     propagation does not depend on the term or shot budget, so it runs once and
     every configuration measures cuts of the same observable. Classical phases
     are metered separately from the simulator execution. Saved to
     ``pna_cost_quality_model.json``; ``--model-file`` reuses a stored one and
     ``--model-only`` stops after building it. A stored model must be of the
     best layout being run, and in simulation of the same calibration snapshot.
  3. Configuration selection for ``basic_9_10``, saved to ``selection.json``.

Then each run has its own section, as in ``motivational_exp.py``, enabled by its
flag (``--baseline-runs``, ``--basic-runs``, ``--basic-9-runs``,
``--basic-9-10-runs``) and always in the reverse order of the table above:
basic_9_10 first, baseline last.
"""

import logging
import argparse
import atexit
import contextlib
import csv
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import resource
import subprocess
import sys
import time

from datetime import datetime

# Qiskit's parallel_map forks a process pool for any PassManager.run over several
# circuits, which the local Estimator does inside Aer. Optimized PNA runs its jobs
# on threads, and a fork from a process with that many live threads can hand the
# child a held lock: the pool worker hangs and the run with it. Set before qiskit
# is imported, and inherited by the PNA workers, which are spawned.
os.environ["QISKIT_PARALLEL"] = "FALSE"

import jsonpickle
import numpy as np
import qiskit

from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator

from qem_profiler.src.utils.config import BackendConfig, BackendType
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import (
    TechniqueConfig, QEMTechnique, QEMProvider, PNAConfig, ProblemConfig, REMConfig, WorkloadType
)
from qem_profiler.src.profiler.profile import ResourceProfiler, load_defaults
from qem_profiler.src.techniques.pna.common import rate_mass
from qem_profiler.src.techniques.pna.open import PNA_Open
from qem_profiler.src.techniques.pna.optimized_pna import PNA_OpenOptimized
from qem_profiler.src.utils.helpers import compute_layout_error_metrics, consolidate_execution_results, load_api_key
from qem_profiler.src.utils.noise import build_pauli_lindblad_model
from qem_profiler.src.workloads.base import GeneratedProblem
from qem_profiler.src.workloads.benchmarks.qasm_bench import QASMBenchmark
from qem_profiler.scripts.qubit_selection import extract_device_errors, score_placements_for_circuit

logger = logging.getLogger(__name__)


def tee_stdio_to_file(log_file):
    """Mirror everything written to fd 1/2 into ``log_file`` as well as the terminal.

    This is done at the file-descriptor level (not by swapping ``sys.stdout``) so it
    also captures ``print`` calls, library output, warnings, tracebacks and anything
    written by forked profiler workers or ``subprocess`` children, which all inherit
    the redirected descriptors.
    """
    # multiprocessing's resource_tracker helper is spawned lazily (the first Pool
    # or semaphore, e.g. inside qiskit-addon-pna) and is handed a copy of whatever
    # fd 2 is at that moment. It deliberately outlives the interpreter, so if it
    # inherited the tee pipe it would hold the write end open past exit and tee
    # would never see EOF. Start it now, while fd 2 is still the real terminal.
    try:
        from multiprocessing import resource_tracker

        resource_tracker.ensure_running()
    except Exception:  # pragma: no cover - best effort, never fatal
        logger.debug("Could not pre-spawn multiprocessing resource_tracker", exc_info=True)

    sys.stdout.flush()
    sys.stderr.flush()

    # Keep the real terminal around: tee writes to it, and teardown restores it.
    real_stdout = os.dup(sys.stdout.fileno())
    real_stderr = os.dup(sys.stderr.fileno())

    tee = subprocess.Popen(
        ["tee", "-a", str(log_file)],
        stdin=subprocess.PIPE,
        stdout=real_stdout,
        stderr=real_stderr,
    )

    os.dup2(tee.stdin.fileno(), sys.stdout.fileno())
    os.dup2(tee.stdin.fileno(), sys.stderr.fileno())

    # stdout is a pipe now, so Python would block-buffer it and lose ordering.
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

    def _shutdown():
        sys.stdout.flush()
        sys.stderr.flush()
        # Point 1/2 back at the terminal, then drop our write end of the pipe.
        os.dup2(real_stdout, sys.stdout.fileno())
        os.dup2(real_stderr, sys.stderr.fileno())
        pipe = _pipe_identity()
        tee.stdin.close()
        try:
            # tee exits on EOF, which needs *every* inherited copy of the write end
            # closed. Any child that outlives the run (a pool worker, a profiler
            # subprocess) still holds one, so this wait is bounded: tee writes
            # straight through to the log file as it reads, so nothing is lost by
            # letting it finish on its own after the stragglers die.
            tee.wait(timeout=5)
        except subprocess.TimeoutExpired:
            holders = _pipe_holders(pipe)
            os.write(real_stderr, (
                "warning: log tee still has readers after 5s; leaving it to exit "
                "on its own. The log file is complete. Processes still holding it: "
                f"{holders or 'unknown'}\n"
            ).encode())
        except KeyboardInterrupt:
            pass

    def _pipe_identity():
        """The /proc link target (``pipe:[inode]``) of the tee pipe, if readable."""
        try:
            return os.readlink(f"/proc/self/fd/{tee.stdin.fileno()}")
        except OSError:
            return None

    def _pipe_holders(pipe):
        """Best-effort list of (pid, command) still holding the tee pipe open."""
        if pipe is None:
            return []
        holders = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit() or int(entry) in (os.getpid(), tee.pid):
                continue
            try:
                for fd in os.listdir(f"/proc/{entry}/fd"):
                    if os.readlink(f"/proc/{entry}/fd/{fd}") == pipe:
                        with open(f"/proc/{entry}/cmdline") as f:
                            cmd = f.read().replace("\0", " ").strip()
                        holders.append((entry, cmd[:120]))
                        break
            except OSError:
                continue
        return holders

    atexit.register(_shutdown)
    return tee

# Environment variables
HOME = os.getenv("HOME", "/home/ayushb")

###
# Circuit Generation Parameters
###

# The mirrored ising_n10 circuit, as listed in experiments/programs.txt
qasm_program = str(pathlib.Path(__file__).resolve().parents[2] / "experiments" / "ising_n10.qasm")

###
# Default Configuration
###

# The configuration every run without finding 10 uses
default_num_terms = 2000
default_reference_shots = 2048

###
# PNA Parameters (fixed across every run)
###

# Propagation expansion caps
max_err_terms = 10_000
max_obs_terms = 10_000
# Optimized PNA's 1-norm tiers, as in the motivational PNA_OpenOptimized runs
precision_tier_fractions = (0.7, 0.2, 0.07)

###
# Cost-Quality Model Parameters (finding 10)
###

# Final cutoff on the propagated observable (largest |coeff| terms kept)
model_term_budgets = [100, 500, 2000]
# Reference shots per measurement group: exact for vanilla, the tier allocation's anchor for optimized
model_reference_shots = [512, 1024, 2048]
# Repeated estimates of every configuration
model_repetitions = 1
# The PNA-pre variant the model describes: the one basic_9_10 runs
model_variant = "optimized"
# A configuration is eligible within this much of the layout's highest mean fidelity
fidelity_tolerance = 0.02
# Among the eligible configurations the cheapest by this summary field wins
cost_metric = "executed_shots_mitigated_mean"

###
# Layout and Transpilation Parameters
###

# Optimization level 0 keeps the pinned layout and the mirror (U, barrier, U^dagger)
optimization_level = 0
# The runs with finding 9, and the model built for them, are compiled at level 3 instead:
# its noise-aware layout joins the layout candidates, and every candidate is scored as
# level 3 compiles it. Level 3 also optimizes the gates themselves, so basic_9 against
# basic measures the layout and the compiler's optimization together. The barrier of the
# mirror keeps U and U^dagger from cancelling.
best_layout_optimization_level = 3
# Same seed for the layout search and the runs, so the router lands where it was scored
seed_transpiler = 0
# Couplings above this 2q error are broken rather than bad; see DeviceErrors.drop_couplings_above
max_coupling_error = 0.1
# Largest PNA sampling overhead (log10 gamma, as check_sampling_overhead reports it) a
# selected layout may carry, so the degraded layouts are still ones PNA can run on.
# The addon's real scale factor is about the square root of this gamma.
max_log10_gamma = 4.0

###
# Resource Profiling Parameters
###

# Sampling interval in seconds
profiler_interval_s = 1.0
# Enable/disable specific collectors
profiler_use_perf = True
profiler_use_pcm = True

###
# Backend Configuration
###

backend_name = "ibm_marrakesh"

# apikey.json at the root of the llqm repo
apikey_file = str(pathlib.Path(__file__).resolve().parents[3] / "apikey.json")

output_dir_base = HOME + "/data/end_to_end_experiments"

MODEL_FILE_NAME = "pna_cost_quality_model.json"
MODEL_VERSION = 2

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

    # Stop the profiler as we are done doing error mitigation

    logger.warning("Stopping profiler...")

    profiler.stop()


def start_profile_baseline():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir

    # Define the CSV file to store results

    final_csv_name = f"end_to_end_exp_baseline.csv"

    # Create the profiler directory if it doesn't exist

    profiler = ResourceProfiler(
        interval_s=profiler_interval_s,
        output=final_csv_name,
        output_dir=working_dir,
        pid=os.getpid(),
        include_children=True,
    )
    load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm)

    logger.info("Starting profiler in background...")

    profiler.start_background()


def start_profile_basic():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir

    # Define the CSV file to store results

    final_csv_name = f"end_to_end_exp_basic.csv"

    # The propagation workers are spawned after the profiler, so they are covered
    # through include_children (psutil) and counter inheritance (perf -p)

    profiler = ResourceProfiler(
        interval_s=profiler_interval_s,
        output=final_csv_name,
        output_dir=working_dir,
        pid=os.getpid(),
        include_children=True,
    )
    load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm)

    logger.info("Starting profiler in background...")

    profiler.start_background()


def start_profile_basic_9():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir

    # Define the CSV file to store results

    final_csv_name = f"end_to_end_exp_basic_9.csv"

    # The propagation workers are spawned after the profiler, so they are covered
    # through include_children (psutil) and counter inheritance (perf -p)

    profiler = ResourceProfiler(
        interval_s=profiler_interval_s,
        output=final_csv_name,
        output_dir=working_dir,
        pid=os.getpid(),
        include_children=True,
    )
    load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm)

    logger.info("Starting profiler in background...")

    profiler.start_background()


def start_profile_basic_9_10():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir

    # Define the CSV file to store results

    final_csv_name = f"end_to_end_exp_basic_9_10.csv"

    # The propagation workers are spawned after the profiler, so they are covered
    # through include_children (psutil) and counter inheritance (perf -p)

    profiler = ResourceProfiler(
        interval_s=profiler_interval_s,
        output=final_csv_name,
        output_dir=working_dir,
        pid=os.getpid(),
        include_children=True,
    )
    load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm)

    logger.info("Starting profiler in background...")

    profiler.start_background()


def start_profile_finding_11(run_dir: str, run_name: str, wait_seconds: float):
    """
    Starts a profiler operation in the background, for one finding 11 run of one wait time
    """

    global profiler

    # Define the CSV file to store results, in the run's own directory so no wait or
    # variant overwrites another

    final_csv_name = f"end_to_end_exp_f11_{run_name}_wait_{wait_seconds:g}s.csv"

    # The propagation workers are spawned after the profiler, so they are covered
    # through include_children (psutil) and counter inheritance (perf -p)

    profiler = ResourceProfiler(
        interval_s=profiler_interval_s,
        output=final_csv_name,
        output_dir=run_dir,
        pid=os.getpid(),
        include_children=True,
    )
    load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm)

    logger.info("Starting profiler in background...")

    profiler.start_background()


def technique_config_for(variant: str, num_terms: int) -> TechniqueConfig:
    """PNA-pre configuration of a model run; the reference shots travel on the problem."""
    return TechniqueConfig(
        technique=QEMTechnique.PNA,
        provider=QEMProvider.Qiskit.PNA,
        technique_config=PNAConfig(
            max_err_terms=max_err_terms,
            max_obs_terms=max_obs_terms,
            num_terms_to_measure=num_terms,
            # Vanilla ignores the tiers and measures every group at the reference shots
            precision_tier_fractions=precision_tier_fractions if variant == "optimized" else (),
        ),
        rem_config=REMConfig(
            enabled=False,
            technique=None
        )
    )


def with_shots(problem: GeneratedProblem, shots: int) -> GeneratedProblem:
    """The problem with ``shots`` reference shots per measurement group.

    PNA prices a measurement group at ``problem.config.shots``: vanilla runs every
    group at it, optimized anchors its tier precisions on it.
    """
    return dataclasses.replace(problem, config=dataclasses.replace(problem.config, shots=shots))


def device_of(backend_info):
    """The calibrated device: the hardware itself, or the noise model's source under Aer."""
    return backend_info.source_backend or backend_info.backend


def calibration_last_update(device) -> str | None:
    try:
        properties = device.properties()
        return str(properties.last_update_date) if properties is not None else None
    except Exception:
        logger.debug("No calibration timestamp on %s", device, exc_info=True)
        return None


def simulator_info(backend_info, name: str):
    """The same device as a local simulator, on the device's own target.

    The layouts pin the circuit to the device's physical qubits (up to 155), but
    AerSimulator(noise_model=...) has a 31-qubit target, so the local Estimator
    fails to transpile its X/Y measurement-basis circuits onto qubits past 30.
    The device's noise model on the device's target, as the QPU's Estimator sees it.
    """
    simulator = AerSimulator.from_backend(device_of(backend_info))
    return dataclasses.replace(
        backend_info,
        backend=simulator,
        kind=BackendType.IBM.AER_FROM_NOISE,
        noise_model=simulator.options.noise_model,
        coupling_map=simulator.target.build_coupling_map(),
        num_qubits=simulator.num_qubits,
        name=name,
    )


def place(backend_info, problem: GeneratedProblem, physical_qubits: list[int] | None, seed: int,
          level: int = optimization_level) -> GeneratedProblem:
    """Transpile the problem at ``level`` onto the given physical qubits (None: the transpiler's own) and map its observable.

    Transpiled against the calibrated device, so under Aer the circuit carries the
    device's qubit indices and the device noise model hits the chosen qubits (the
    idle ones are truncated by the simulator). The observable follows the final
    layout, routing permutation included. PNA's own level-0 transpilation of the
    result must then be a no-op, which is checked here.
    """
    pm = generate_preset_pass_manager(
        backend=device_of(backend_info),
        optimization_level=level,
        initial_layout=list(physical_qubits) if physical_qubits is not None else None,
        seed_transpiler=seed,
    )
    circuit = pm.run(problem.circuit)

    placed = [int(q) for q in circuit.layout.initial_index_layout(filter_ancillas=True)]
    if physical_qubits is not None and placed != list(physical_qubits):
        raise RuntimeError(f"Transpiler placed the circuit on {placed}, not on {list(physical_qubits)}.")

    pinned = GeneratedProblem(
        config=problem.config,
        circuit=circuit,
        observable=problem.observable.apply_layout(circuit.layout),
        ideal_bitstring=problem.ideal_bitstring,
        ideal_measurement_value=problem.ideal_measurement_value,
        extra_params={**problem.extra_params, "initial_layout": placed},
    )

    transpiled = IBMBackendProvider.transpiler(backend_info, pinned)
    if (dict(transpiled.circuit.count_ops()) != dict(circuit.count_ops())
            or not transpiled.observable.equiv(pinned.observable)):
        raise RuntimeError(f"PNA's transpilation changed the circuit pinned on {placed} or its observable.")

    return pinned


def routed_metrics(device, problem: GeneratedProblem, physical_qubits: list[int] | None, seed: int,
                   level: int = optimization_level) -> dict:
    """ESP and CWA of the measured circuit routed onto a placement, as qubit_selection scores it.

    Measured, so readout error counts, and with the run's pass manager (``level``) and seed.
    """
    measured = problem.circuit.copy()
    measured.measure_all()
    pm = generate_preset_pass_manager(
        backend=device,
        optimization_level=level,
        initial_layout=list(physical_qubits) if physical_qubits is not None else None,
        seed_transpiler=seed,
    )
    return compute_layout_error_metrics(device, pm.run(measured)).to_dict()


def sampling_overhead(backend_info, pinned: GeneratedProblem) -> dict:
    """PNA's sampling overhead on a placement, from the noise model the run would build.

    Same noise model and formula as ``check_sampling_overhead`` in the run itself,
    without propagating anything.
    """
    model = build_pauli_lindblad_model(backend_info, pinned.circuit, source=PNAConfig().noise_model_source)
    mass = rate_mass(model)
    return {"rate_mass": mass, "log10_gamma": 2.0 * mass / math.log(10.0)}


def layout_entry(backend_info, problem: GeneratedProblem, physical_qubits: list[int] | None,
                 metrics: dict | None, seed: int, level: int = optimization_level, **extra) -> dict:
    """Record of one layout: its placement and level, routed-circuit metrics and PNA sampling overhead."""
    pinned = place(backend_info, problem, physical_qubits, seed, level)
    return {
        **extra,
        "qubits": pinned.extra_params["initial_layout"],
        "optimization_level": level,
        "routed_metrics": (metrics if metrics is not None
                           else routed_metrics(device_of(backend_info), problem, physical_qubits, seed, level)),
        "sampling_overhead": sampling_overhead(backend_info, pinned),
    }


def select_layouts(backend_info, problem: GeneratedProblem, args) -> dict:
    """Score every candidate placement once, then pick the default and best layouts.

    * default: the transpiler's own layout at optimization level 0, for baseline and basic.
    * best (finding 9): the highest routed-circuit ESP, every candidate compiled at
      ``best_layout_optimization_level``, among qubit_selection's candidates and that
      level's own (noise-aware) layout that satisfy the sampling-overhead cap. The
      cost-quality model is built on it, and basic_9 and basic_9_10 run on it, at that level.
    """
    device = device_of(backend_info)
    errors = extract_device_errors(device).drop_couplings_above(args.max_coupling_error)

    measured = problem.circuit.copy()
    measured.measure_all()

    start = time.perf_counter()
    scored = score_placements_for_circuit(
        errors, measured, device,
        optimization_level=best_layout_optimization_level,
        seed_transpiler=args.seed_transpiler,
        max_candidates=args.max_candidates,
    )
    scoring_seconds = time.perf_counter() - start

    overheads: dict[tuple[int, ...], dict] = {}

    def accepted(index: int) -> bool:
        order = tuple(scored[index][0])
        if order not in overheads:
            overheads[order] = sampling_overhead(backend_info, place(backend_info, problem, list(order), args.seed_transpiler,
                                                                     best_layout_optimization_level))
            logger.info(f"Placement {list(order)}: log ESP {scored[index][1].log_expected_success_probability:.3f}, "
                        f"log10 gamma {overheads[order]['log10_gamma']:.2f}")
        return overheads[order]["log10_gamma"] <= args.max_log10_gamma

    # -- Default layout (baseline and basic): the transpiler's own at level 0 --
    default = layout_entry(backend_info, problem, None, None, args.seed_transpiler, strategy="default")

    # -- Best layout (finding 9): the first placement PNA can run on, against the transpiler's own at the same level --
    start = time.perf_counter()
    level = best_layout_optimization_level
    # Scored pinned to the qubits the transpiler chose, as the runs on it will be compiled
    own = place(backend_info, problem, None, args.seed_transpiler, level).extra_params["initial_layout"]
    transpiler_choice = layout_entry(backend_info, problem, own, None, args.seed_transpiler, level,
                                     strategy=f"transpiler_level_{level}")
    transpiler_eligible = transpiler_choice["sampling_overhead"]["log10_gamma"] <= args.max_log10_gamma
    first = next((i for i in range(len(scored)) if accepted(i)), None)
    if first is None and not transpiler_eligible:
        raise ValueError(f"Neither the level-{level} transpiler's layout nor any of the {len(scored)} candidate "
                         f"placements satisfies the log10 gamma cap of {args.max_log10_gamma}.")

    candidate = (layout_entry(backend_info, problem, scored[first][0], scored[first][1].to_dict(),
                              args.seed_transpiler, level, strategy="highest_routed_esp")
                 if first is not None else None)
    transpiler_wins = transpiler_eligible and (
        candidate is None or transpiler_choice["routed_metrics"]["log_expected_success_probability"]
        >= candidate["routed_metrics"]["log_expected_success_probability"]
    )
    best = transpiler_choice if transpiler_wins else candidate
    selection_seconds = time.perf_counter() - start + scoring_seconds

    logger.warning(
        f"Default layout {default['qubits']} (level {optimization_level}): log ESP {default['routed_metrics']['log_expected_success_probability']:.3f}, "
        f"CWA {default['routed_metrics']['circuit_weighted_avg_error']:.4g}, "
        f"log10 gamma {default['sampling_overhead']['log10_gamma']:.2f}"
    )
    logger.warning(
        f"Best layout {best['qubits']} ({best['strategy']}, level {level}): "
        f"log ESP {best['routed_metrics']['log_expected_success_probability']:.3f}, "
        f"CWA {best['routed_metrics']['circuit_weighted_avg_error']:.4g}, "
        f"log10 gamma {best['sampling_overhead']['log10_gamma']:.2f} "
        f"({len(scored)} placements scored, {selection_seconds:.1f}s)"
    )
    if transpiler_wins:
        logger.warning(f"The level-{level} transpiler's own layout has the highest routed ESP among feasible layouts.")

    return {
        "backend": getattr(device, "name", None),
        "circuit": problem.extra_params.get("name"),
        "num_qubits": problem.circuit.num_qubits,
        "selected_at": datetime.now().isoformat(),
        "calibration_last_update": calibration_last_update(device),
        "seed_transpiler": args.seed_transpiler,
        "max_coupling_error": args.max_coupling_error,
        "max_log10_gamma": args.max_log10_gamma,
        "placements_scored": len(scored),
        "best_layout_selection_seconds": selection_seconds,
        "layouts": {"default": default, "best": best},
    }


###
# Cost-quality model (finding 10)
###


def _children_cpu() -> float:
    """CPU seconds of every reaped child process (the propagation workers once their pool closes)."""
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


class PhaseMeter:
    """Wall-clock and CPU seconds of named phases of one run.

    CPU is split between this process (every thread, so the local simulator too)
    and its reaped children.
    """

    def __init__(self) -> None:
        self.phases: dict[str, dict[str, float]] = {}
        self._open: dict[str, tuple[float, float, float]] = {}

    def start(self, name: str) -> None:
        self._open[name] = (time.perf_counter(), time.process_time(), _children_cpu())

    def stop(self, name: str) -> None:
        wall, cpu, children = self._open.pop(name)
        record = self.phases.setdefault(name, {"wall_s": 0.0, "cpu_s": 0.0, "children_cpu_s": 0.0})
        record["wall_s"] += time.perf_counter() - wall
        record["cpu_s"] += time.process_time() - cpu
        record["children_cpu_s"] += _children_cpu() - children

    @contextlib.contextmanager
    def phase(self, name: str):
        self.start(name)
        try:
            yield
        finally:
            self.stop(name)


class _MeteredPNA:
    """PNA-pre whose classical phases are metered apart from execution, with a shared propagation.

    Everything else is the variant's own ``run``. The propagated observable of a
    previous run with the same circuit and observable is reused from
    ``propagation_cache``, so every configuration of a layout measures cuts of the
    same observable and the propagation is metered once per layout.
    """

    def __init__(self, backend_info, config, propagation_cache: dict | None = None) -> None:
        super().__init__(backend_info, config)
        self.propagation_cache = propagation_cache if propagation_cache is not None else {}
        self.meter = PhaseMeter()
        self.propagation_reused = False

    def run(self, problem):
        self.meter = PhaseMeter()
        self.propagation_reused = False
        result = super().run(problem)
        # Opened by _before_execution, right before the first job
        self.meter.stop("execution")
        return result

    def _before_execution(self, problem) -> None:
        super()._before_execution(problem)
        self.meter.start("execution")

    def _build_noise_model(self, circuit, pna_cfg):
        with self.meter.phase("noise_model"):
            return super()._build_noise_model(circuit, pna_cfg)

    def _generate_mitigating_observable(self, noisy_circuit, observable, pna_cfg):
        key = (
            noisy_circuit.num_qubits,
            tuple(sorted(dict(noisy_circuit.count_ops()).items())),
            pna_cfg.max_err_terms, pna_cfg.max_obs_terms, pna_cfg.atol, pna_cfg.search_step,
        )
        cached = self.propagation_cache.get(key)
        if cached is not None and cached["observable"].equiv(observable):
            logger.info("Reusing the propagated observable (%d terms)", len(cached["mitigating_observable"]))
            self.propagation_reused = True
            return cached["mitigating_observable"]

        with self.meter.phase("propagation"):
            mitigating_observable = super()._generate_mitigating_observable(noisy_circuit, observable, pna_cfg)
        self.propagation_cache[key] = {"observable": observable, "mitigating_observable": mitigating_observable}
        return mitigating_observable

    def _truncate_observable(self, observable, num_terms):
        with self.meter.phase("truncation"):
            return super()._truncate_observable(observable, num_terms)

    def _partition_observable(self, observable, pna_cfg, base_precision):
        with self.meter.phase("tiering"):
            return super()._partition_observable(observable, pna_cfg, base_precision)


class MeteredPNA_Open(_MeteredPNA, PNA_Open):
    pass


class MeteredPNA_OpenOptimized(_MeteredPNA, PNA_OpenOptimized):
    pass


MODEL_TECHNIQUES = {"vanilla": MeteredPNA_Open, "optimized": MeteredPNA_OpenOptimized}


def configuration_key(num_terms: int, reference_shots: int) -> str:
    """Key of one configuration of a layout, also its directory under the layout."""
    return os.path.join(f"terms_{num_terms}", f"shots_{reference_shots}")


def phase_cost(phases: dict, name: str) -> tuple[float, float]:
    """``(wall, cpu)`` seconds of a metered phase, CPU of this process and its children together."""
    record = phases.get(name) or {}
    return record.get("wall_s", 0.0), record.get("cpu_s", 0.0) + record.get("children_cpu_s", 0.0)


def summarize_configuration(repetitions: list[dict], propagation: dict) -> dict:
    """Quality and cost of one configuration over its repetitions.

    The propagation is shared by every configuration of the layout and metered
    once, so it is added to each configuration's classical cost as a whole.
    """
    fidelities = np.array([rep["fidelity"] for rep in repetitions])
    values = np.array([rep["mitigated_value"] for rep in repetitions])
    mean = lambda key: float(np.mean([rep[key] for rep in repetitions]))

    classical_wall = propagation["wall_s"]
    classical_cpu = propagation["cpu_s"]
    per_phase = {"propagation": {"wall_s": propagation["wall_s"], "cpu_s": propagation["cpu_s"]}}
    for name in ("noise_model", "truncation", "tiering"):
        costs = [phase_cost(rep["phases"], name) for rep in repetitions]
        wall, cpu = float(np.mean([c[0] for c in costs])), float(np.mean([c[1] for c in costs]))
        per_phase[name] = {"wall_s": wall, "cpu_s": cpu}
        classical_wall += wall
        classical_cpu += cpu
    executions = [phase_cost(rep["phases"], "execution") for rep in repetitions]

    ideal = repetitions[0]["ideal_value"]
    return {
        "repetitions": len(repetitions),
        # Mean fidelity of a single run, which is what one end-to-end run delivers;
        # the fidelity of the mean estimate is kept alongside it
        "fidelity_mean": float(fidelities.mean()),
        "fidelity_std": float(fidelities.std(ddof=1)) if len(fidelities) > 1 else 0.0,
        "fidelity_of_mean_value": max(0.0, 1.0 - abs(ideal - float(values.mean())) / ideal) if ideal else None,
        "mitigated_value_mean": float(values.mean()),
        "mitigated_value_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "std_error_mean": mean("std_error"),
        "measured_terms": repetitions[0]["measured_terms"],
        "measurement_groups": repetitions[0]["measurement_groups"],
        "executed_shots_mitigated_mean": mean("executed_shots_mitigated"),
        "classical_wall_s": classical_wall,
        "classical_cpu_s": classical_cpu,
        "classical_phases": per_phase,
        "execution_wall_s_mean": float(np.mean([c[0] for c in executions])),
        "execution_cpu_s_mean": float(np.mean([c[1] for c in executions])),
    }


def model_fingerprint(problem: GeneratedProblem, qasm_file: str, device, variant: str, seed: int,
                      level: int = best_layout_optimization_level) -> dict:
    """Everything a model run's result depends on besides its layout and configuration.

    Saved with every model result and with the model, and checked before either is
    reused, so a resumed build or a loaded model never mixes in runs of a different
    circuit, calibration or PNA setup.
    """
    with open(qasm_file, "rb") as f:
        circuit_sha256 = hashlib.sha256(f.read()).hexdigest()
    return {
        "circuit": problem.extra_params.get("name"),
        "circuit_sha256": circuit_sha256,
        "backend": getattr(device, "name", None),
        "calibration_last_update": calibration_last_update(device),
        "variant": variant,
        "max_err_terms": max_err_terms,
        "max_obs_terms": max_obs_terms,
        "precision_tier_fractions": list(precision_tier_fractions) if variant == "optimized" else [],
        "noise_model_source": PNAConfig().noise_model_source,
        "optimization_level": level,
        "seed_transpiler": seed,
    }


def fingerprint_mismatch(stored: dict | None, expected: dict) -> list[str]:
    """Keys whose stored value differs from the expected one (every key when nothing was stored)."""
    if stored is None:
        return sorted(expected)
    return sorted(key for key in expected if stored.get(key) != expected[key])


def run_model_configuration(sim_info, pinned: GeneratedProblem, variant: str, num_terms: int,
                            reference_shots: int, repetitions: int, cache: dict,
                            first_repetition: int = 0) -> tuple[list[dict], dict | None]:
    """Repeated runs of one configuration; returns them and the propagation, if this call metered it."""
    runs, propagation = [], None
    problem = with_shots(pinned, reference_shots)
    for repetition in range(first_repetition, first_repetition + repetitions):
        technique = MODEL_TECHNIQUES[variant](sim_info, technique_config_for(variant, num_terms), propagation_cache=cache)

        start = time.perf_counter()
        mitigated_result = technique.run(problem)
        wall = time.perf_counter() - start

        if not technique.propagation_reused:
            propagation = {
                **technique.meter.phases["propagation"],
                "mitigating_observable_terms": mitigated_result.metadata["mitigating_observable_terms"],
            }

        metadata = mitigated_result.metadata
        runs.append({
            "repetition": repetition,
            "mitigated_value": float(mitigated_result.mitigated_value),
            "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
            "ideal_value": problem.ideal_measurement_value,
            "fidelity": float(mitigated_result.mitigated_fidelity),
            "std_error": float(mitigated_result.std_error) if mitigated_result.std_error is not None else None,
            "measured_terms": metadata["measured_terms"],
            "measurement_groups": metadata["measured_bases"],
            "executed_shots_mitigated": metadata["executed_shots_mitigated"],
            "truncated_one_norm": metadata["truncated_one_norm"],
            "precision_tiers": metadata["precision_tiers"],
            "sampling_overhead": metadata["sampling_overhead"],
            "propagation_reused": technique.propagation_reused,
            "phases": technique.meter.phases,
            "wall_s": wall,
        })
        logger.warning(
            f"  rep {repetition}: fidelity {runs[-1]['fidelity']:.4f}, value {runs[-1]['mitigated_value']:.4f}, "
            f"{runs[-1]['measurement_groups']} groups, {runs[-1]['executed_shots_mitigated']} shots, {wall:.1f}s"
        )
    return runs, propagation


def build_model(backend_info, problem: GeneratedProblem, layout_record: dict, args, model_dir: str) -> dict:
    """Run every configuration on the best layout on a simulator and assemble the model.

    The layout and the simulator's calibration snapshot are frozen for the whole
    build: both are part of the fingerprint saved with every result and with the
    model. Each configuration's runs are saved as soon as they finish, so an
    interrupted build continues: a saved result is reused only when its
    fingerprint (circuit, calibration, PNA setup and layout qubits) matches this
    build, and only its missing repetitions are run. A saved result that does not
    match stops the build rather than being mixed in or overwritten.
    """
    sim_info = simulator_info(backend_info, f"aer_model_{args.backend_name}")
    device = device_of(backend_info)
    layout = layout_record["layouts"]["best"]
    fingerprint = {
        **model_fingerprint(problem, args.qasm_file, device, args.model_variant, args.seed_transpiler),
        "qubits": layout["qubits"],
    }

    def check_reusable(path: str, stored: dict | None) -> None:
        if stored is None:
            raise ValueError(f"{path} has no fingerprint, so its settings are unknown; "
                             f"start a new run directory or remove it.")
        mismatch = fingerprint_mismatch(stored, fingerprint)
        if mismatch:
            raise ValueError(f"{path} was produced with different settings ({', '.join(mismatch)}); "
                             f"start a new run directory or remove it.")

    os.makedirs(model_dir, exist_ok=True)
    propagation_file = os.path.join(model_dir, "propagation.json")
    propagation = None
    if os.path.exists(propagation_file):
        with open(propagation_file, "r") as f:
            propagation = json.load(f)
        check_reusable(propagation_file, propagation.get("fingerprint"))

    pinned = place(sim_info, problem, layout["qubits"], args.seed_transpiler, layout["optimization_level"])
    cache: dict = {}

    configurations = []
    for num_terms in args.term_budgets:
        for reference_shots in args.reference_shots:
            config_dir = os.path.join(model_dir, configuration_key(num_terms, reference_shots))
            result_file = os.path.join(config_dir, "result.json")
            label = f"terms={num_terms} shots/group={reference_shots}"

            runs = []
            if os.path.exists(result_file):
                with open(result_file, "r") as f:
                    saved = json.load(f)
                check_reusable(result_file, saved.get("fingerprint"))
                runs = saved["runs"][:args.model_repetitions]
                logger.warning(f"Reusing {len(runs)} saved repetition(s) of {label} from {result_file}.")

            missing = args.model_repetitions - len(runs)
            if missing > 0:
                logging.warning(f"Model run {label} ({missing} repetitions)...")
                new_runs, metered = run_model_configuration(
                    sim_info, pinned, args.model_variant, num_terms, reference_shots,
                    missing, cache, first_repetition=len(runs),
                )
                runs = runs + new_runs
                # The first propagation in this process; kept from an earlier build
                # when that one already metered it
                if metered is not None and propagation is None:
                    propagation = {**metered, "fingerprint": fingerprint}
                    with open(propagation_file, "w") as f:
                        json.dump(propagation, f, indent=2)

                os.makedirs(config_dir, exist_ok=True)
                with open(result_file, "w") as f:
                    f.write(jsonpickle.encode({"fingerprint": fingerprint, "num_terms": num_terms,
                                               "reference_shots": reference_shots, "runs": runs},
                                              unpicklable=False, keys=True, indent=4))  # type: ignore

            configurations.append({
                "num_terms": num_terms,
                "reference_shots": reference_shots,
                "result_file": os.path.relpath(result_file, model_dir),
                "runs": runs,
            })

    # Every result was reused but the propagation they shared is gone, so their cost is unknown
    if propagation is None:
        raise ValueError(f"{propagation_file} is missing while model results exist; "
                         f"start a new run directory or remove {model_dir}.")

    for configuration in configurations:
        configuration["summary"] = summarize_configuration(
            configuration["runs"],
            {"wall_s": propagation["wall_s"], "cpu_s": propagation["cpu_s"] + propagation["children_cpu_s"]},
        )
        # The per-repetition records stay in the result files; the model keeps the estimates
        configuration["mitigated_values"] = [run["mitigated_value"] for run in configuration["runs"]]
        configuration["fidelities"] = [run["fidelity"] for run in configuration["runs"]]
        configuration["std_errors"] = [run["std_error"] for run in configuration["runs"]]
        configuration["executed_shots_mitigated"] = [run["executed_shots_mitigated"] for run in configuration["runs"]]
        del configuration["runs"]

    return {
        "version": MODEL_VERSION,
        "kind": "pna_pre_cost_quality_model",
        "created_at": datetime.now().isoformat(),
        "backend": getattr(device, "name", None),
        "simulator": sim_info.name,
        "calibration_last_update": calibration_last_update(device),
        "circuit": problem.extra_params.get("name"),
        "num_qubits": problem.circuit.num_qubits,
        "variant": args.model_variant,
        # Checked when the model is loaded with --model-file
        "fingerprint": fingerprint,
        "fixed": {
            "max_err_terms": max_err_terms,
            "max_obs_terms": max_obs_terms,
            "precision_tier_fractions": list(precision_tier_fractions) if args.model_variant == "optimized" else [],
            "optimization_level": best_layout_optimization_level,
            "seed_transpiler": args.seed_transpiler,
        },
        "grid": {
            "term_budgets": args.term_budgets,
            "reference_shots": args.reference_shots,
            "repetitions": args.model_repetitions,
        },
        "layout": {**layout, "propagation": propagation},
        "configurations": configurations,
    }


def calibration_snapshot(device) -> dict | None:
    """The device's full calibration, the snapshot the simulator's noise model is built from."""
    try:
        properties = device.properties()
        return properties.to_dict() if properties is not None else None
    except Exception:
        logger.debug("No calibration on %s", device, exc_info=True)
        return None


def write_model_csv(model: dict, path: str) -> None:
    """One row per configuration, for a quick look at the model."""
    layout = model["layout"]
    rows = []
    for configuration in model["configurations"]:
        rows.append({
            "qubits": layout["qubits"],
            "log_esp": layout["routed_metrics"]["log_expected_success_probability"],
            "cwa": layout["routed_metrics"]["circuit_weighted_avg_error"],
            "log10_gamma": layout["sampling_overhead"]["log10_gamma"],
            "num_terms": configuration["num_terms"],
            "reference_shots": configuration["reference_shots"],
            **{key: value for key, value in configuration["summary"].items() if key != "classical_phases"},
        })
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def select_configuration(model: dict, layout: dict, tolerance: float, cost_key: str,
                         require_model_layout: bool = True) -> dict:
    """The cheapest configuration within ``tolerance`` of the model's highest mean fidelity.

    The model is of one frozen layout, so it only configures a run on that layout,
    unless ``require_model_layout`` is off: finding 11's refresh may re-select another
    layout, and then takes the model's choice for the layout it was built on.
    Ties on ``cost_key`` go to fewer measurement groups, then less classical CPU.
    """
    layout_matches_model = model["layout"]["qubits"] == layout["qubits"]
    if not layout_matches_model:
        if require_model_layout:
            raise ValueError(f"The model is of layout {model['layout']['qubits']}, but the best layout is "
                             f"{layout['qubits']}; pass the layouts.json the model was built with (--layout-file).")
        logger.warning(f"The model is of layout {model['layout']['qubits']}, not {layout['qubits']}; "
                       f"using its configuration for that layout.")

    candidates = model["configurations"]
    highest = max(c["summary"]["fidelity_mean"] for c in candidates)
    eligible = [c for c in candidates if c["summary"]["fidelity_mean"] >= highest - tolerance]
    chosen = min(eligible, key=lambda c: (
        c["summary"][cost_key], c["summary"]["measurement_groups"], c["summary"]["classical_cpu_s"],
    ))

    def brief(c: dict) -> dict:
        return {"num_terms": c["num_terms"], "reference_shots": c["reference_shots"],
                "fidelity_mean": c["summary"]["fidelity_mean"], cost_key: c["summary"][cost_key],
                "measurement_groups": c["summary"]["measurement_groups"]}

    return {
        "layout_qubits": layout["qubits"],
        "layout_metrics": layout["routed_metrics"],
        "layout_matches_model": layout_matches_model,
        "model_calibration_last_update": model["calibration_last_update"],
        "fidelity_tolerance": tolerance,
        "cost_metric": cost_key,
        "highest_fidelity_mean": highest,
        "eligible": [brief(c) for c in eligible],
        "num_terms": chosen["num_terms"],
        "reference_shots": chosen["reference_shots"],
        "chosen": brief(chosen),
    }


###
# Finding 11: a wait before submission, and refreshing the prepared artifacts after it
###


class _WaitBeforeExecution:
    """PNA-pre that waits once at the submission boundary, after all of its classical preparation.

    ``_before_execution`` runs once per run, after every classical phase and before the
    first job, raw or mitigated, is submitted; optimized PNA calls it before starting its
    concurrent jobs. So the prepared artifacts age by exactly the wait before any of them
    reaches the device.

    A simulator does not drift while it waits, so in simulation ``dispatch`` hands back
    the backend to execute on after the wait: a simulator of the calibration fetched at
    that moment, as the QPU would be by then. On hardware it is None, as the QPU is
    already the device as it is at submission.
    """

    def __init__(self, backend_info, config, wait_seconds: float, dispatch=None) -> None:
        super().__init__(backend_info, config)
        self.wait_seconds = wait_seconds
        self.dispatch = dispatch
        self.wait_milestones: dict[str, float] = {}

    def _before_execution(self, problem) -> None:
        super()._before_execution(problem)
        self.wait_milestones["start_wait"] = time.perf_counter()
        time.sleep(self.wait_seconds)
        self.wait_milestones["end_wait"] = time.perf_counter()
        if self.dispatch is not None:
            self.wait_milestones["start_dispatch_refresh"] = time.perf_counter()
            # The jobs read self.backend_info when they are submitted, so they run on this one
            self.backend_info = self.dispatch()
            self.wait_milestones["end_dispatch_refresh"] = time.perf_counter()


class WaitingPNA_Open(_WaitBeforeExecution, PNA_Open):
    pass


class WaitingPNA_OpenOptimized(_WaitBeforeExecution, PNA_OpenOptimized):
    pass


class DiscardPreparation(Exception):
    """Raised at the submission boundary, so the prepared artifacts are dropped before any job is submitted."""


class StalePNA_OpenOptimized(WaitingPNA_OpenOptimized):
    """Full's initial preparation: basic_9_10's, waited on, then discarded without executing any of it."""

    def _before_execution(self, problem) -> None:
        super()._before_execution(problem)
        raise DiscardPreparation()


def fetch_fresh_device(backend_info):
    """The same device as a new backend object, its calibration fetched from the server now.

    A new object, not a refresh of the one in use, so artifacts prepared on the initial
    snapshot keep reading that snapshot. The service builds a new backend on every call
    and ``refresh`` re-fetches its configuration, properties and target, so nothing
    comes from a cache. A bundled fake device has no service and a fixed calibration,
    so it is returned as it is.
    """
    device = device_of(backend_info)
    if backend_info.service is None:
        logger.warning(f"{device.name} has no service to fetch calibration from; its calibration is fixed.")
        return device
    fresh = backend_info.service.backend(device.name, use_fractional_gates=backend_info.config.use_fractional_gates)
    fresh.refresh()
    return fresh


def calibration_differences(old_device, new_device) -> dict:
    """Calibrated values that differ between two devices' calibrations, counted per parameter.

    The calibration timestamp can move while every value stays the same, so whether a
    refresh found anything new is judged by the values (gate errors and lengths,
    readout errors, T1, T2, frequencies, ...), not by the timestamp.
    """
    def values(device) -> dict:
        properties = calibration_snapshot(device)
        if properties is None:
            raise ValueError(f"no calibration readable from {device}")
        found = {}
        for index, qubit in enumerate(properties.get("qubits", [])):
            for parameter in qubit:
                found[("qubit", index, parameter["name"])] = parameter["value"]
        for gate in properties.get("gates", []):
            for parameter in gate["parameters"]:
                found[(gate["gate"], tuple(gate["qubits"]), parameter["name"])] = parameter["value"]
        return found

    # Only bookkeeping, recorded after the jobs ran: never let it cost a result already paid for
    try:
        old, new = values(old_device), values(new_device)
    except Exception:
        logger.warning("Could not compare the calibrations; recording no comparison.", exc_info=True)
        return {"values_changed": None, "changed_by_parameter": None}
    by_parameter: dict[str, int] = {}
    for key in old.keys() | new.keys():
        if old.get(key) != new.get(key):
            name = f"{'qubit' if key[0] == 'qubit' else 'gate'}.{key[-1]}"
            by_parameter[name] = by_parameter.get(name, 0) + 1
    return {"values_changed": bool(by_parameter), "changed_by_parameter": by_parameter}


def refreshed_backend_info(backend_info, args):
    """The backend to prepare and execute on now: the QPU with fresh calibration, or a simulator of it."""
    device = fetch_fresh_device(backend_info)
    if args.real:
        return dataclasses.replace(backend_info, backend=device, source_backend=device)
    return simulator_info(dataclasses.replace(backend_info, source_backend=device), backend_info.name)


def nonnegative_seconds(value: str) -> float:
    """A wait time in seconds, zero included (the control)."""
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError(f"wait times must be nonnegative seconds, not {value}")
    return seconds


def parse_args():
    parser = argparse.ArgumentParser(description="Run the PNA-pre end-to-end experiment (baseline, basic, basic+F9, basic+F9+F10), and the finding 11 experiment.")
    parser.add_argument("--api-key", type=str, default=None, help="Name of the API key to use, as listed under \"_all_keys\" in --api-file")
    parser.add_argument("--api-file", type=str, default=apikey_file, help="File containing the API key for IBM Quantum Cloud.")
    parser.add_argument("--output-dir", type=str, default=output_dir_base, help="Directory to store the results under (a timestamped run directory is created).")
    parser.add_argument("--run-dir", type=str, default=None, help="Existing run directory to continue: its layouts are reused and model configurations with a result already there are skipped.")
    parser.add_argument("--qasm-file", type=str, default=qasm_program, help="QASM program to run (mirrored).")
    parser.add_argument("--backend-name", type=str, default=backend_name, help="Name of the backend to execute on.")
    parser.add_argument("--real", action="store_true", default=False, help="Running on real QPUs instead of simulation. The model is always built on a simulator of the device.")
    parser.add_argument("--baseline-runs", action="store_true", default=False, help="Enable the baseline run: vanilla PNA-pre, default layout, default configuration (with the profiler)")
    parser.add_argument("--basic-runs", action="store_true", default=False, help="Enable the LLQM-Basic run: optimized PNA-pre, default layout, default configuration (with the profiler)")
    parser.add_argument("--basic-9-runs", action="store_true", default=False, help="Enable the LLQM-Basic + F9 run: optimized PNA-pre, best layout, default configuration (with the profiler)")
    parser.add_argument("--basic-9-10-runs", action="store_true", default=False, help="Enable the LLQM-Basic + F9 + F10 run: optimized PNA-pre, best layout, configuration from the cost-quality model (with the profiler)")
    parser.add_argument("--finding-11-runs", action="store_true", default=False, help="Enable the finding 11 experiment, after any other runs: for every --wait-times value, baseline, basic, basic_9, basic_9_10 and Full (basic_9_10 + F11) each wait that long right before their first QPU job; Full then discards and refreshes its preparation (with the profiler)")
    parser.add_argument("--wait-times", type=nonnegative_seconds, nargs="+", default=None, help="Wait times in seconds for --finding-11-runs (required with it); 0 is the control.")
    parser.add_argument("--layout-file", type=str, default=None, help="layouts.json of an earlier run, to reuse its layouts instead of selecting new ones.")
    parser.add_argument("--model-file", type=str, default=None, help="A stored cost-quality model to use instead of building one.")
    parser.add_argument("--model-out", type=str, default=None, help=f"Where to write the built model (default: <run dir>/{MODEL_FILE_NAME}).")
    parser.add_argument("--model-only", action="store_true", default=False, help="Select the layouts and build the model, but do no end-to-end run.")
    parser.add_argument("--model-repetitions", type=int, default=model_repetitions, help="Repeated estimates of every model configuration.")
    parser.add_argument("--model-variant", type=str, choices=list(MODEL_TECHNIQUES), default=model_variant, help="PNA-pre variant the model runs.")
    parser.add_argument("--term-budgets", type=int, nargs="+", default=model_term_budgets, help="Model grid: measured terms.")
    parser.add_argument("--reference-shots", type=int, nargs="+", default=model_reference_shots, help="Model grid: reference shots per measurement group.")
    parser.add_argument("--default-terms", type=int, default=default_num_terms, help="Measured terms of the default configuration.")
    parser.add_argument("--default-shots", type=int, default=default_reference_shots, help="Reference shots per measurement group of the default configuration.")
    parser.add_argument("--fidelity-tolerance", type=float, default=fidelity_tolerance, help="Configurations within this of the matched layout's highest mean fidelity are eligible.")
    parser.add_argument("--cost-metric", type=str, default=cost_metric, choices=["executed_shots_mitigated_mean", "measurement_groups", "classical_cpu_s", "execution_wall_s_mean"], help="Model summary field the cheapest eligible configuration is chosen by.")
    parser.add_argument("--max-coupling-error", type=float, default=max_coupling_error, help="Couplings with a larger 2q error are excluded from layout selection.")
    parser.add_argument("--max-log10-gamma", type=float, default=max_log10_gamma, help="Largest PNA sampling overhead (log10 gamma) a selected layout may carry.")
    parser.add_argument("--max-candidates", type=int, default=None, help="Proxy-ranked patches per strategy to score; None scores all of them.")
    parser.add_argument("--seed-transpiler", type=int, default=seed_transpiler, help="Transpiler seed for layout selection and the runs.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()

if __name__ == "__main__":

    # Parse command-line arguments
    args = parse_args()

    # A continued run writes into its own directory, a new one into a timestamped one
    output_base_dir = pathlib.Path(args.run_dir or pathlib.Path(args.output_dir) / datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(output_base_dir, exist_ok=True)

    # Set logging level based on verbose flag and configure file logging
    log_file = os.path.join(output_base_dir, "end_to_end_experiments.log")
    log_level = logging.INFO if args.verbose else logging.WARNING

    # Mirror every byte written to stdout/stderr into the log file before logging is
    # configured, so nothing printed by this script or its dependencies is lost.
    tee_stdio_to_file(log_file)

    # Configure logging to write to the console only; the tee above puts it in the
    # file. force=True overrides any root handler an imported library installed.
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stderr)],
        force=True,
    )

    # Route warnings.warn() through logging instead of straight to stderr.
    logging.captureWarnings(True)

    logger.info(f"Logging to file: {log_file}")
    logger.info(f"Output directory: {output_base_dir}")

    # The API key is a credential, so it never reaches the run directory
    with open(os.path.join(output_base_dir, "arguments.json"), "w") as f:
        json.dump({**vars(args), "api_key": "<redacted>" if args.api_key else None}, f, indent=2)

    # basic_9_10 and Full run optimized PNA-pre, so the model they are configured from must describe that variant
    if (args.basic_9_10_runs or args.finding_11_runs) and not args.model_file and args.model_variant != "optimized":
        sys.exit(f"--basic-9-10-runs and --finding-11-runs need a model of optimized PNA-pre, not --model-variant {args.model_variant}.")

    # The finding 11 experiment has no default wait: the wait times are the experiment
    if args.finding_11_runs and not args.wait_times:
        sys.exit("--finding-11-runs needs --wait-times (seconds; 0 is the control).")
    if args.wait_times and not args.finding_11_runs:
        sys.exit("--wait-times only applies to --finding-11-runs.")

    # Load the API key (without one, the simulator falls back to the bundled fake device)
    token = ""
    if os.path.exists(args.api_file):
        try:
            token = load_api_key(args.api_file, args.api_key)
            logger.info(f"API key {args.api_key or 'apikey'} fetched from {args.api_file}.")
        except ValueError as e:
            if args.api_key or args.real:
                sys.exit(str(e))
            logger.warning(f"{e}; simulating the bundled fake device.")
    elif args.api_key or args.real:
        sys.exit(f"--api-key and --real need the API key file, but {args.api_file} does not exist (see --api-file).")
    else:
        logger.warning(f"No API key ({args.api_file} does not exist); simulating the bundled fake device.")

    prog = args.qasm_file

    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    ###
    # Backend Setup
    ###

    if not args.real:
        logger.warning("Simulation mode enabled. Circuits will be executed on a local simulator instead of real QPUs.")
        backend_type = BackendType.IBM.AER_FROM_NOISE
    else:
        logger.warning("Real QPU mode enabled. Circuits will be executed on real quantum hardware.")
        backend_type = BackendType.IBM.REAL_IBM

    backend_config = BackendConfig(
        backend_name=args.backend_name,
        apikey=token or None,
        backend_type=backend_type,
        optimization_level=optimization_level,
        seed_transpiler=args.seed_transpiler,
    )

    backend_info = IBMBackendProvider(backend_config).get_backend()

    if not args.real:
        backend_info = simulator_info(backend_info, backend_info.name)

    logger.info(f"Backend Name: {backend_info.name}")

    working_dir = os.path.join(output_base_dir, args.backend_name, os.path.basename(prog).replace('.qasm', ''))
    os.makedirs(working_dir, exist_ok=True)


    ###
    # Circuit Generation
    ###

    # Load the circuit from the QASM file

    circuit = qiskit.QuantumCircuit.from_qasm_file(prog)

    config = ProblemConfig(problem_type=WorkloadType.Benchmark.QASMBench, num_qubits=circuit.num_qubits, num_gates=circuit.size(), generate_mirror=True)
    problem = QASMBenchmark(config=config, qasm_file=prog).generate()


    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    ###
    # Preparation 1: Layouts (chosen once, then reused by every run through --layout-file)
    ###

    layout_file = os.path.join(output_base_dir, "layouts.json")
    source_layout_file = args.layout_file or (layout_file if os.path.exists(layout_file) else None)

    if source_layout_file:
        with open(source_layout_file, "r") as f:
            layout_record = json.load(f)
        logger.warning(f"Reusing layouts from {source_layout_file}: default {layout_record['layouts']['default']['qubits']}, "
                       f"best {layout_record['layouts']['best']['qubits']}")

        if layout_record["num_qubits"] != problem.circuit.num_qubits:
            raise ValueError(f"{source_layout_file} is for a {layout_record['num_qubits']}-qubit circuit, "
                             f"not {problem.circuit.num_qubits}.")
        if layout_record.get("backend") not in (None, args.backend_name):
            logger.warning(f"{source_layout_file} was selected on {layout_record['backend']}, running on {args.backend_name}.")
        # The best layout is scored, and its runs and model compiled, at one level; a record
        # selected at another would pin these runs to a layout chosen for a different circuit
        if layout_record["layouts"]["best"].get("optimization_level") != best_layout_optimization_level:
            raise ValueError(f"{source_layout_file}'s best layout was selected at optimization level "
                             f"{layout_record['layouts']['best'].get('optimization_level', optimization_level)}, "
                             f"not {best_layout_optimization_level}; select the layouts again.")
        if layout_record.get("seed_transpiler") not in (None, args.seed_transpiler):
            logger.warning(f"{source_layout_file} was scored with seed_transpiler={layout_record['seed_transpiler']}, "
                           f"running with {args.seed_transpiler}: the router may not land where it was scored.")
    else:
        logging.warning("Selecting the default and best layouts...")
        layout_record = select_layouts(backend_info, problem, args)

    # Every run directory carries the layouts it ran on
    with open(layout_file, "w") as f:
        json.dump(layout_record, f, indent=2)


    ###
    # Preparation 2: Cost-quality model (before any run, so the baseline runs after it too)
    ###

    model = None
    # Only basic_9_10 and Full pick their configuration from the model
    needs_model = args.model_only or args.basic_9_10_runs or args.finding_11_runs
    if args.model_file:
        with open(args.model_file, "r") as f:
            model = json.load(f)
        logger.warning(f"Using the cost-quality model {args.model_file} ({model['variant']} PNA-pre on "
                       f"{model['backend']}, calibration {model['calibration_last_update']}, "
                       f"{len(model['configurations'])} configurations).")
        if model.get("version") != MODEL_VERSION:
            raise ValueError(f"{args.model_file} is model version {model.get('version')}, expected {MODEL_VERSION}.")
        # The model is of the frozen best layout and the calibration snapshot it was
        # built on. The circuit, the PNA setup basic_9_10 runs and the layout must
        # match; in simulation so must the snapshot, so the runs see the model's noise.
        # Hardware calibration may have moved on since the model was built, but
        # the backend must still match: physical qubit indices are device-specific.
        if model.get("fingerprint") is None:
            raise ValueError(f"{args.model_file} has no fingerprint, so what it describes is unknown; rebuild it.")
        expected = {
            **model_fingerprint(problem, args.qasm_file, device_of(backend_info), "optimized", args.seed_transpiler),
            "qubits": layout_record["layouts"]["best"]["qubits"],
        }
        mismatch = fingerprint_mismatch(model.get("fingerprint"), expected)
        drift = {"calibration_last_update"} if args.real else set()
        if set(mismatch) - drift:
            raise ValueError(f"{args.model_file} does not describe this experiment ({', '.join(sorted(set(mismatch) - drift))} "
                             f"differ); basic_9_10 runs optimized PNA-pre on {problem.extra_params.get('name')} "
                             f"on layout {expected['qubits']} (pass the model's layouts.json with --layout-file).")
        if mismatch:
            logger.warning(f"{args.model_file} was built with a different {', '.join(mismatch)}.")
    elif needs_model:
        logging.warning(f"Building the cost-quality model on the best layout {layout_record['layouts']['best']['qubits']}: "
                        f"{len(args.term_budgets)} term budgets x {len(args.reference_shots)} reference shots, "
                        f"{args.model_repetitions} repetitions each...")
        start = time.perf_counter()
        model = build_model(backend_info, problem, layout_record, args, os.path.join(output_base_dir, "model_runs"))
        model["build_seconds"] = time.perf_counter() - start

        model_out = args.model_out or os.path.join(output_base_dir, MODEL_FILE_NAME)

        # The calibration snapshot the simulator's noise model was built from, kept with the model
        snapshot_file = os.path.splitext(model_out)[0] + "_calibration.json"
        with open(snapshot_file, "w") as f:
            json.dump(calibration_snapshot(device_of(backend_info)), f, indent=2, default=str)
        model["calibration_snapshot_file"] = os.path.basename(snapshot_file)

        with open(model_out, "w") as f:
            f.write(jsonpickle.encode(model, unpicklable=False, keys=True, indent=4))  # type: ignore
        write_model_csv(model, os.path.splitext(model_out)[0] + ".csv")
        logger.warning(f"Cost-quality model written to {model_out} ({model['build_seconds']:.0f}s).")

    if args.model_only:
        logger.warning("Model only, no end-to-end run.")
        sys.exit(0)


    ###
    # Preparation 3: Configuration selection (finding 10) and the pinned layouts
    ###

    selection = None
    if args.basic_9_10_runs or args.finding_11_runs:
        selection = select_configuration(model, layout_record["layouts"]["best"], args.fidelity_tolerance, args.cost_metric)
        with open(os.path.join(output_base_dir, "selection.json"), "w") as f:
            json.dump(selection, f, indent=2)
        logger.warning(
            f"Finding 10: on the best layout {selection['layout_qubits']}, chose terms={selection['num_terms']}, "
            f"shots/group={selection['reference_shots']} out of {len(selection['eligible'])} eligible "
            f"(highest mean fidelity {selection['highest_fidelity_mean']:.4f})."
        )

    # Pinned once per layout; the runs on the same layout run the same circuit
    pinned_problems = {}
    if args.baseline_runs or args.basic_runs or args.finding_11_runs:
        pinned_problems["default"] = place(backend_info, problem, layout_record["layouts"]["default"]["qubits"], args.seed_transpiler)
    if args.basic_9_runs or args.basic_9_10_runs or args.finding_11_runs:
        pinned_problems["best"] = place(backend_info, problem, layout_record["layouts"]["best"]["qubits"], args.seed_transpiler,
                                        best_layout_optimization_level)


    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    if args.basic_9_10_runs:
        ##
        # LLQM-Basic + F9 + F10: optimized PNA (pre), parallel propagation and 1-norm tiered shots, best layout and
        # configuration from the cost-quality model, with profiler
        ##

        logging.warning("Running LLQM-Basic + F9 + F10 PNA mitigation with optimized qiskit-addon-pna with profiler...")

        technique_config = TechniqueConfig(
            technique=QEMTechnique.PNA,
            provider=QEMProvider.Qiskit.PNA,
            technique_config=PNAConfig(
                max_err_terms=10_000,
                max_obs_terms=10_000,
                num_terms_to_measure=selection["num_terms"],
                precision_tier_fractions=(0.7, 0.2, 0.07)
            ),
            rem_config=REMConfig(
                enabled=False,
                technique=None
            )
        )

        # Best layout (finding 9), reference shots per measurement group from the model (finding 10)
        run_problem = with_shots(pinned_problems["best"], selection["reference_shots"])

        start_profile_basic_9_10()

        baseline_time = time.perf_counter()

        mitigated_result = PNA_OpenOptimized(backend_info, technique_config).run(run_problem)

        stop_time = time.perf_counter() - baseline_time

        stop_profile()

        # Add the start time to the milestones

        execution_time_milestones = {"start": 0.0}
        if 'time_milestones' in mitigated_result.metadata:
            for key, value in mitigated_result.metadata['time_milestones'].items():
                execution_time_milestones[key] = value - baseline_time
        execution_time_milestones["end"] = stop_time
        execution_time_milestones["total"] = stop_time

        # Consolidated execution results:
        execution_results = consolidate_execution_results(mitigated_result)
        mitigated_result.metadata["results_metadata"] = execution_results.metadata

        with open(f"{working_dir}/pna_basic_9_10_result.json", "w") as f:
            data = {
                "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                "mitigated_value": float(mitigated_result.mitigated_value),
                "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                "job_id": execution_results.job_ids,
                "quantum_usage_data": execution_results.quantum_usage_data,
                "backend_data": execution_results.backend_data,
                "metadata": mitigated_result.metadata,
                "execution_time_milestones": execution_time_milestones,
                "layout": layout_record["layouts"]["best"],
                "configuration": {"num_terms_to_measure": selection["num_terms"], "shots_per_group": selection["reference_shots"]},
                "selection": selection,
            }
            f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


    ################################################################################################################


    if args.basic_9_runs:
        ##
        # LLQM-Basic + F9: optimized PNA (pre), parallel propagation and 1-norm tiered shots, best layout and
        # default configuration, with profiler
        ##

        logging.warning("Running LLQM-Basic + F9 PNA mitigation with optimized qiskit-addon-pna with profiler...")

        technique_config = TechniqueConfig(
            technique=QEMTechnique.PNA,
            provider=QEMProvider.Qiskit.PNA,
            technique_config=PNAConfig(
                max_err_terms=10_000,
                max_obs_terms=10_000,
                num_terms_to_measure=args.default_terms,
                precision_tier_fractions=(0.7, 0.2, 0.07)
            ),
            rem_config=REMConfig(
                enabled=False,
                technique=None
            )
        )

        # Best layout (finding 9), default reference shots per measurement group
        run_problem = with_shots(pinned_problems["best"], args.default_shots)

        start_profile_basic_9()

        baseline_time = time.perf_counter()

        mitigated_result = PNA_OpenOptimized(backend_info, technique_config).run(run_problem)

        stop_time = time.perf_counter() - baseline_time

        stop_profile()

        # Add the start time to the milestones

        execution_time_milestones = {"start": 0.0}
        if 'time_milestones' in mitigated_result.metadata:
            for key, value in mitigated_result.metadata['time_milestones'].items():
                execution_time_milestones[key] = value - baseline_time
        execution_time_milestones["end"] = stop_time
        execution_time_milestones["total"] = stop_time

        # Consolidated execution results:
        execution_results = consolidate_execution_results(mitigated_result)
        mitigated_result.metadata["results_metadata"] = execution_results.metadata

        with open(f"{working_dir}/pna_basic_9_result.json", "w") as f:
            data = {
                "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                "mitigated_value": float(mitigated_result.mitigated_value),
                "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                "job_id": execution_results.job_ids,
                "quantum_usage_data": execution_results.quantum_usage_data,
                "backend_data": execution_results.backend_data,
                "metadata": mitigated_result.metadata,
                "execution_time_milestones": execution_time_milestones,
                "layout": layout_record["layouts"]["best"],
                "configuration": {"num_terms_to_measure": args.default_terms, "shots_per_group": args.default_shots},
            }
            f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


    ################################################################################################################


    if args.basic_runs:
        ##
        # LLQM-Basic: optimized PNA (pre), parallel propagation and 1-norm tiered shots, default layout and
        # configuration, with profiler
        ##

        logging.warning("Running LLQM-Basic PNA mitigation with optimized qiskit-addon-pna with profiler...")

        technique_config = TechniqueConfig(
            technique=QEMTechnique.PNA,
            provider=QEMProvider.Qiskit.PNA,
            technique_config=PNAConfig(
                max_err_terms=10_000,
                max_obs_terms=10_000,
                num_terms_to_measure=args.default_terms,
                precision_tier_fractions=(0.7, 0.2, 0.07)
            ),
            rem_config=REMConfig(
                enabled=False,
                technique=None
            )
        )

        # Default layout, default reference shots per measurement group
        run_problem = with_shots(pinned_problems["default"], args.default_shots)

        start_profile_basic()

        baseline_time = time.perf_counter()

        mitigated_result = PNA_OpenOptimized(backend_info, technique_config).run(run_problem)

        stop_time = time.perf_counter() - baseline_time

        stop_profile()

        # Add the start time to the milestones

        execution_time_milestones = {"start": 0.0}
        if 'time_milestones' in mitigated_result.metadata:
            for key, value in mitigated_result.metadata['time_milestones'].items():
                execution_time_milestones[key] = value - baseline_time
        execution_time_milestones["end"] = stop_time
        execution_time_milestones["total"] = stop_time

        # Consolidated execution results:
        execution_results = consolidate_execution_results(mitigated_result)
        mitigated_result.metadata["results_metadata"] = execution_results.metadata

        with open(f"{working_dir}/pna_basic_result.json", "w") as f:
            data = {
                "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                "mitigated_value": float(mitigated_result.mitigated_value),
                "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                "job_id": execution_results.job_ids,
                "quantum_usage_data": execution_results.quantum_usage_data,
                "backend_data": execution_results.backend_data,
                "metadata": mitigated_result.metadata,
                "execution_time_milestones": execution_time_milestones,
                "layout": layout_record["layouts"]["default"],
                "configuration": {"num_terms_to_measure": args.default_terms, "shots_per_group": args.default_shots},
            }
            f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


    ################################################################################################################


    if args.baseline_runs:
        ##
        # Baseline: vanilla PNA (pre) with qiskit-addon-pna (open source), default layout and configuration, with profiler
        ##

        logging.warning("Running baseline PNA mitigation with qiskit-addon-pna with profiler...")

        technique_config = TechniqueConfig(
            technique=QEMTechnique.PNA,
            provider=QEMProvider.Qiskit.PNA,
            technique_config=PNAConfig(
                max_err_terms=10_000,
                max_obs_terms=10_000,
                num_terms_to_measure=args.default_terms
            ),
            rem_config=REMConfig(
                enabled=False,
                technique=None
            )
        )

        # Default layout, default shots per measurement group
        run_problem = with_shots(pinned_problems["default"], args.default_shots)

        start_profile_baseline()

        baseline_time = time.perf_counter()

        mitigated_result = PNA_Open(backend_info, technique_config).run(run_problem)

        stop_time = time.perf_counter() - baseline_time

        stop_profile()

        # Add the start time to the milestones

        execution_time_milestones = {"start": 0.0}
        if 'time_milestones' in mitigated_result.metadata:
            for key, value in mitigated_result.metadata['time_milestones'].items():
                execution_time_milestones[key] = value - baseline_time
        execution_time_milestones["end"] = stop_time
        execution_time_milestones["total"] = stop_time

        # Consolidated execution results:
        execution_results = consolidate_execution_results(mitigated_result)
        mitigated_result.metadata["results_metadata"] = execution_results.metadata

        with open(f"{working_dir}/pna_baseline_result.json", "w") as f:
            data = {
                "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                "mitigated_value": float(mitigated_result.mitigated_value),
                "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                "job_id": execution_results.job_ids,
                "quantum_usage_data": execution_results.quantum_usage_data,
                "backend_data": execution_results.backend_data,
                "metadata": mitigated_result.metadata,
                "execution_time_milestones": execution_time_milestones,
                "layout": layout_record["layouts"]["default"],
                "configuration": {"num_terms_to_measure": args.default_terms, "shots_per_group": args.default_shots},
            }
            f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    if args.finding_11_runs:
        ##
        # Finding 11: for every wait time, each run prepares as usual and then waits that long at the submission
        # boundary, right before its first QPU job. The first four then submit what they prepared; Full discards
        # its preparation, refreshes calibration, layout and configuration, prepares again from scratch and
        # submits at once. All with profiler.
        ##

        # A simulator does not drift while it waits, so in simulation every run executes on a
        # simulator of the calibration fetched right after its wait, as the QPU would be by then
        dispatch = (None if args.real or backend_info.service is None
                    else (lambda: refreshed_backend_info(backend_info, args)))
        initial_calibration = calibration_last_update(device_of(backend_info))

        for wait_time in args.wait_times:

            wait_dir = os.path.join(working_dir, "finding_11", f"wait_{wait_time:g}s")

            logging.warning(f"Finding 11: running the five variants with a {wait_time:g}s wait before submission...")


            ############################################################################################################


            ##
            # F11 Baseline: vanilla PNA (pre), default layout and configuration, wait before submission
            ##

            logging.warning(f"Running F11 baseline PNA mitigation (wait {wait_time:g}s) with profiler...")

            technique_config = TechniqueConfig(
                technique=QEMTechnique.PNA,
                provider=QEMProvider.Qiskit.PNA,
                technique_config=PNAConfig(
                    max_err_terms=10_000,
                    max_obs_terms=10_000,
                    num_terms_to_measure=args.default_terms
                ),
                rem_config=REMConfig(
                    enabled=False,
                    technique=None
                )
            )

            # Default layout, default shots per measurement group
            run_problem = with_shots(pinned_problems["default"], args.default_shots)

            run_dir = os.path.join(wait_dir, "baseline")
            os.makedirs(run_dir, exist_ok=True)

            start_profile_finding_11(run_dir, "baseline", wait_time)

            baseline_time = time.perf_counter()

            technique = WaitingPNA_Open(backend_info, technique_config, wait_time, dispatch)
            mitigated_result = technique.run(run_problem)

            stop_time = time.perf_counter() - baseline_time

            stop_profile()

            # Add the start time to the milestones

            execution_time_milestones = {"start": 0.0}
            if 'time_milestones' in mitigated_result.metadata:
                for key, value in mitigated_result.metadata['time_milestones'].items():
                    execution_time_milestones[key] = value - baseline_time
            for key, value in technique.wait_milestones.items():
                execution_time_milestones[key] = value - baseline_time
            execution_time_milestones["end"] = stop_time
            execution_time_milestones["total"] = stop_time

            # Consolidated execution results:
            execution_results = consolidate_execution_results(mitigated_result)
            mitigated_result.metadata["results_metadata"] = execution_results.metadata

            with open(f"{run_dir}/pna_baseline_result.json", "w") as f:
                data = {
                    "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                    "mitigated_value": float(mitigated_result.mitigated_value),
                    "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                    "job_id": execution_results.job_ids,
                    "quantum_usage_data": execution_results.quantum_usage_data,
                    "backend_data": execution_results.backend_data,
                    "metadata": mitigated_result.metadata,
                    "execution_time_milestones": execution_time_milestones,
                    "layout": layout_record["layouts"]["default"],
                    "configuration": {"num_terms_to_measure": args.default_terms, "shots_per_group": args.default_shots},
                    "finding_11": {
                        "variant": "baseline",
                        "wait_seconds": wait_time,
                        "prepared_calibration_last_update": initial_calibration,
                        "executed_on_fresh_simulator": dispatch is not None,
                        "executed_calibration_last_update": calibration_last_update(device_of(technique.backend_info)) if dispatch else None,
                        # The timestamp can move with no value changed, so the values are compared
                        "executed_calibration_differences": (calibration_differences(device_of(backend_info), device_of(technique.backend_info))
                                                             if dispatch else None),
                    },
                }
                f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ############################################################################################################


            ##
            # F11 LLQM-Basic: optimized PNA (pre), default layout and configuration, wait before submission
            ##

            logging.warning(f"Running F11 LLQM-Basic PNA mitigation (wait {wait_time:g}s) with profiler...")

            technique_config = TechniqueConfig(
                technique=QEMTechnique.PNA,
                provider=QEMProvider.Qiskit.PNA,
                technique_config=PNAConfig(
                    max_err_terms=10_000,
                    max_obs_terms=10_000,
                    num_terms_to_measure=args.default_terms,
                    precision_tier_fractions=(0.7, 0.2, 0.07)
                ),
                rem_config=REMConfig(
                    enabled=False,
                    technique=None
                )
            )

            # Default layout, default reference shots per measurement group
            run_problem = with_shots(pinned_problems["default"], args.default_shots)

            run_dir = os.path.join(wait_dir, "basic")
            os.makedirs(run_dir, exist_ok=True)

            start_profile_finding_11(run_dir, "basic", wait_time)

            baseline_time = time.perf_counter()

            technique = WaitingPNA_OpenOptimized(backend_info, technique_config, wait_time, dispatch)
            mitigated_result = technique.run(run_problem)

            stop_time = time.perf_counter() - baseline_time

            stop_profile()

            # Add the start time to the milestones

            execution_time_milestones = {"start": 0.0}
            if 'time_milestones' in mitigated_result.metadata:
                for key, value in mitigated_result.metadata['time_milestones'].items():
                    execution_time_milestones[key] = value - baseline_time
            for key, value in technique.wait_milestones.items():
                execution_time_milestones[key] = value - baseline_time
            execution_time_milestones["end"] = stop_time
            execution_time_milestones["total"] = stop_time

            # Consolidated execution results:
            execution_results = consolidate_execution_results(mitigated_result)
            mitigated_result.metadata["results_metadata"] = execution_results.metadata

            with open(f"{run_dir}/pna_basic_result.json", "w") as f:
                data = {
                    "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                    "mitigated_value": float(mitigated_result.mitigated_value),
                    "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                    "job_id": execution_results.job_ids,
                    "quantum_usage_data": execution_results.quantum_usage_data,
                    "backend_data": execution_results.backend_data,
                    "metadata": mitigated_result.metadata,
                    "execution_time_milestones": execution_time_milestones,
                    "layout": layout_record["layouts"]["default"],
                    "configuration": {"num_terms_to_measure": args.default_terms, "shots_per_group": args.default_shots},
                    "finding_11": {
                        "variant": "basic",
                        "wait_seconds": wait_time,
                        "prepared_calibration_last_update": initial_calibration,
                        "executed_on_fresh_simulator": dispatch is not None,
                        "executed_calibration_last_update": calibration_last_update(device_of(technique.backend_info)) if dispatch else None,
                        # The timestamp can move with no value changed, so the values are compared
                        "executed_calibration_differences": (calibration_differences(device_of(backend_info), device_of(technique.backend_info))
                                                             if dispatch else None),
                    },
                }
                f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ############################################################################################################


            ##
            # F11 LLQM-Basic + F9: optimized PNA (pre), best layout and default configuration, wait before submission
            ##

            logging.warning(f"Running F11 LLQM-Basic + F9 PNA mitigation (wait {wait_time:g}s) with profiler...")

            technique_config = TechniqueConfig(
                technique=QEMTechnique.PNA,
                provider=QEMProvider.Qiskit.PNA,
                technique_config=PNAConfig(
                    max_err_terms=10_000,
                    max_obs_terms=10_000,
                    num_terms_to_measure=args.default_terms,
                    precision_tier_fractions=(0.7, 0.2, 0.07)
                ),
                rem_config=REMConfig(
                    enabled=False,
                    technique=None
                )
            )

            # Best layout (finding 9), default reference shots per measurement group
            run_problem = with_shots(pinned_problems["best"], args.default_shots)

            run_dir = os.path.join(wait_dir, "basic_9")
            os.makedirs(run_dir, exist_ok=True)

            start_profile_finding_11(run_dir, "basic_9", wait_time)

            baseline_time = time.perf_counter()

            technique = WaitingPNA_OpenOptimized(backend_info, technique_config, wait_time, dispatch)
            mitigated_result = technique.run(run_problem)

            stop_time = time.perf_counter() - baseline_time

            stop_profile()

            # Add the start time to the milestones

            execution_time_milestones = {"start": 0.0}
            if 'time_milestones' in mitigated_result.metadata:
                for key, value in mitigated_result.metadata['time_milestones'].items():
                    execution_time_milestones[key] = value - baseline_time
            for key, value in technique.wait_milestones.items():
                execution_time_milestones[key] = value - baseline_time
            execution_time_milestones["end"] = stop_time
            execution_time_milestones["total"] = stop_time

            # Consolidated execution results:
            execution_results = consolidate_execution_results(mitigated_result)
            mitigated_result.metadata["results_metadata"] = execution_results.metadata

            with open(f"{run_dir}/pna_basic_9_result.json", "w") as f:
                data = {
                    "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                    "mitigated_value": float(mitigated_result.mitigated_value),
                    "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                    "job_id": execution_results.job_ids,
                    "quantum_usage_data": execution_results.quantum_usage_data,
                    "backend_data": execution_results.backend_data,
                    "metadata": mitigated_result.metadata,
                    "execution_time_milestones": execution_time_milestones,
                    "layout": layout_record["layouts"]["best"],
                    "configuration": {"num_terms_to_measure": args.default_terms, "shots_per_group": args.default_shots},
                    "finding_11": {
                        "variant": "basic_9",
                        "wait_seconds": wait_time,
                        "prepared_calibration_last_update": initial_calibration,
                        "executed_on_fresh_simulator": dispatch is not None,
                        "executed_calibration_last_update": calibration_last_update(device_of(technique.backend_info)) if dispatch else None,
                        # The timestamp can move with no value changed, so the values are compared
                        "executed_calibration_differences": (calibration_differences(device_of(backend_info), device_of(technique.backend_info))
                                                             if dispatch else None),
                    },
                }
                f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ############################################################################################################


            ##
            # F11 LLQM-Basic + F9 + F10: optimized PNA (pre), best layout and configuration from the cost-quality model,
            # wait before submission
            ##

            logging.warning(f"Running F11 LLQM-Basic + F9 + F10 PNA mitigation (wait {wait_time:g}s) with profiler...")

            technique_config = TechniqueConfig(
                technique=QEMTechnique.PNA,
                provider=QEMProvider.Qiskit.PNA,
                technique_config=PNAConfig(
                    max_err_terms=10_000,
                    max_obs_terms=10_000,
                    num_terms_to_measure=selection["num_terms"],
                    precision_tier_fractions=(0.7, 0.2, 0.07)
                ),
                rem_config=REMConfig(
                    enabled=False,
                    technique=None
                )
            )

            # Best layout (finding 9), reference shots per measurement group from the model (finding 10)
            run_problem = with_shots(pinned_problems["best"], selection["reference_shots"])

            run_dir = os.path.join(wait_dir, "basic_9_10")
            os.makedirs(run_dir, exist_ok=True)

            start_profile_finding_11(run_dir, "basic_9_10", wait_time)

            baseline_time = time.perf_counter()

            technique = WaitingPNA_OpenOptimized(backend_info, technique_config, wait_time, dispatch)
            mitigated_result = technique.run(run_problem)

            stop_time = time.perf_counter() - baseline_time

            stop_profile()

            # Add the start time to the milestones

            execution_time_milestones = {"start": 0.0}
            if 'time_milestones' in mitigated_result.metadata:
                for key, value in mitigated_result.metadata['time_milestones'].items():
                    execution_time_milestones[key] = value - baseline_time
            for key, value in technique.wait_milestones.items():
                execution_time_milestones[key] = value - baseline_time
            execution_time_milestones["end"] = stop_time
            execution_time_milestones["total"] = stop_time

            # Consolidated execution results:
            execution_results = consolidate_execution_results(mitigated_result)
            mitigated_result.metadata["results_metadata"] = execution_results.metadata

            with open(f"{run_dir}/pna_basic_9_10_result.json", "w") as f:
                data = {
                    "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                    "mitigated_value": float(mitigated_result.mitigated_value),
                    "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                    "job_id": execution_results.job_ids,
                    "quantum_usage_data": execution_results.quantum_usage_data,
                    "backend_data": execution_results.backend_data,
                    "metadata": mitigated_result.metadata,
                    "execution_time_milestones": execution_time_milestones,
                    "layout": layout_record["layouts"]["best"],
                    "configuration": {"num_terms_to_measure": selection["num_terms"], "shots_per_group": selection["reference_shots"]},
                    "selection": selection,
                    "finding_11": {
                        "variant": "basic_9_10",
                        "wait_seconds": wait_time,
                        "prepared_calibration_last_update": initial_calibration,
                        "executed_on_fresh_simulator": dispatch is not None,
                        "executed_calibration_last_update": calibration_last_update(device_of(technique.backend_info)) if dispatch else None,
                        # The timestamp can move with no value changed, so the values are compared
                        "executed_calibration_differences": (calibration_differences(device_of(backend_info), device_of(technique.backend_info))
                                                             if dispatch else None),
                    },
                }
                f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ############################################################################################################


            ##
            # F11 Full (LLQM-Basic + F9 + F10 + F11): prepares exactly as basic_9_10 does and waits, then discards that
            # preparation before any job is submitted, fetches fresh calibration, re-selects the layout (level 3, under
            # the overhead cap) and the configuration (cost-quality model), prepares again from scratch (noise model
            # and propagation included) and submits at once, without a second wait
            ##

            logging.warning(f"Running F11 Full PNA mitigation (wait {wait_time:g}s, then refresh) with profiler...")

            technique_config = TechniqueConfig(
                technique=QEMTechnique.PNA,
                provider=QEMProvider.Qiskit.PNA,
                technique_config=PNAConfig(
                    max_err_terms=10_000,
                    max_obs_terms=10_000,
                    num_terms_to_measure=selection["num_terms"],
                    precision_tier_fractions=(0.7, 0.2, 0.07)
                ),
                rem_config=REMConfig(
                    enabled=False,
                    technique=None
                )
            )

            # Same initial snapshot, best layout, compiled circuit and configuration as basic_9_10
            run_problem = with_shots(pinned_problems["best"], selection["reference_shots"])

            run_dir = os.path.join(wait_dir, "full")
            os.makedirs(run_dir, exist_ok=True)

            start_profile_finding_11(run_dir, "full", wait_time)

            baseline_time = time.perf_counter()

            # -- Initial preparation and the wait; discarded at the submission boundary, so no job runs --
            stale = StalePNA_OpenOptimized(backend_info, technique_config, wait_time)
            try:
                stale.run(run_problem)
                raise RuntimeError("Full's initial preparation reached execution instead of being discarded.")
            except DiscardPreparation:
                pass
            wait_milestones = stale.wait_milestones
            del stale

            # -- Refresh: calibration, layout and configuration, from the device as it is now --
            refresh_milestones = {"start_refresh": time.perf_counter()}

            fresh_backend_info = refreshed_backend_info(backend_info, args)
            fresh_calibration = calibration_last_update(device_of(fresh_backend_info))
            refresh_milestones["end_calibration_fetch"] = time.perf_counter()

            fresh_layout_record = select_layouts(fresh_backend_info, problem, args)
            fresh_layout = fresh_layout_record["layouts"]["best"]
            refresh_milestones["end_layout_selection"] = time.perf_counter()

            fresh_selection = select_configuration(model, fresh_layout, args.fidelity_tolerance, args.cost_metric,
                                                   require_model_layout=False)
            fresh_problem = with_shots(
                place(fresh_backend_info, problem, fresh_layout["qubits"], args.seed_transpiler, best_layout_optimization_level),
                fresh_selection["reference_shots"],
            )
            refresh_milestones["end_refresh_selection"] = time.perf_counter()

            logger.warning(
                f"F11 Full refresh: calibration {initial_calibration} -> {fresh_calibration}, "
                f"layout {layout_record['layouts']['best']['qubits']} -> {fresh_layout['qubits']}, "
                f"terms/shots {selection['num_terms']}/{selection['reference_shots']} -> "
                f"{fresh_selection['num_terms']}/{fresh_selection['reference_shots']}"
            )

            technique_config = TechniqueConfig(
                technique=QEMTechnique.PNA,
                provider=QEMProvider.Qiskit.PNA,
                technique_config=PNAConfig(
                    max_err_terms=10_000,
                    max_obs_terms=10_000,
                    num_terms_to_measure=fresh_selection["num_terms"],
                    precision_tier_fractions=(0.7, 0.2, 0.07)
                ),
                rem_config=REMConfig(
                    enabled=False,
                    technique=None
                )
            )

            # -- Refreshed preparation from scratch (new noise model and propagation), submitted at once --
            mitigated_result = PNA_OpenOptimized(fresh_backend_info, technique_config).run(fresh_problem)
            # Reuse the timestamp captured before any execution jobs are launched:
            # refresh includes noise generation and propagation, but not job execution.
            refresh_milestones["end_refresh"] = mitigated_result.metadata["time_milestones"]["start_executions"]

            stop_time = time.perf_counter() - baseline_time

            stop_profile()

            # Add the start time to the milestones; the PNA phases are the refreshed preparation's

            execution_time_milestones = {"start": 0.0, "start_initial_preparation": 0.0}
            for key, value in wait_milestones.items():
                execution_time_milestones[key] = value - baseline_time
            execution_time_milestones["end_initial_preparation"] = execution_time_milestones["start_wait"]
            for key, value in refresh_milestones.items():
                execution_time_milestones[key] = value - baseline_time
            if 'time_milestones' in mitigated_result.metadata:
                for key, value in mitigated_result.metadata['time_milestones'].items():
                    execution_time_milestones[key] = value - baseline_time
            execution_time_milestones["end"] = stop_time
            execution_time_milestones["total"] = stop_time

            # Consolidated execution results:
            execution_results = consolidate_execution_results(mitigated_result)
            mitigated_result.metadata["results_metadata"] = execution_results.metadata

            with open(f"{run_dir}/pna_full_result.json", "w") as f:
                data = {
                    "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                    "mitigated_value": float(mitigated_result.mitigated_value),
                    "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                    "job_id": execution_results.job_ids,
                    "quantum_usage_data": execution_results.quantum_usage_data,
                    "backend_data": execution_results.backend_data,
                    "metadata": mitigated_result.metadata,
                    "execution_time_milestones": execution_time_milestones,
                    "layout": fresh_layout,
                    "configuration": {"num_terms_to_measure": fresh_selection["num_terms"], "shots_per_group": fresh_selection["reference_shots"]},
                    "selection": fresh_selection,
                    "finding_11": {
                        "variant": "full",
                        "wait_seconds": wait_time,
                        "initial": {
                            "calibration_last_update": initial_calibration,
                            "layout": layout_record["layouts"]["best"],
                            "configuration": {"num_terms_to_measure": selection["num_terms"], "shots_per_group": selection["reference_shots"]},
                        },
                        "refreshed": {
                            "calibration_last_update": fresh_calibration,
                            # The timestamp can move with no value changed, so the values decide
                            "calibration_timestamp_changed": fresh_calibration != initial_calibration,
                            "calibration_differences": calibration_differences(device_of(backend_info), device_of(fresh_backend_info)),
                            "layout_changed": fresh_layout["qubits"] != layout_record["layouts"]["best"]["qubits"],
                            "configuration_changed": (fresh_selection["num_terms"], fresh_selection["reference_shots"])
                                                     != (selection["num_terms"], selection["reference_shots"]),
                            "layout_record": fresh_layout_record,
                        },
                    },
                }
                f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore
