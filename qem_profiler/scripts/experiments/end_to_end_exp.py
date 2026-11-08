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
    candidates of ``qubit_selection.py`` and the default layout, CWA recorded.
  * Finding 10: an offline cost-quality model, built from simulator runs over
    ``model_layout_tiers`` layouts x ``model_term_budgets`` x
    ``model_reference_shots`` before any run, and stored as its own file.
    The best layout is matched to the model's closest layout (routed log-ESP and
    CWA), and the cheapest configuration within ``fidelity_tolerance`` of that
    layout's highest fidelity is chosen.
  * Finding 11 (artifact freshness) is evaluated separately, not here.

All preparation happens before the first run:

  1. Layouts: the default and best layouts, plus the model's layouts spanning
     good, intermediate and degraded calibration quality, scored once and saved
     to ``layouts.json``. ``--layout-file`` reuses them.
  2. Cost-quality model (no profiler): every configuration of every model layout
     is run ``--model-repetitions`` times on a simulator of the device. The
     propagation does not depend on the term or shot budget, so it runs once per
     layout and every configuration of that layout measures cuts of the same
     observable. Classical phases are metered separately from the simulator
     execution. Saved to ``pna_cost_quality_model.json``; ``--model-file`` reuses
     a stored one and ``--model-only`` stops after building it.
  3. Configuration selection for ``basic_9_10``, saved to ``selection.json``.

Then each run has its own section, as in ``motivational_exp.py``, enabled by its
flag (``--baseline-runs``, ``--basic-runs``, ``--basic-9-runs``,
``--basic-9-10-runs``) and always in the order of the table above.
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
from qem_profiler.src.utils.helpers import compute_layout_error_metrics, consolidate_execution_results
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
# Layouts per calibration-quality tier, best tier first
model_layout_tiers = {"good": 2, "intermediate": 2, "degraded": 2}
# Repeated estimates of every configuration
model_repetitions = 1
# The PNA-pre variant the model describes: the one basic_9_10 runs
model_variant = "optimized"
# A configuration is eligible within this much of the layout's highest mean fidelity
fidelity_tolerance = 0.05
# Among the eligible configurations the cheapest by this summary field wins
cost_metric = "executed_shots_mitigated_mean"

###
# Layout and Transpilation Parameters
###

# Optimization level 0 keeps the pinned layout and the mirror (U, barrier, U^dagger)
optimization_level = 0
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

apikey_file = HOME + "/Github/xlab/llqm/apikey.json"

output_dir_base = HOME + "/data/end_to_end_experiments"

MODEL_FILE_NAME = "pna_cost_quality_model.json"
MODEL_VERSION = 1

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


def place(backend_info, problem: GeneratedProblem, physical_qubits: list[int] | None, seed: int) -> GeneratedProblem:
    """Transpile the problem onto the given physical qubits (None: the transpiler's own) and map its observable.

    Transpiled against the calibrated device, so under Aer the circuit carries the
    device's qubit indices and the device noise model hits the chosen qubits (the
    idle ones are truncated by the simulator). The observable follows the final
    layout, routing permutation included. PNA's own level-0 transpilation of the
    result must then be a no-op, which is checked here.
    """
    pm = generate_preset_pass_manager(
        backend=device_of(backend_info),
        optimization_level=optimization_level,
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


def routed_metrics(device, problem: GeneratedProblem, physical_qubits: list[int] | None, seed: int) -> dict:
    """ESP and CWA of the measured circuit routed onto a placement, as qubit_selection scores it.

    Measured, so readout error counts, and with the run's pass manager and seed.
    """
    measured = problem.circuit.copy()
    measured.measure_all()
    pm = generate_preset_pass_manager(
        backend=device,
        optimization_level=optimization_level,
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
                 metrics: dict | None, seed: int, **extra) -> dict:
    """Record of one layout: its placement, routed-circuit metrics and PNA sampling overhead."""
    pinned = place(backend_info, problem, physical_qubits, seed)
    return {
        **extra,
        "qubits": pinned.extra_params["initial_layout"],
        "routed_metrics": (metrics if metrics is not None
                           else routed_metrics(device_of(backend_info), problem, physical_qubits, seed)),
        "sampling_overhead": sampling_overhead(backend_info, pinned),
    }


def select_layouts(backend_info, problem: GeneratedProblem, args) -> dict:
    """Score every candidate placement once, then pick the default, best and model layouts.

    * default: the transpiler's own layout at optimization level 0.
    * best (finding 9): the highest routed-circuit ESP among qubit_selection's
      candidates under the sampling-overhead cap and the default layout.
    * model layouts (finding 10): ``model_layout_tiers`` placements at evenly
      spaced routed log-ESP between the best placement and the worst one under
      the cap, each on its own qubits, labelled by tier from the best end.
    """
    device = device_of(backend_info)
    errors = extract_device_errors(device).drop_couplings_above(args.max_coupling_error)

    measured = problem.circuit.copy()
    measured.measure_all()

    start = time.perf_counter()
    scored = score_placements_for_circuit(
        errors, measured, device,
        optimization_level=optimization_level,
        seed_transpiler=args.seed_transpiler,
        max_candidates=args.max_candidates,
    )
    scoring_seconds = time.perf_counter() - start

    overheads: dict[tuple[int, ...], dict] = {}

    def accepted(index: int) -> bool:
        order = tuple(scored[index][0])
        if order not in overheads:
            overheads[order] = sampling_overhead(backend_info, place(backend_info, problem, list(order), args.seed_transpiler))
            logger.info(f"Placement {list(order)}: log ESP {scored[index][1].log_expected_success_probability:.3f}, "
                        f"log10 gamma {overheads[order]['log10_gamma']:.2f}")
        return overheads[order]["log10_gamma"] <= args.max_log10_gamma

    # -- Best layout (finding 9): the first placement PNA can run on, against the default --
    start = time.perf_counter()
    first = next((i for i in range(len(scored)) if accepted(i)), None)
    if first is None:
        raise ValueError(f"None of the {len(scored)} placements is under log10 gamma {args.max_log10_gamma}.")

    default = layout_entry(backend_info, problem, None, None, args.seed_transpiler, strategy="default")
    candidate = layout_entry(backend_info, problem, scored[first][0], scored[first][1].to_dict(),
                             args.seed_transpiler, strategy="highest_routed_esp")
    default_wins = (default["routed_metrics"]["log_expected_success_probability"]
                    >= candidate["routed_metrics"]["log_expected_success_probability"])
    best = {**(default if default_wins else candidate), "strategy": "default" if default_wins else "highest_routed_esp"}
    selection_seconds = time.perf_counter() - start + scoring_seconds

    logger.warning(
        f"Default layout {default['qubits']}: log ESP {default['routed_metrics']['log_expected_success_probability']:.3f}, "
        f"CWA {default['routed_metrics']['circuit_weighted_avg_error']:.4g}, "
        f"log10 gamma {default['sampling_overhead']['log10_gamma']:.2f}"
    )
    logger.warning(
        f"Best layout {best['qubits']} ({best['strategy']}): "
        f"log ESP {best['routed_metrics']['log_expected_success_probability']:.3f}, "
        f"CWA {best['routed_metrics']['circuit_weighted_avg_error']:.4g}, "
        f"log10 gamma {best['sampling_overhead']['log10_gamma']:.2f} "
        f"({len(scored)} placements scored, {selection_seconds:.1f}s)"
    )
    if default_wins:
        logger.warning("The default layout has the highest routed ESP: basic_9 runs on the same layout as basic.")

    # -- Model layouts (finding 10): an even spread of log ESP over what PNA can run on --
    # Overhead need not fall in ESP order, so every placement's overhead is computed
    # (one noise-model build each, no propagation or simulation) and the spread is
    # taken over the placements under the cap.
    start = time.perf_counter()
    feasible = [i for i in range(len(scored)) if accepted(i)]
    logger.warning(f"{len(feasible)} of {len(scored)} placements are under log10 gamma {args.max_log10_gamma} "
                   f"({time.perf_counter() - start:.1f}s).")

    log_esp = np.array([metrics.log_expected_success_probability for _, metrics in scored])
    num_layouts = sum(model_layout_tiers.values())
    targets = np.linspace(log_esp[feasible[0]], log_esp[feasible[-1]], num_layouts)
    tiers = [tier for tier, count in model_layout_tiers.items() for _ in range(count)]

    model_layouts, used = {}, set()
    for k, (target, tier) in enumerate(zip(targets, tiers)):
        unused = [i for i in feasible if frozenset(scored[i][0]) not in used]
        if not unused:
            raise ValueError(f"No unused placement under the overhead cap near log ESP {target:.3f}: "
                             f"{num_layouts} layouts on distinct qubits need more candidates "
                             f"(raise --max-candidates or --max-log10-gamma).")
        index = min(unused, key=lambda i: abs(log_esp[i] - target))
        used.add(frozenset(scored[index][0]))

        layout_id = f"{tier}_{sum(t == tier for t in tiers[:k]) + 1}"
        model_layouts[layout_id] = {
            "tier": tier,
            "target_log_esp": float(target),
            "qubits": scored[index][0],
            "routed_metrics": scored[index][1].to_dict(),
            "sampling_overhead": overheads[tuple(scored[index][0])],
        }
        logger.warning(f"Model layout {layout_id} {scored[index][0]}: log ESP {log_esp[index]:.3f} "
                       f"(target {target:.3f}), CWA {scored[index][1].circuit_weighted_avg_error:.4g}, "
                       f"log10 gamma {overheads[tuple(scored[index][0])]['log10_gamma']:.2f}")

    return {
        "backend": getattr(device, "name", None),
        "circuit": problem.extra_params.get("name"),
        "num_qubits": problem.circuit.num_qubits,
        "selected_at": datetime.now().isoformat(),
        "calibration_last_update": calibration_last_update(device),
        "optimization_level": optimization_level,
        "seed_transpiler": args.seed_transpiler,
        "max_coupling_error": args.max_coupling_error,
        "max_log10_gamma": args.max_log10_gamma,
        "placements_scored": len(scored),
        "placements_under_cap": len(feasible),
        "best_layout_selection_seconds": selection_seconds,
        "layouts": {"default": default, "best": best},
        "model_layouts": model_layouts,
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


def model_fingerprint(problem: GeneratedProblem, qasm_file: str, device, variant: str, seed: int) -> dict:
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
        "optimization_level": optimization_level,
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
    """Run every configuration of every model layout on a simulator and assemble the model.

    Each configuration's runs are saved as soon as they finish, so an interrupted
    build continues: a saved result is reused only when its fingerprint (circuit,
    calibration, PNA setup and layout qubits) matches this build, and only its
    missing repetitions are run. A saved result that does not match stops the build
    rather than being mixed in or overwritten.
    """
    sim_info = simulator_info(backend_info, f"aer_model_{args.backend_name}")
    device = device_of(backend_info)
    fingerprint = model_fingerprint(problem, args.qasm_file, device, args.model_variant, args.seed_transpiler)

    def check_reusable(path: str, stored: dict | None, expected: dict) -> None:
        if stored is None:
            raise ValueError(f"{path} has no fingerprint, so its settings are unknown; "
                             f"start a new run directory or remove it.")
        mismatch = fingerprint_mismatch(stored, expected)
        if mismatch:
            raise ValueError(f"{path} was produced with different settings ({', '.join(mismatch)}); "
                             f"start a new run directory or remove it.")

    configurations, layouts = [], {}
    for layout_id, layout in layout_record["model_layouts"].items():
        layout_fingerprint = {**fingerprint, "qubits": layout["qubits"]}
        layout_dir = os.path.join(model_dir, layout_id)
        os.makedirs(layout_dir, exist_ok=True)
        propagation_file = os.path.join(layout_dir, "propagation.json")
        propagation = None
        if os.path.exists(propagation_file):
            with open(propagation_file, "r") as f:
                propagation = json.load(f)
            check_reusable(propagation_file, propagation.get("fingerprint"), layout_fingerprint)

        pinned = place(sim_info, problem, layout["qubits"], args.seed_transpiler)
        cache: dict = {}

        for num_terms in args.term_budgets:
            for reference_shots in args.reference_shots:
                config_dir = os.path.join(layout_dir, configuration_key(num_terms, reference_shots))
                result_file = os.path.join(config_dir, "result.json")
                label = f"{layout_id} terms={num_terms} shots/group={reference_shots}"

                runs = []
                if os.path.exists(result_file):
                    with open(result_file, "r") as f:
                        saved = json.load(f)
                    check_reusable(result_file, saved.get("fingerprint"), layout_fingerprint)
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
                    # The first propagation of the layout in this process; kept from an
                    # earlier build of the same layout when that one already metered it
                    if metered is not None and propagation is None:
                        propagation = {**metered, "fingerprint": layout_fingerprint}
                        with open(propagation_file, "w") as f:
                            json.dump(propagation, f, indent=2)

                    os.makedirs(config_dir, exist_ok=True)
                    with open(result_file, "w") as f:
                        f.write(jsonpickle.encode({"fingerprint": layout_fingerprint, "layout_id": layout_id,
                                                   "num_terms": num_terms, "reference_shots": reference_shots,
                                                   "runs": runs},
                                                  unpicklable=False, keys=True, indent=4))  # type: ignore

                configurations.append({
                    "layout_id": layout_id,
                    "num_terms": num_terms,
                    "reference_shots": reference_shots,
                    "result_file": os.path.relpath(result_file, model_dir),
                    "runs": runs,
                })

        # Every result was reused but the propagation they shared is gone, so their cost is unknown
        if propagation is None:
            raise ValueError(f"{propagation_file} is missing while results of {layout_id} exist; "
                             f"start a new run directory or remove {layout_dir}.")
        layouts[layout_id] = {**layout, "propagation": propagation}

    for configuration in configurations:
        propagation = layouts[configuration["layout_id"]]["propagation"]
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
            "optimization_level": optimization_level,
            "seed_transpiler": args.seed_transpiler,
        },
        "grid": {
            "term_budgets": args.term_budgets,
            "reference_shots": args.reference_shots,
            "layout_tiers": model_layout_tiers,
            "repetitions": args.model_repetitions,
        },
        "layout_features": ["log_expected_success_probability", "circuit_weighted_avg_error"],
        "layouts": layouts,
        "configurations": configurations,
    }


def write_model_csv(model: dict, path: str) -> None:
    """One row per configuration, for a quick look at the model."""
    rows = []
    for configuration in model["configurations"]:
        layout = model["layouts"][configuration["layout_id"]]
        summary = configuration["summary"]
        rows.append({
            "layout_id": configuration["layout_id"],
            "tier": layout["tier"],
            "qubits": layout["qubits"],
            "log_esp": layout["routed_metrics"]["log_expected_success_probability"],
            "cwa": layout["routed_metrics"]["circuit_weighted_avg_error"],
            "log10_gamma": layout["sampling_overhead"]["log10_gamma"],
            "num_terms": configuration["num_terms"],
            "reference_shots": configuration["reference_shots"],
            **{key: value for key, value in summary.items() if key != "classical_phases"},
        })
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def nearest_model_layout(model: dict, metrics: dict) -> tuple[str, dict[str, float]]:
    """The model layout closest to a layout's routed-circuit metrics.

    Euclidean distance over the model's layout features, each scaled by its spread
    across the model's layouts so log-ESP and CWA weigh alike.
    """
    features = model["layout_features"]
    points = {lid: np.array([layout["routed_metrics"][f] for f in features]) for lid, layout in model["layouts"].items()}
    spread = np.std(np.stack(list(points.values())), axis=0)
    spread[spread == 0.0] = 1.0
    query = np.array([metrics[f] for f in features])
    distances = {lid: float(np.linalg.norm((point - query) / spread)) for lid, point in points.items()}
    return min(distances, key=distances.get), distances


def select_configuration(model: dict, layout: dict, tolerance: float, cost_key: str) -> dict:
    """The cheapest configuration within ``tolerance`` of the matched layout's highest mean fidelity.

    Ties on ``cost_key`` go to fewer measurement groups, then less classical CPU.
    """
    layout_id, distances = nearest_model_layout(model, layout["routed_metrics"])
    candidates = [c for c in model["configurations"] if c["layout_id"] == layout_id]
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
        "matched_model_layout": layout_id,
        "matched_model_layout_qubits": model["layouts"][layout_id]["qubits"],
        "exact_match": model["layouts"][layout_id]["qubits"] == layout["qubits"],
        "distances": distances,
        "fidelity_tolerance": tolerance,
        "cost_metric": cost_key,
        "highest_fidelity_mean": highest,
        "eligible": [brief(c) for c in eligible],
        "num_terms": chosen["num_terms"],
        "reference_shots": chosen["reference_shots"],
        "chosen": brief(chosen),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run the PNA-pre end-to-end experiment (baseline, basic, basic+F9, basic+F9+F10).")
    parser.add_argument("--api-key", type=str, default=None, help="Actual api-key to use")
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

    # basic_9_10 runs optimized PNA-pre, so the model it is configured from must describe that variant
    if args.basic_9_10_runs and not args.model_file and args.model_variant != "optimized":
        sys.exit(f"--basic-9-10-runs needs a model of optimized PNA-pre, not --model-variant {args.model_variant}.")

    # Load the API key (without one, the simulator falls back to the bundled fake device)
    token = ""
    if args.api_key:
        token = args.api_key
    elif os.path.exists(args.api_file):
        with open(args.api_file, "r") as f:
            data = json.load(f)

        token = data["apikey"]
        logger.info("API Key fetched successfully.")
    elif args.real:
        sys.exit(f"--real needs an API key: pass --api-key or --api-file ({args.api_file} does not exist).")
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
                       f"best {layout_record['layouts']['best']['qubits']}, model "
                       f"{ {lid: layout['qubits'] for lid, layout in layout_record['model_layouts'].items()} }")

        if layout_record["num_qubits"] != problem.circuit.num_qubits:
            raise ValueError(f"{source_layout_file} is for a {layout_record['num_qubits']}-qubit circuit, "
                             f"not {problem.circuit.num_qubits}.")
        if layout_record.get("backend") not in (None, args.backend_name):
            logger.warning(f"{source_layout_file} was selected on {layout_record['backend']}, running on {args.backend_name}.")
        if layout_record.get("seed_transpiler") not in (None, args.seed_transpiler):
            logger.warning(f"{source_layout_file} was scored with seed_transpiler={layout_record['seed_transpiler']}, "
                           f"running with {args.seed_transpiler}: the router may not land where it was scored.")
    else:
        logging.warning("Selecting the default, best and model layouts...")
        layout_record = select_layouts(backend_info, problem, args)

    # Every run directory carries the layouts it ran on
    with open(layout_file, "w") as f:
        json.dump(layout_record, f, indent=2)


    ###
    # Preparation 2: Cost-quality model (before any run, so the baseline runs after it too)
    ###

    model = None
    # Only basic_9_10 picks its configuration from the model
    needs_model = args.model_only or args.basic_9_10_runs
    if args.model_file:
        with open(args.model_file, "r") as f:
            model = json.load(f)
        logger.warning(f"Using the cost-quality model {args.model_file} ({model['variant']} PNA-pre on "
                       f"{model['backend']}, calibration {model['calibration_last_update']}, "
                       f"{len(model['configurations'])} configurations).")
        if model.get("version") != MODEL_VERSION:
            raise ValueError(f"{args.model_file} is model version {model.get('version')}, expected {MODEL_VERSION}.")
        # The model is built offline and reused, possibly on hardware later, so its
        # backend, calibration and seed may differ (the best layout is matched to it by
        # its metrics); the circuit and the PNA setup basic_9_10 runs may not.
        if model.get("fingerprint") is None:
            raise ValueError(f"{args.model_file} has no fingerprint, so what it describes is unknown; rebuild it.")
        expected = model_fingerprint(problem, args.qasm_file, device_of(backend_info), "optimized", args.seed_transpiler)
        mismatch = fingerprint_mismatch(model.get("fingerprint"), expected)
        drift = {"backend", "calibration_last_update", "seed_transpiler"}
        if set(mismatch) - drift:
            raise ValueError(f"{args.model_file} does not describe this experiment ({', '.join(sorted(set(mismatch) - drift))} "
                             f"differ); basic_9_10 runs optimized PNA-pre on {problem.extra_params.get('name')}.")
        if mismatch:
            logger.warning(f"{args.model_file} was built with a different {', '.join(mismatch)}.")
    elif needs_model:
        logging.warning(f"Building the cost-quality model: {len(layout_record['model_layouts'])} layouts x "
                        f"{len(args.term_budgets)} term budgets x {len(args.reference_shots)} reference shots, "
                        f"{args.model_repetitions} repetitions each...")
        start = time.perf_counter()
        model = build_model(backend_info, problem, layout_record, args, os.path.join(output_base_dir, "model_runs"))
        model["build_seconds"] = time.perf_counter() - start

        model_out = args.model_out or os.path.join(output_base_dir, MODEL_FILE_NAME)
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
    if args.basic_9_10_runs:
        selection = select_configuration(model, layout_record["layouts"]["best"], args.fidelity_tolerance, args.cost_metric)
        with open(os.path.join(output_base_dir, "selection.json"), "w") as f:
            json.dump(selection, f, indent=2)
        logger.warning(
            f"Finding 10: best layout matched to model layout {selection['matched_model_layout']} "
            f"(exact: {selection['exact_match']}); chose terms={selection['num_terms']}, "
            f"shots/group={selection['reference_shots']} out of {len(selection['eligible'])} eligible "
            f"(highest mean fidelity {selection['highest_fidelity_mean']:.4f})."
        )

    # Pinned once per layout; the runs on the same layout run the same circuit
    pinned_problems = {}
    if args.baseline_runs or args.basic_runs:
        pinned_problems["default"] = place(backend_info, problem, layout_record["layouts"]["default"]["qubits"], args.seed_transpiler)
    if args.basic_9_runs or args.basic_9_10_runs:
        pinned_problems["best"] = place(backend_info, problem, layout_record["layouts"]["best"]["qubits"], args.seed_transpiler)


    ################################################################################################################
    ################################################################################################################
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
