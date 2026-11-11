#!/home/ayushb/.pyenv/versions/qem-profiler-0.1/bin/python

"""
Script for running the first set of motivational experiments
"""

import logging
import argparse
import atexit
import json
import pathlib
import jsonpickle
import os
import subprocess
import sys
import time

from datetime import datetime

import qiskit

from qem_profiler.src.techniques.sqd.ibm import SQD_IBM
from qem_profiler.src.techniques.zne.ibm import ZNE_IBM
from qem_profiler.src.techniques.pec.ibm import PEC_IBM
from qem_profiler.src.utils.config import BackendConfig, BackendType
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import (
    TechniqueConfig, QEMTechnique, QEMProvider, PECConfig, ZNEConfig, PNAConfig,
    PNAPostConfig, ProblemConfig, REMConfig, WorkloadType, REMTechnique
)
from qem_profiler.src.techniques.base import NoMitigation
from qem_profiler.src.profiler.profile import ResourceProfiler, load_defaults
from qem_profiler.src.techniques.zne.mitiq import ZNE_Mitiq
from qem_profiler.src.techniques.zne.optimized_zne import ZNE_MitiqOptimized
from qem_profiler.src.techniques.pec.mitiq import PEC_Mitiq
from qem_profiler.src.techniques.pec.optimized_mitiq import PEC_MitiqOptimized
from qem_profiler.src.techniques.pna.open import PNA_Open
from qem_profiler.src.techniques.pna.optimized_pna import PNA_OpenOptimized
from qem_profiler.src.techniques.pna.open_post import PNA_Open_Post
from qem_profiler.src.utils.helpers import consolidate_execution_results, load_api_key
from qem_profiler.src.workloads.benchmarks.qasm_bench import QASMBenchmark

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

# Path to QASM programs to load
qasm_programs_list = HOME + "/Github/xlab/llqm/qem_profiler/experiments/programs.txt"

###
# CPU Pinning Parameters
###

## Pin the main process and PNA workers to specific cores to reduce
## context-switching overhead and improve cache locality.
#enable_pinning = False
## Core reserved for the coordinating/main process (set to None to leave it floating).
#pinning_parent_core = 0
## Cores assigned to PNA worker subprocesses round-robin. Should have at least
## num_processes entries; extras are ignored.
#pinning_worker_cores = [1, 2, 3, 4, 5, 6, 7, 8]

###
# Resource Profiling Parameters
###

# Sampling interval in seconds
profiler_interval_s = 1.0
# Directory to store profiling CSV files
profiler_output_dir_base = HOME + "/data/motivational_experiments"
# Enable/disable specific collectors
profiler_use_perf = True
profiler_use_pcm = True

###
# Backend Configuration
###

# Name of the backend to execute on
backends = ["ibm_kingston", "ibm_fez", "ibm_marrakesh"]

# apikey.json at the root of the llqm repo
apikey_file = str(pathlib.Path(__file__).resolve().parents[3] / "apikey.json")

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


def start_profile_zne():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir

    final_csv_name = f"motivational_exp_zne.csv"

    # Create the profiler directory if it doesn't exist

    profiler = ResourceProfiler(
        interval_s=profiler_interval_s,
        output=final_csv_name,
        output_dir=working_dir,
        pid=os.getpid(),
        include_children=True,
    )
    load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm)

    logger.warning("Starting profiler in background...")

    profiler.start_background()


def start_profile_zne_optimized():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir

    # Define the CSV file to store results

    final_csv_name = f"motivational_exp_zne_optimized.csv"

    # Execution threads start after the profiler and live in the profiled process,
    # so they are covered by both psutil and perf -p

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


def start_profile_pec():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir, temp_time

    # Define the CSV file to store results

    final_csv_name = f"motivational_exp_pec.csv"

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


def start_profile_pec_optimized():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir

    # Define the CSV file to store results

    final_csv_name = f"motivational_exp_pec_optimized.csv"

    # Spawned sampling workers start after the profiler, so they are covered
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


def start_profile_pna():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir, temp_time

    # Define the CSV file to store results

    final_csv_name = f"motivational_exp_pna.csv"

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


def start_profile_pna_optimized():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir

    # Define the CSV file to store results

    final_csv_name = f"motivational_exp_pna_optimized.csv"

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


def start_profile_pna_post():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir, temp_time

    # Define the CSV file to store results

    final_csv_name = f"motivational_exp_pna_post.csv"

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


def start_profile_sqd():
   """
   Starts a profiler operation in the background
   """

   global profiler, working_dir, temp_time

   # Define the CSV file to store results

   final_csv_name = "pna_exp_sqd.csv"

   # Create the profiler directory if it doesn't exist

   profiler = ResourceProfiler(
       interval_s=profiler_interval_s,
       output=final_csv_name,
       output_dir=working_dir,
       pid=os.getpid(),
       include_children=True,
   )
   load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm)

   logger.info("Starting SQD profiler in background...")

   profiler.start_background()


def parse_args():
    parser = argparse.ArgumentParser(description="Run motivational experiments with resource profiling.")
    parser.add_argument("--api-key", type=str, default=None, help="Name of the API key to use, as listed under \"_all_keys\" in --api-file")
    parser.add_argument("--api-file", type=str, default=apikey_file, help="File containing the API key for IBM Quantum Cloud.")
    parser.add_argument("--output-dir", type=str, default=profiler_output_dir_base, help="Directory to store profiling CSV files.")
    parser.add_argument("--qasm-path", type=str, help="Path to QASM files directory.")
    parser.add_argument("--path-file", type=str, default=qasm_programs_list, help="Path to a text file containing paths to QASM files, one per line.")
    parser.add_argument("--enable-pinning", action="store_true", help="Enable CPU core pinning for workers.")
    parser.add_argument("--real", action="store_true", default=False, help="Running on real QPUs instead of simulation.")
    parser.add_argument("--backend-name", type=str, default="", help="Name of the backend to execute on.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    parser.add_argument("--mitiq-runs", action="store_true", default=False, help="Enable the mitiq (open source) error mitigation runs without the profiler")
    parser.add_argument("--pec-optimized-runs", action="store_true", default=False, help="Enable the optimized (pipelined) mitiq error mitigation runs (profiled when --profiler-runs is also set)")
    parser.add_argument("--zne-optimized-runs", action="store_true", default=False, help="Enable the optimized (pipelined, global folding) mitiq ZNE runs (profiled with a folding/execution barrier when --profiler-runs is also set)")
    parser.add_argument("--pna-optimized-runs", action="store_true", default=False, help="Enable the optimized (parallel propagation, 1-norm tiered shots) PNA runs (profiled when --profiler-runs is also set)")
    parser.add_argument("--ibm-runs",action="store_true", default=False, help="Enable the ibm (closed source) error mitigation runs")
    parser.add_argument("--zne-runs", action="store_true", default=False, help="Enable the zne error mitigation runs")
    parser.add_argument("--pec-runs", action="store_true", default=False, help="Enable the pec error mitigation runs")
    parser.add_argument("--pna-runs", action="store_true", default=False, help="Enable the pna error mitigation runs")
    parser.add_argument("--pna-post-runs", action="store_true", default=False, help="Enable the pna post-heavy error mitigation runs")
    parser.add_argument("--sqd-runs", action="store_true", default=False, help="Enable the sqd error mitigation runs")
    parser.add_argument("--profiler-runs", action="store_true", default=False, help="Enable the mitiq runs with the profiler")
    parser.add_argument("--unmitigated", action="store_true", default=False, help="Enable the unmitigated runs")
    parser.add_argument("--measurement-mitigated", action="store_true", default=False, help="Enable the measurement mitigated runs")
    parser.add_argument("--optimization", action="store_true", default=False, help="Enable optimization if needed")
    return parser.parse_args()

if __name__ == "__main__":

    # Parse command-line arguments
    args = parse_args()

    # Create profile directory first, it will contain the different programs and methods we run
    output_base_dir = pathlib.Path(args.output_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')

    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir, exist_ok=True)

    # Set logging level based on verbose flag and configure file logging
    log_file = os.path.join(output_base_dir, "motivational_experiments.log")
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


    # Load the API key
    try:
        token = load_api_key(args.api_file, args.api_key)
    except (OSError, ValueError) as e:
        sys.exit(str(e))
    logger.info(f"API key {args.api_key or 'apikey'} fetched from {args.api_file}.")

    # Iterate over all qasm files recursively in the qasm_path directory
    progs = []
    if args.qasm_path:
        for root, dirs, files in os.walk(args.qasm_path):
            for file in files:
                if file.endswith(".qasm"):
                    qasm_file_path = os.path.join(root, file)
                    logger.info(f"Adding QASM file: {qasm_file_path}")
                    progs.append(qasm_file_path)

    if args.path_file:
        with open(args.path_file, "r") as f:
            for line in f:
                qasm_file_path = line.strip()
                # Add the path to the git repository as the path is relative
                qasm_file_path = os.path.join(os.path.dirname(args.path_file), qasm_file_path)
                if os.path.isfile(qasm_file_path) and qasm_file_path.endswith(".qasm"):
                    logger.info(f"Adding QASM file from path file: {qasm_file_path}")
                    progs.append(qasm_file_path)
                else:
                    logger.warning(f"Warning: Invalid QASM file path in path file: {qasm_file_path}")
    
    logger.info(f"Found {len(progs)} QASM files to process.")
    logger.info(f"programs: {progs}")

    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    ###
    # Backend Setup
    ###

    if args.backend_name:
        backends = [args.backend_name]

    optimization_level = 0
    if args.optimization:
        optimization_level = 3

    for backend_name in backends:
        if not args.real:
            logger.warning("Simulation mode enabled. Circuits will be executed on a local simulator instead of real QPUs.")
            backend_type = BackendType.IBM.AER_FROM_NOISE
        else:
            logger.warning("Real QPU mode enabled. Circuits will be executed on real quantum hardware.")
            backend_type = BackendType.IBM.REAL_IBM

        backend_config = BackendConfig(
            backend_name=backend_name,
            apikey=token,
            backend_type=backend_type,
            optimization_level=optimization_level
        )

        backend_info = IBMBackendProvider(backend_config).get_backend()
        logger.info(f"Backend Name: {backend_info.name}")


        ################################################################################################################
        ################################################################################################################
        ################################################################################################################


        # Iterate over each program we found

        for prog in progs:

            logger.info(f"\n\n=== Running experiment for program: {prog} ===")

            # Define the new output directory for resource profiling
            working_dir = os.path.join(output_base_dir, os.path.basename(backend_name), os.path.basename(prog).replace('.qasm', ''))

            # Make sure the working directory exists

            if not os.path.exists(working_dir):
                os.makedirs(working_dir, exist_ok=True)

            ###
            # Circuit Generation
            ###

            # Load the circuit from the QASM file

            circuit = qiskit.QuantumCircuit.from_qasm_file(prog)

            config = ProblemConfig(problem_type=WorkloadType.Benchmark.QASMBench, num_qubits=circuit.num_qubits, num_gates=circuit.size(), generate_mirror=True)        # problem = TrotterGenerator(config=config).generate()
            problem = QASMBenchmark(config=config, qasm_file=prog).generate()
            circuit = problem.circuit


            ################################################################################################################
            ################################################################################################################
            ################################################################################################################


            ##
            # No mitigation (only IBM - single run)
            ##
            if args.unmitigated:
                logging.warning("Running unmitigated execution...")
                technique_config = TechniqueConfig(
                    technique=QEMTechnique.NONE,
                    provider=QEMProvider.Custom.UNMITIGATED,
                    technique_config=None,
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                baseline_time = time.perf_counter()

                mitigated_result = NoMitigation(backend_info, technique_config).run(problem)

                stop_time = time.perf_counter() - baseline_time

                result = mitigated_result.results[0]
                with open(f"{working_dir}/unmitigated_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": result.job_id,
                        "quantum_usage_data": result.quantum_usage_data,
                        "backend_data": result.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": {"start": 0, "end": stop_time, "total": stop_time},
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################
            ################################################################################################################
            ################################################################################################################


            if args.measurement_mitigated:
                ##
                # Measurement Mitigation (TREX with IBM)
                # (Currently only IBM - single run)
                # #TODO - add open source implementation runs
                ##

                logging.warning("Running readout error mitigated execution...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.NONE,
                    provider=QEMProvider.Custom.UNMITIGATED,
                    technique_config=None,
                    rem_config=REMConfig(
                        enabled=True,
                        technique=REMTechnique.QISKIT
                    )
                )

                baseline_time = time.perf_counter()

                mitigated_result = NoMitigation(backend_info, technique_config).run(problem)

                stop_time = time.perf_counter() - baseline_time

                result = mitigated_result.results[0]
                with open(f"{working_dir}/readout_error_mitigated_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": result.job_id,
                        "quantum_usage_data": result.quantum_usage_data,
                        "backend_data": result.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": {"start": 0, "end": stop_time, "total": stop_time},
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################
            ################################################################################################################
            ################################################################################################################


            if args.zne_runs and args.ibm_runs:
                ##
                # ZNE Mitigation with IBM (closed source)
                # Skipped if running over simulator
                ##
                if args.real:
                    logging.warning("Running Zero Noise Extrapolation (ZNE) execution with IBM (closed source)...")

                    technique_config = TechniqueConfig(
                        technique=QEMTechnique.ZNE,
                        provider=QEMProvider.Qiskit.ZNE,
                        technique_config=ZNEConfig(
                            scale_factors=[1.0, 3.0, 5.0, 7.0],
                            extrapolator=["linear", "polynomial_degree_2", "exponential", "double_exponential"],
                            folding_method=["global", "random"]   # Not used by IBM ZNE
                        ),
                        rem_config=REMConfig(
                            enabled=False,
                            technique=None
                        )
                    )

                    baseline_time = time.perf_counter()

                    mitigated_result = ZNE_IBM(backend_info, technique_config).run(problem)

                    stop_time = time.perf_counter() - baseline_time

                    result = mitigated_result.results[0]
                    with open(f"{working_dir}/zne_ibm_result.json", "w") as f:
                        data = {
                            "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                            "mitigated_value": float(mitigated_result.mitigated_value),
                            "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                            "job_id": result.job_id,
                            "quantum_usage_data": result.quantum_usage_data,
                            "backend_data": result.backend_data,
                            "metadata": mitigated_result.metadata,
                            "execution_time_milestones": {"start": 0, "end": stop_time, "total": stop_time},
                        }
                        f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################

            if args.zne_runs and args.mitiq_runs:
                ##
                # ZNE Mitigation with Mitiq (open source) with profiler
                ##

                logging.warning("Running ZNE mitigation with Mitiq...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.ZNE,
                    provider=QEMProvider.Mitiq.ZNE,
                    technique_config=ZNEConfig(
                        scale_factors=[1.0, 3.0, 5.0, 7.0],
                        extrapolator=["linear", "polynomial", "exponential", "richardson"],
                        folding_method=["global", "random"]
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                baseline_time = time.perf_counter()

                mitigated_result = ZNE_Mitiq(backend_info, technique_config).run(problem)

                stop_time = time.perf_counter() - baseline_time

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

                with open(f"{working_dir}/zne_mitiq_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################

            if args.zne_runs and args.profiler_runs:
                ##
                # ZNE Mitigation with Mitiq (open source) with profiler
                ##

                logging.warning("Running ZNE mitigation with Mitiq...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.ZNE,
                    provider=QEMProvider.Mitiq.ZNE,
                    technique_config=ZNEConfig(
                        scale_factors=[1.0, 3.0, 5.0, 7.0],
                        extrapolator=["linear", "polynomial", "exponential", "richardson"],
                        folding_method=["global", "random"]
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                start_profile_zne()

                baseline_time = time.perf_counter()

                mitigated_result = ZNE_Mitiq(backend_info, technique_config).run(problem)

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

                with open(f"{working_dir}/zne_mitiq_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################


            if args.zne_optimized_runs and (not args.profiler_runs):
                ##
                # ZNE Mitigation with Mitiq (open source), global folding, pipelined into independent folding and execution tasks
                ##

                logging.warning("Running ZNE mitigation with optimized (pipelined) Mitiq...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.ZNE,
                    provider=QEMProvider.Mitiq.ZNE,
                    technique_config=ZNEConfig(
                        scale_factors=[1.0, 3.0, 5.0, 7.0],
                        extrapolator=["linear", "polynomial", "exponential", "richardson"],
                        folding_method=["global"]
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                baseline_time = time.perf_counter()

                mitigated_result = ZNE_MitiqOptimized(backend_info, technique_config).run(problem)

                stop_time = time.perf_counter() - baseline_time

                # Add the start time to the milestones
                # (folding and execution windows can overlap in the pipelined version)

                execution_time_milestones = {"start": 0.0}
                if 'time_milestones' in mitigated_result.metadata:
                    for key, value in mitigated_result.metadata['time_milestones'].items():
                        execution_time_milestones[key] = value - baseline_time
                execution_time_milestones["end"] = stop_time
                execution_time_milestones["total"] = stop_time

                # Consolidated execution results:
                execution_results = consolidate_execution_results(mitigated_result)
                mitigated_result.metadata["results_metadata"] = execution_results.metadata

                with open(f"{working_dir}/zne_mitiq_optimized_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################


            if args.zne_optimized_runs and args.profiler_runs:
                ##
                # ZNE Mitigation with Mitiq (open source), global folding, parallel folding and execution tasks, with profiler
                # (barrier between the phases, so every profiler interval belongs to a single phase)
                ##

                logging.warning("Running ZNE mitigation with optimized (barrier) Mitiq...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.ZNE,
                    provider=QEMProvider.Mitiq.ZNE,
                    technique_config=ZNEConfig(
                        scale_factors=[1.0, 3.0, 5.0, 7.0],
                        extrapolator=["linear", "polynomial", "exponential", "richardson"],
                        folding_method=["global"],
                        pipelined=False
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                start_profile_zne_optimized()

                baseline_time = time.perf_counter()

                mitigated_result = ZNE_MitiqOptimized(backend_info, technique_config).run(problem)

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

                with open(f"{working_dir}/zne_mitiq_optimized_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################
            ################################################################################################################
            ################################################################################################################


            if args.pna_runs and (not args.profiler_runs):
                ##
                # PNA Mitigation with qiskit-addon-pna (open source)
                ##

                logging.warning("Running PNA mitigation with qiskit-addon-pna...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PNA,
                    provider=QEMProvider.Qiskit.PNA,
                    technique_config=PNAConfig(
                        max_err_terms=10_000,
                        max_obs_terms=10_000,
                        num_terms_to_measure=500
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                baseline_time = time.perf_counter()

                mitigated_result = PNA_Open(backend_info, technique_config).run(problem)

                stop_time = time.perf_counter() - baseline_time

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

                with open(f"{working_dir}/pna_open_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################


            if args.pna_runs and args.profiler_runs:
                ##
                # PNA Mitigation with qiskit-pna-addon (open source) with profiler
                ##

                logging.warning("Running PNA mitigation with qiskit-addon-pna with profiler...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PNA,
                    provider=QEMProvider.Qiskit.PNA,
                    technique_config=PNAConfig(
                        max_err_terms=10_000,
                        max_obs_terms=10_000,
                        num_terms_to_measure=500
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                start_profile_pna()

                baseline_time = time.perf_counter()

                mitigated_result = PNA_Open(backend_info, technique_config).run(problem)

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

                with open(f"{working_dir}/pna_open_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################


            if args.pna_optimized_runs and (not args.profiler_runs):
                ##
                # PNA Mitigation with qiskit-addon-pna (open source), parallel propagation and 1-norm tiered shots
                ##

                logging.warning("Running PNA mitigation with optimized qiskit-addon-pna...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PNA,
                    provider=QEMProvider.Qiskit.PNA,
                    technique_config=PNAConfig(
                        max_err_terms=10_000,
                        max_obs_terms=10_000,
                        num_terms_to_measure=500,
                        precision_tier_fractions=(0.7, 0.2, 0.07)
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                baseline_time = time.perf_counter()

                mitigated_result = PNA_OpenOptimized(backend_info, technique_config).run(problem)

                stop_time = time.perf_counter() - baseline_time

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

                with open(f"{working_dir}/pna_open_optimized_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################


            if args.pna_optimized_runs and args.profiler_runs:
                ##
                # PNA Mitigation with qiskit-addon-pna (open source), parallel propagation and 1-norm tiered shots with profiler
                ##

                logging.warning("Running PNA mitigation with optimized qiskit-addon-pna...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PNA,
                    provider=QEMProvider.Qiskit.PNA,
                    technique_config=PNAConfig(
                        max_err_terms=10_000,
                        max_obs_terms=10_000,
                        num_terms_to_measure=500,
                        precision_tier_fractions=(0.7, 0.2, 0.07)
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                start_profile_pna_optimized()

                baseline_time = time.perf_counter()

                mitigated_result = PNA_OpenOptimized(backend_info, technique_config).run(problem)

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

                with open(f"{working_dir}/pna_open_optimized_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################
            ################################################################################################################
            ################################################################################################################

            if args.pna_post_runs and (not args.profiler_runs):
                ##
                # PNA Post Heavy Mitigation with qiskit-addon-pna (open source)
                ##

                logging.warning("Running PNA Post Heavy mitigation with qiskit-addon-pna...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PNA,
                    provider=QEMProvider.Qiskit.PNA_POST,
                    technique_config=PNAPostConfig(
                        max_err_terms=10_000,
                        max_obs_terms=10_000,
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                baseline_time = time.perf_counter()

                mitigated_result = PNA_Open_Post(backend_info, technique_config).run(problem)

                stop_time = time.perf_counter() - baseline_time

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

                with open(f"{working_dir}/pna_open_post_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################


            if args.pna_post_runs and args.profiler_runs:
                ##
                # PNA Post Heavy Mitigation with qiskit-addon-pna (open source) with profiler
                ##

                logging.warning("Running PNA Post Heavy mitigation with qiskit-addon-pna with profiler...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PNA,
                    provider=QEMProvider.Qiskit.PNA_POST,
                    technique_config=PNAPostConfig(
                        max_err_terms=10_000,
                        max_obs_terms=10_000,
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                start_profile_pna_post()

                baseline_time = time.perf_counter()

                mitigated_result = PNA_Open_Post(backend_info, technique_config).run(problem)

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

                with open(f"{working_dir}/pna_open_post_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################
            ################################################################################################################
            ################################################################################################################


            if args.pec_runs and args.ibm_runs:
                ##
                # PEC Mitigation with IBM (closed source)
                # Skipped if running over simulator
                ##
                if args.real:
                    logging.warning("Running Probabilistic Error Cancellation (PEC) with IBM (closed source)...")

                    technique_config = TechniqueConfig(
                        technique=QEMTechnique.PEC,
                        provider=QEMProvider.Qiskit.PEC,
                        technique_config=PECConfig(
                            max_num_samples=100,
                            noise_model="local_depolarizing"
                        ),
                        rem_config=REMConfig(
                            enabled=False,
                            technique=None
                        )
                    )

                    baseline_time = time.perf_counter()

                    mitigated_result = PEC_IBM(backend_info, technique_config).run(problem)

                    stop_time = time.perf_counter() - baseline_time

                    result = mitigated_result.results[0]
                    with open(f"{working_dir}/pec_ibm_result.json", "w") as f:
                        data = {
                            "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                            "mitigated_value": float(mitigated_result.mitigated_value),
                            "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                            "job_id": result.job_id,
                            "quantum_usage_data": result.quantum_usage_data,
                            "backend_data": result.backend_data,
                            "metadata": mitigated_result.metadata,
                            "execution_time_milestones": {"start": 0, "end": stop_time, "total": stop_time},
                        }
                        f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore
                

            ################################################################################################################


            if args.pec_runs and args.mitiq_runs:
                ##
                # PEC Mitigation with Mitiq (open source)
                ##

                logging.warning("Running PEC mitigation with Mitiq...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PEC,
                    provider=QEMProvider.Mitiq.PEC,
                    technique_config=PECConfig(
                        max_num_samples=100,
                        noise_model="local_depolarizing"
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                baseline_time = time.perf_counter()

                mitigated_result = PEC_Mitiq(backend_info, technique_config).run(problem)

                stop_time = time.perf_counter() - baseline_time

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

                with open(f"{working_dir}/pec_mitiq_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################


            if args.pec_runs and args.profiler_runs:
                ##
                # PEC Mitigation with Mitiq (open source) with profiler
                ##

                logging.warning("Running PEC mitigation with Mitiq...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PEC,
                    provider=QEMProvider.Mitiq.PEC,
                    technique_config=PECConfig(
                        max_num_samples=100,
                        noise_model="local_depolarizing"
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                start_profile_pec()

                baseline_time = time.perf_counter()

                mitigated_result = PEC_Mitiq(backend_info, technique_config).run(problem)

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

                with open(f"{working_dir}/pec_mitiq_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################
            ################################################################################################################
            ################################################################################################################

            if args.pec_optimized_runs and (not args.profiler_runs):
                ##
                # PEC Mitigation with Mitiq (open source), pipelined into independent sampling and execution tasks
                ##

                logging.warning("Running PEC mitigation with optimized (pipelined) Mitiq...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PEC,
                    provider=QEMProvider.Mitiq.PEC,
                    technique_config=PECConfig(
                        max_num_samples=32,
                        noise_model="local_depolarizing",
                        num_sampling_workers=32,
                        num_execution_workers=32,
                        pipelined=False
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                baseline_time = time.perf_counter()

                mitigated_result = PEC_MitiqOptimized(backend_info, technique_config).run(problem)

                stop_time = time.perf_counter() - baseline_time

                # Add the start time to the milestones
                # (sampling and execution windows can overlap in the pipelined version)

                execution_time_milestones = {"start": 0.0}
                if 'time_milestones' in mitigated_result.metadata:
                    for key, value in mitigated_result.metadata['time_milestones'].items():
                        execution_time_milestones[key] = value - baseline_time
                execution_time_milestones["end"] = stop_time
                execution_time_milestones["total"] = stop_time

                # Consolidated execution results:
                execution_results = consolidate_execution_results(mitigated_result)
                mitigated_result.metadata["results_metadata"] = execution_results.metadata

                with open(f"{working_dir}/pec_mitiq_optimized_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore


            ################################################################################################################


            if args.pec_optimized_runs and args.profiler_runs:
                ##
                # PEC Mitigation with Mitiq (open source), parallel sampling and execution tasks, with profiler
                # (barrier between the phases, so every profiler interval belongs to a single phase)
                ##

                logging.warning("Running PEC mitigation with optimized (barrier) Mitiq...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PEC,
                    provider=QEMProvider.Mitiq.PEC,
                    technique_config=PECConfig(
                        max_num_samples=100,
                        noise_model="local_depolarizing",
                        num_sampling_workers=100,
                        num_execution_workers=100,
                        pipelined=False
                    ),
                    rem_config=REMConfig(
                        enabled=False,
                        technique=None
                    )
                )

                start_profile_pec_optimized()

                baseline_time = time.perf_counter()

                mitigated_result = PEC_MitiqOptimized(backend_info, technique_config).run(problem)

                stop_time = time.perf_counter() - baseline_time

                stop_profile()

                # Add the start time to the milestones
                # (sampling and execution windows can overlap in the pipelined version)

                execution_time_milestones = {"start": 0.0}
                if 'time_milestones' in mitigated_result.metadata:
                    for key, value in mitigated_result.metadata['time_milestones'].items():
                        execution_time_milestones[key] = value - baseline_time
                execution_time_milestones["end"] = stop_time
                execution_time_milestones["total"] = stop_time

                # Consolidated execution results:
                execution_results = consolidate_execution_results(mitigated_result)
                mitigated_result.metadata["results_metadata"] = execution_results.metadata

                with open(f"{working_dir}/pec_mitiq_optimized_result.json", "w") as f:
                    data = {
                        "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                        "mitigated_value": float(mitigated_result.mitigated_value),
                        "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                        "job_id": execution_results.job_ids,
                        "quantum_usage_data": execution_results.quantum_usage_data,
                        "backend_data": execution_results.backend_data,
                        "metadata": mitigated_result.metadata,
                        "execution_time_milestones": execution_time_milestones,
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore

            ################################################################################################################
            ################################################################################################################
            ################################################################################################################


            if args.sqd_runs and args.ibm_runs:

                print("\nRunning SQD mitigation with IBM...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.SQD,
                    provider=QEMProvider.Qiskit.SQD,
                    technique_config=PECConfig(
                        max_num_samples=100
                    )
                )

                start_profile_sqd()

                start_time = time.time()

                try:

                    mitigated_result = SQD_IBM(backend_info, technique_config).run(problem)

                except ValueError as e:
                    print("Program has too many qubits for SQD mitigation. Skipping...")
                    continue

                finally:

                    stop_time = time.time()

                    stop_profile()

                # Add the start and stop time to the milestones

                if hasattr(mitigated_result.metadata, 'time_milestones'):
                    mitigated_result.metadata['time_milestones'].insert(0, start_time)
                    mitigated_result.metadata['time_milestones'].append(stop_time)

                with open(f"{working_dir}/sqd_mitigated_result.json", "w") as f:
                    json.dump({
                        "result": mitigated_result.results[0].metadata,
                        "num_circuits_executed": mitigated_result.num_circuits_executed,
                        "execution_time": stop_time - start_time,
                        "time_milestones": mitigated_result.metadata.get("time_milestones", []),
                    }, f, indent=4)
