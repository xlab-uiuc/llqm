"""
Script for running the first set of motivational experiments
"""

import logging
import argparse
import json
import pathlib
import jsonpickle
import os
import time

from datetime import datetime

import numpy as np
import qiskit

from qem_profiler.techniques.sqd.ibm import SQD_IBM
from qem_profiler.techniques.sqd.cached import (
    SQD_Cached, EXECUTION_CACHE_NAME, find_executions, load_execution, truncate_execution
)
from qem_profiler.techniques.zne.ibm import ZNE_IBM
from qem_profiler.techniques.pec.ibm import PEC_IBM
from qem_profiler.utils.config import BackendConfig, BackendType
from qem_profiler.backends.ibm import IBMBackendProvider
from qem_profiler.utils.config import (
    TechniqueConfig, QEMTechnique, QEMProvider, PECConfig, ZNEConfig,
    ProblemConfig, REMConfig, WorkloadType, REMTechnique
)
from qem_profiler.techniques.base import NoMitigation
from qem_profiler.profiler.profile import ResourceProfiler, load_defaults
from qem_profiler.techniques.zne.mitiq import ZNE_Mitiq
from qem_profiler.techniques.pec.mitiq import PEC_Mitiq
from qem_profiler.utils.helpers import consolidate_execution_results
from qem_profiler.workloads.benchmarks.qasm_bench import QASMBenchmark
from qem_profiler.workloads.applications.sqd import SQDGenerator, discover

logger = logging.getLogger(__name__)

###
# Circuit Generation Parameters
###

# Path to QASM programs to load
qasm_programs_list = "experiments/programs.txt"

# Directory of SQD instances. SQD needs a Hamiltonian alongside the circuit, so
# its problems are (.qasm, .ham.json) pairs rather than bare QASM files and are
# loaded from here instead of from `qasm_programs_list`.
sqd_problems_dir = "experiments/sqd"

# Shots per live SQD run when --sqd-shots is not given.
default_sqd_shots = 8192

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
    load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm, use_gpu=profiler_use_gpu)

    logger.warning("Starting profiler in background...")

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
    load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm, use_gpu=profiler_use_gpu)

    logger.info("Starting profiler in background...")

    profiler.start_background()


def start_profile_sqd():
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir

    # Define the CSV file to store results

    final_csv_name = "motivational_exp_sqd.csv"

    # Create the profiler directory if it doesn't exist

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
    parser = argparse.ArgumentParser(description="Run motivational experiments with resource profiling.")
    parser.add_argument("--api-file", type=str, default=apikey_file, help="File containing the API key for IBM Quantum Cloud.")
    parser.add_argument("--output-dir", type=str, default=profiler_output_dir_base, help="Directory to store profiling CSV files.")
    parser.add_argument("--qasm-path", type=str, help="Path to QASM files directory.")
    parser.add_argument("--path-file", type=str, default=qasm_programs_list, help="Path to a text file containing paths to QASM files, one per line.")
    parser.add_argument("--sqd-path", type=str, default=sqd_problems_dir, help="Directory of SQD instances (.ham.json sidecars with their .qasm circuits).")
    parser.add_argument("--instances", type=str, nargs="*", default=None, help="Only run SQD instances whose name contains one of these substrings (default: all discovered).")
    parser.add_argument("--sqd-shots", type=int, default=None, help=f"Shots per SQD run; this is the sampling budget that determines the subspace size. Defaults to {default_sqd_shots}. With --load-sqd-execution it replays the first N shots of each cache (skipping caches with fewer), and defaults to every cached shot.")
    parser.add_argument("--sqd-layouts", type=str, nargs="+", default=None, help="With --load-sqd-execution, only replay caches made on these layout strategies (as recorded by sqd_gen_cache.py, e.g. best worst default). Default: every cache found.")
    parser.add_argument("--real", action="store_true", default=False, help="Running on real QPUs instead of simulation.")
    parser.add_argument("--fake", action="store_true", default=False, help="Run on a local FakeBackend. Noisy, needs no IBM account or API key, and consumes no queue time.")
    parser.add_argument("--backend-name", type=str, default="", help="Name of the backend to execute on.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    parser.add_argument("--mitiq-runs", action="store_true", default=False, help="Enable the mitiq (open source) error mitigation runs without the profiler")
    parser.add_argument("--ibm-runs", action="store_true", default=False, help="Enable the ibm (closed source) error mitigation runs")
    parser.add_argument("--zne-runs", action="store_true", default=False, help="Enable the zne error mitigation runs")
    parser.add_argument("--pec-runs", action="store_true", default=False, help="Enable the pec error mitigation runs")
    parser.add_argument("--sqd-runs", action="store_true", default=False, help="Enable the sqd error mitigation runs")
    parser.add_argument("--profiler-runs", action="store_true", default=False, help="Enable the mitiq runs with the profiler")
    parser.add_argument("--unmitigated", action="store_true", default=False, help="Enable the unmitigated runs")
    parser.add_argument("--measurement-mitigated", action="store_true", default=False, help="Enable the measurement mitigated runs")
    parser.add_argument("--config-recovery", action="store_true", default=False, help="Repair out-of-sector SQD samples with self-consistent configuration recovery (S-CORE) instead of discarding them. This script runs no classical controls, so a recovered energy here is not evidence of a device advantage on its own: on a sector small enough to enumerate, recovery lowers the energy from any input. Use sqd_layout_exp.py for the controlled comparison.")
    parser.add_argument("--recovery-iterations", type=int, default=5, help="Recovery iterations past the seed solve. Iteration 0 is plain postselection, so the unrecovered control for every run is the first entry of its own trace.")
    parser.add_argument("--recovery-batches", type=int, default=1, help="Batches per recovery iteration. The default of 1 means no subsampling, which keeps the comparison about recovery rather than about batching.")
    parser.add_argument("--recovery-samples-per-batch", type=int, default=None, help="Configurations per recovery batch. Unset sends every recovered configuration to the solver.")
    parser.add_argument("--recovery-seed", type=int, default=0, help="Seed for the recovery repair rule.")
    parser.add_argument("--recovery-mode", type=str, default="occupancy", choices=["occupancy", "flat"], help="Where the repair rule gets its occupancies. 'occupancy' is S-CORE proper, guided by the previous solve. 'flat' is the ablation: the prior is pinned at the naive filling ratio and never updated, so the Hamming weight is repaired at random.")
    parser.add_argument("--save-sqd-execution", action="store_true", default=False, help=f"Save each SQD run's sampled bitstrings to {EXECUTION_CACHE_NAME} in its working directory, right after sampling, so the classical half can be replayed with --load-sqd-execution.")
    parser.add_argument("--load-sqd-execution", type=str, default=None, help=f"Output directory of an earlier run made with --save-sqd-execution (the timestamped one). Each instance's bitstrings are read from <dir>/<backend>/<instance>/{EXECUTION_CACHE_NAME} instead of running the circuit, so only postselection, configuration recovery and diagonalization are run and profiled. Needs no API key or backend; implies --sqd-runs and skips every other run.")
    parser.add_argument("--sqd-survival-only", action="store_true", default=False, help="Stop SQD after postselection: report the survival rate and skip configuration recovery and diagonalization entirely. Energies in the result are null. Cannot be combined with --config-recovery, which needs the solves.")
    args = parser.parse_args()
    if args.sqd_survival_only and args.config_recovery:
        parser.error("--sqd-survival-only skips the solves that --config-recovery is built on; pass one or the other.")
    return args

if __name__ == "__main__":

    # Parse command-line arguments
    args = parse_args()

    # Load the API key

    # A FakeBackend is built entirely from local calibration snapshots, so no
    # credentials are needed (and none should be required to run offline).
    # Neither does replaying a cached SQD execution, which touches no backend.
    if args.load_sqd_execution:
        token = None
        logger.info("Loading cached SQD executions; skipping API key.")
    elif args.fake:
        token = None
        logger.info("Fake backend mode; skipping API key.")
    else:
        with open(args.api_file, "r") as f:
            data = json.load(f)

        token = data["apikey"]
        logger.info("API Key fetched successfully.")

    # Create profile directory first, it will contain the different programs and methods we run

    output_base_dir = pathlib.Path(args.output_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')

    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir, exist_ok=True)

    # Set logging level based on verbose flag and configure file logging
    log_file = os.path.join(output_base_dir, "motivational_experiments.log")
    log_level = logging.INFO if args.verbose else logging.WARNING
    
    # Configure logging to write to both file and console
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
    
    # A cached replay has no backend to run anything else on, so it is SQD only.
    if args.load_sqd_execution:
        if progs:
            logger.warning("--load-sqd-execution runs SQD only; skipping the QASM programs.")
        progs = []
        args.sqd_runs = True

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
    elif args.load_sqd_execution:
        # Replay whichever backends the cached run produced.
        backends = sorted(
            entry.name for entry in pathlib.Path(args.load_sqd_execution).iterdir()
            if entry.is_dir()
        )

    for backend_name in backends:
        if args.load_sqd_execution:
            backend_info = None
        elif args.fake:
            logger.warning("Fake backend mode enabled. Circuits will be executed on a local FakeBackend with no IBM account.")
            backend_type = BackendType.IBM.FAKE_IBM
        elif not args.real:
            logger.warning("Simulation mode enabled. Circuits will be executed on a local simulator instead of real QPUs.")
            backend_type = BackendType.IBM.AER_FROM_NOISE
        else:
            logger.warning("Real QPU mode enabled. Circuits will be executed on real quantum hardware.")
            backend_type = BackendType.IBM.REAL_IBM

        if not args.load_sqd_execution:
            backend_config = BackendConfig(
                backend_name=backend_name,
                apikey=token,
                backend_type=backend_type,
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
                            max_num_samples=100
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
                # PEC Mitigation with Mitiq (open source) with profiler
                ##

                logging.warning("Running PEC mitigation with Mitiq...")

                technique_config = TechniqueConfig(
                    technique=QEMTechnique.PEC,
                    provider=QEMProvider.Mitiq.PEC,
                    technique_config=PECConfig(
                        max_num_samples=100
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
                        max_num_samples=100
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


        ##
        # SQD Mitigation with IBM (closed source)
        #
        # SQD runs over its own instance set rather than the QASM programs above.
        # It does not measure a fixed observable: it samples computational-basis
        # configurations and diagonalizes a Hamiltonian in the subspace they span,
        # so each problem is a (circuit, Hamiltonian) pair that a bare .qasm file
        # cannot express. Instances come from `scripts/gen_sqd_problems.py`.
        ##

        if args.sqd_runs and (args.ibm_runs or args.load_sqd_execution):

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

            # One (sidecar, run name, cache file) per run. Live, that is one run
            # per instance. Replaying, it is one per cached execution of the
            # instance: sqd_gen_cache.py writes one per layout and repeat, and
            # each gets its own working directory named after its cache.
            sqd_run_list = []
            for sidecar in sqd_instances:
                instance_name = sidecar.name.replace(".ham.json", "")
                if not args.load_sqd_execution:
                    sqd_run_list.append((sidecar, instance_name, None))
                    continue
                cache_files = find_executions(
                    os.path.join(args.load_sqd_execution, os.path.basename(backend_name)),
                    instance_name, args.sqd_layouts)
                # Only worth a warning when the instance was asked for by
                # name; otherwise most of the catalogue has no cache.
                if not cache_files:
                    (logger.warning if args.instances else logger.info)(
                        f"Skipping {instance_name}: no cached execution for it under {args.load_sqd_execution}.")
                for cache_file in cache_files:
                    sqd_run_list.append((sidecar, pathlib.Path(cache_file).parent.name, cache_file))

            for sidecar, run_name, cache_file in sqd_run_list:

                instance_name = sidecar.name.replace(".ham.json", "")

                logger.info(f"\n\n=== Running SQD for instance: {run_name} ===")

                working_dir = os.path.join(
                    output_base_dir, os.path.basename(backend_name), run_name
                )

                # Read before the profiler starts, so the disk read is not
                # counted against the classical postprocessing. An explicit
                # --sqd-shots replays that prefix of the cache; without one,
                # every cached shot is used.
                cached_execution = None
                if cache_file is not None:
                    cached_execution = load_execution(cache_file)
                    if args.sqd_shots is not None:
                        try:
                            cached_execution = truncate_execution(cached_execution, args.sqd_shots)
                        except ValueError as e:
                            logger.warning(f"Skipping {run_name}: {e}")
                            continue

                if not os.path.exists(working_dir):
                    os.makedirs(working_dir, exist_ok=True)

                ###
                # Circuit Generation
                ###

                # On a replay, whatever was taken from the cache, so the
                # result JSON reports what was actually solved.
                if cached_execution is not None:
                    sqd_shots = cached_execution["shots"]
                else:
                    sqd_shots = args.sqd_shots if args.sqd_shots is not None else default_sqd_shots

                # SQDGenerator reads num_qubits from the sidecar, and sets
                # ideal_measurement_value to the exact ground-state energy in the
                # correct electron-number sector. No mirroring: a mirrored circuit
                # prepares |0..0>, whose sampled subspace holds no chemistry.
                sqd_problem_config = ProblemConfig(
                    problem_type=WorkloadType.Application.SQD,
                    shots=sqd_shots,
                    generate_mirror=False,
                )
                sqd_problem = SQDGenerator(
                    config=sqd_problem_config, problem_file=str(sidecar)
                ).generate()

                if args.config_recovery:
                    # Same knobs as sqd_layout_exp.py, minus the per-repeat
                    # seed offset: this script runs each instance once. See
                    # qem_profiler.techniques.sqd.recovery.
                    sqd_problem.extra_params["configuration_recovery"] = {
                        "iterations": args.recovery_iterations,
                        "num_batches": args.recovery_batches,
                        "samples_per_batch": args.recovery_samples_per_batch,
                        "repair_mode": args.recovery_mode,
                        "seed": args.recovery_seed,
                    }

                if args.sqd_survival_only:
                    sqd_problem.extra_params["survival_only"] = True

                if cached_execution is not None:
                    sqd_problem.extra_params["cached_execution"] = cached_execution
                elif args.save_sqd_execution:
                    sqd_problem.extra_params["execution_cache_file"] = os.path.join(
                        working_dir, EXECUTION_CACHE_NAME)
                    sqd_problem.extra_params["execution_cache_metadata"] = {
                        "instance": instance_name}

                logging.warning(
                    f"Running SQD {'survival only' if args.sqd_survival_only else 'mitigation'} "
                    f"{'from cached execution' if cached_execution else 'with IBM'} "
                    f"on {instance_name} "
                    f"({sqd_problem.circuit.num_qubits} qubits, "
                    f"{sqd_shots} shots)..."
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

                start_profile_sqd()

                baseline_time = time.perf_counter()

                try:
                    technique = SQD_Cached if cached_execution is not None else SQD_IBM
                    mitigated_result = technique(backend_info, technique_config).run(sqd_problem)
                except ValueError as e:
                    logger.warning(f"Skipping {instance_name}: {e}")
                    continue
                finally:
                    stop_time = time.perf_counter() - baseline_time
                    stop_profile()

                # `time_milestones` is a list of perf_counter stamps, rebased onto
                # the start of the run so phases are comparable across instances.
                milestones = mitigated_result.metadata.get("time_milestones", [])
                execution_time_milestones: dict[str, float | None] = {"start": 0.0}

                # Compute the quantum execution time

                # Null on a replay, which ran nothing quantum; the original
                # run's time is under `cached_execution` in the result.
                execution_time_milestones["quantum_execution_time"] = (
                    None if cached_execution else milestones[1] - milestones[0])

                # Get the diagonalization time

                # Everything after the shots come back: postselection, any
                # configuration recovery, and the selected-CI solves.
                execution_time_milestones["postprocessing_time"] = milestones[3] - milestones[2]

                # Recovery interleaves repair and solves inside that span, so
                # the two are split out of it and reported disjointly:
                # `configuration_recovery_time` is the repair step alone and
                # `diagonalization_time` the solves alone, summed over every
                # recovery iteration. Without recovery there is one solve and
                # nothing to separate, so diagonalization is the whole span.
                # Survival only, there is no solve at all and the span is
                # postselection alone.
                recovery_timing = (
                    (mitigated_result.results[0].metadata.get(
                        "configuration_recovery") or {}).get("timing") or {})
                execution_time_milestones["diagonalization_time"] = (
                    None if args.sqd_survival_only else recovery_timing.get(
                        "solve_s", execution_time_milestones["postprocessing_time"]))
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

                # Every shot, one bit per qubit, packed. Popped for the same
                # reason as the SCIState: jsonpickle would inline the whole
                # array as decimal text. Retained rather than dropped because
                # without per-shot data the sampled distribution can only be
                # tested for uniformity *indirectly*, through kept/unique_kept
                # and the recovered determinant labels. Unpack with
                # np.unpackbits(packed_bits, axis=1, count=num_qubits).
                raw_samples = result.metadata.pop("raw_samples", None)
                raw_samples_file = None
                if raw_samples is not None:
                    raw_samples_file = f"{working_dir}/samples.npz"
                    np.savez_compressed(
                        raw_samples_file,
                        packed_bits=raw_samples,
                        num_qubits=np.array(
                            result.metadata.pop(
                                "raw_samples_num_qubits",
                                sqd_problem.circuit.num_qubits)),
                    )

                # Leakage, measured directly rather than inferred from the energy.
                # `below_reference` below only fires when the correct sector's
                # ground state is *not* the global one, which is true for exactly
                # one catalogue instance (h3plus, a cation, 33 mHa). Everywhere
                # else a leaked solve lands above the reference and is invisible.
                postselection = result.metadata.get("postselection", {})
                survival = postselection.get("survival_fraction")
                if survival is not None and survival < 0.999:
                    logger.warning(
                        f"{instance_name}: only {survival:.1%} of "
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
                            f"{instance_name}: SQD energy {sqd_energy:.6f} is below the "
                            f"reference {fci_energy:.6f}; samples likely leaked out of "
                            "the correct electron-number sector."
                        )

                with open(f"{working_dir}/sqd_ibm_result.json", "w") as f:
                    data = {
                        "instance": instance_name,
                        "run_name": run_name,
                        "eigen": result.metadata,
                        "num_qubits": sqd_problem.circuit.num_qubits,
                        "shots": sqd_shots,
                        "sqd_energy": sqd_energy,
                        "reference_energy": fci_energy,
                        "energy_error": energy_error,
                        "below_reference": below_reference,
                        "postselection": postselection,
                        # True when --sqd-survival-only stopped the run after
                        # postselection; every energy field is then null.
                        "survival_only": args.sqd_survival_only,
                        # Null unless --config-recovery ran. Hoisted out of
                        # `eigen` so the trace sits beside the postselection
                        # counts it replaces; trace[0] is the unrecovered
                        # control on the same shots.
                        "configuration_recovery": result.metadata.get(
                            "configuration_recovery"),
                        "sci_state_file": sci_state_file,
                        "raw_samples_file": raw_samples_file,
                        # Null unless replayed with --load-sqd-execution.
                        "cached_execution": result.metadata.get("cached_execution"),
                        "reference_overlap": result.metadata.get("reference_overlap"),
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
                    }
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore
