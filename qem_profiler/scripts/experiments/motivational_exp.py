#!/home/ayushb/.pyenv/versions/qem-profiler-0.1/bin/python

"""
Script for running the first set of motivational experiments 
"""

import logging
import argparse
import json
import os
import time

from typing import Any

import qiskit

from qem_profiler.src.utils.config import ProblemConfig, WorkloadType
from qem_profiler.src.utils.config import BackendConfig, BackendType
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import TechniqueConfig, QEMTechnique, QEMProvider, PECConfig, ZNEConfig
from qem_profiler.src.techniques.base import NoMitigation
from qem_profiler.src.profiler.profile import ResourceProfiler, load_defaults
from qem_profiler.src.techniques.zne.mitiq import ZNE_Mitiq
from qem_profiler.src.techniques.pec.mitiq import PEC_Mitiq
from qem_profiler.src.workloads.benchmarks.qasm_bench import QASMBenchmark

logger = logging.getLogger(__name__)

###
# Circuit Generation Parameters
###

# Path to QASM programs to load
qasm_programs_list = "/home/ayushb/Github/xlab/llqm/qem_profiler/experiments/programs.txt"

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
from datetime import datetime
profiler_output_dir = f"/home/ayushb/data/motivational_experiments/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
# Enable/disable specific collectors
profiler_use_perf = True
profiler_use_pcm = True

###
# Backend Configuration
###

# Name of the backend to execute on
backends = ["ibm_kingston", "ibm_fez", "ibm_marrakesh"]

apikey_file = "/home/ayushb/Github/xlab/llqm/apikey.json"
with open(apikey_file, "r") as f:
    data = json.load(f)

token = data["apikey"]
logger.info("API Key fetched successfully.")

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

# For later when sqd is enabled
#def start_profile_sqd():
#    """
#    Starts a profiler operation in the background
#    """
#
#    global profiler, working_dir, temp_time
#
#    # Define the CSV file to store results
#
#    final_csv_name = "pna_exp_sqd.csv"
#
#    # Create the profiler directory if it doesn't exist
#
#    profiler = ResourceProfiler(
#        interval_s=profiler_interval_s,
#        output=final_csv_name,
#        output_dir=working_dir,
#        pid=os.getpid(),
#        include_children=True,
#    )
#    load_defaults(profiler, use_perf=profiler_use_perf, use_pcm=profiler_use_pcm)
#
#    logger.info("Starting profiler in background...")
#
#    profiler.start_background()


def parse_args():
    parser = argparse.ArgumentParser(description="Run motivational experiments with resource profiling.")
    parser.add_argument("--qasm-path", type=str, help="Path to QASM files directory.")
    parser.add_argument("--path-file", type=str, default=qasm_programs_list, help="Path to a text file containing paths to QASM files, one per line.")
    parser.add_argument("--enable-pinning", action="store_true", help="Enable CPU core pinning for workers.")
    parser.add_argument("--simulate", action="store_true", help="Simulate circuits instead of running on QPUs.")
    parser.add_argument("--backend-name", type=str, default=backends[0], help="Name of the backend to execute on.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()

if __name__ == "__main__":

    # Parse command-line arguments
    args = parse_args()

    # Set logging level based on verbose flag
    if args.verbose:
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    else:
        logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Iterate over all qasm files recursively in the qasm_path directory
    progs = []
    if args.qasm_path:
        for root, dirs, files in os.walk(args.qasm_path):
            for file in files:
                if file.endswith(".qasm"):
                    qasm_file_path = os.path.join(root, file)
                    logger.info(f"Adding QASM file: {qasm_file_path}")
                    progs.append(qasm_file_path)
    elif not args.path_file:
        args.path_file = qasm_programs_list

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

    # Create profile directory, it will contain the different programs and methods we run
    output_base_dir = profiler_output_dir
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir, exist_ok=True)
    
    logger.info(f"Output directory: {output_base_dir}")

    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    ###
    # Backend Setup
    ###

    if args.simulate:
        print("Simulation mode enabled. Circuits will be executed on a local simulator instead of real QPUs.")
        backend_type = BackendType.IBM.AER_FROM_NOISE
    else:
        print("Real QPU mode enabled. Circuits will be executed on real quantum hardware.")
        backend_type = BackendType.IBM.REAL

    backend_config = BackendConfig(
        backend_name=args.backend_name,
        apikey=token,
        backend_type=backend_type,
    )

    backend_info = IBMBackendProvider(backend_config).get_backend()
    print(f"Backend Name: {backend_info.name}")


    ################################################################################################################
    ################################################################################################################
    ################################################################################################################

    # Iterate over each program we found

    for prog in progs:

        print(f"\n\n=== Running experiment for program: {prog} ===")

        # Define the new output directory for resource profiling
        working_dir = os.path.join(output_base_dir, os.path.basename(prog).replace('.qasm', ''))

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
        # No mitigation
        ##

        print("\nRunning unmitigated execution...")

        technique_config = TechniqueConfig(
            technique=QEMTechnique.NONE,
            provider=QEMProvider.Custom.UNMITIGATED,
            technique_config=None
        )

        start_time = time.time()

        mitigated_result = NoMitigation(backend_info, technique_config).run(problem)

        stop_time = time.time()

        with open(f"{working_dir}/unmitigated_result.json", "w") as f:
            json.dump({
                "raw_value": mitigated_result.raw_value.tolist(),
                "mitigated_value": mitigated_result.mitigated_value.tolist(),
                "execution_time": stop_time - start_time,
            }, f, indent=4)


        ################################################################################################################
        ################################################################################################################
        ################################################################################################################


        #TODO
        ##
        # Measurement Mitigation (TREX with IBM)
        ##


        ################################################################################################################
        ################################################################################################################
        ################################################################################################################

        ##
        # ZNE Mitigation with Mitiq (open source)
        ##

        print("\nRunning ZNE mitigation with Mitiq...")

        technique_config = TechniqueConfig(
            technique=QEMTechnique.ZNE,
            provider=QEMProvider.Mitiq.ZNE,
            technique_config=ZNEConfig(
                scale_factors=[1.0, 1.5, 2.0, 2.5, 3.0],
                extrapolator=["linear"],
                folding_method=["global", "random"]
            )
        )

        start_profile_zne()
        
        start_time = time.time()

        mitigated_result = ZNE_Mitiq(backend_info, technique_config).run(problem)

        stop_time = time.time()

        stop_profile()

        # Add the start time to the milestones

        if hasattr(mitigated_result.metadata, 'time_milestones'):
            mitigated_result.metadata['time_milestones'].insert(0, start_time)
            mitigated_result.metadata['time_milestones'].append(stop_time)

        with open(f"{working_dir}/zne_mitigated_result.json", "w") as f:
            json.dump({
                "raw_value": mitigated_result.raw_value,
                "mitigated_value": mitigated_result.mitigated_value,
                "num_circuits_executed": mitigated_result.num_circuits_executed,
                "execution_time": stop_time - start_time,
                "time_milestones": mitigated_result.metadata.get("time_milestones", {}),
            }, f, indent=4)


        ################################################################################################################
        ################################################################################################################
        ################################################################################################################

        ##
        # PEC Mitigation with Mitiq (open source)
        ##

        print("\nRunning PEC mitigation with Mitiq...")

        technique_config = TechniqueConfig(
            technique=QEMTechnique.PEC,
            provider=QEMProvider.Mitiq.PEC,
            technique_config=PECConfig(
                max_num_samples=100
            )
        )

        start_profile_pec()

        start_time = time.perf_counter()

        mitigated_result = PEC_Mitiq(backend_info, technique_config).run(problem)

        stop_time = time.perf_counter()

        stop_profile()

        # Add the start time to the milestones

        if hasattr(mitigated_result.metadata, 'time_milestones'):
            mitigated_result.metadata['time_milestones'].insert(0, start_time)
            mitigated_result.metadata['time_milestones'].append(stop_time)

        with open(f"{working_dir}/pec_mitigated_result.json", "w") as f:
            json.dump({
                "raw_value": mitigated_result.raw_value,
                "mitigated_value": mitigated_result.mitigated_value,
                "num_circuits_executed": mitigated_result.num_circuits_executed,
                "execution_time": stop_time - start_time,
                "time_milestones": mitigated_result.metadata.get("time_milestones", {}),
                "noise_build_time": mitigated_result.metadata.get("noise_build_time", {}),
            }, f, indent=4)


        ################################################################################################################
        ################################################################################################################
        ################################################################################################################


        # TODO Update SQD later
        ###
        ## SQD Mitigation with IBM (open source)
        ###

        #print("\nRunning SQD mitigation with IBM...")

        #technique_config = TechniqueConfig(
        #    technique=QEMTechnique.SQD,
        #    provider=QEMProvider.Qiskit.SQD,
        #    technique_config=PECConfig(
        #        max_num_samples=100
        #    )
        #)

        #start_profile_sqd()

        #start_time = time.time()

        #mitigated_result = SQD_IBM(backend_info, technique_config).run(problem, pre_function=start_profile_sqd, post_function=stop_profile)

        #stop_time = time.time()

        #stop_profile()

        ## Add the start and stop time to the milestones

        #if hasattr(mitigated_result.metadata, 'time_milestones'):
        #    mitigated_result.metadata['time_milestones'].insert(0, start_time)
        #    mitigated_result.metadata['time_milestones'].append(stop_time)

        #with open(f"{working_dir}/sqd_mitigated_result.json", "w") as f:
        #    json.dump({
        #        "result": mitigated_result.results[0].metadata,
        #        "num_circuits_executed": mitigated_result.num_circuits_executed,
        #        "execution_time": stop_time - start_time,
        #        "time_milestones": mitigated_result.metadata.get("time_milestones", []),
        #    }, f, indent=4)
