"""
A demo program that preform PNA methods for analysis 
"""

import argparse
import json
import os
import time

from typing import Any

import qiskit

from mitiq.zne.inference import BatchedFactory

from qem_profiler.src.utils.config import ProblemConfig, WorkloadType
from qem_profiler.src.utils.config import BackendConfig, BackendType
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import TechniqueConfig, QEMTechnique, QEMProvider
from qem_profiler.src.techniques.base import NoMitigation
from qem_profiler.src.profiler.profile import ResourceProfiler, load_defaults
from qem_profiler.src.utils.config import ZNEConfig
from qem_profiler.src.techniques.zne.mitiq import ZNE_Mitiq
from qem_profiler.src.workloads.benchmarks.qasm_bench import QASMBenchmark


###
# Circuit Generation Parameters
###

# Number of QBITs to use in the circuit
num_qubits = 10

# Depth of the circuit to generate
depth = 5

# Path to QASM programs to load
qasm_path = "qasm_programs/"

###
# CPU Pinning Parameters
###

# Pin the main process and PNA workers to specific cores to reduce
# context-switching overhead and improve cache locality.
enable_pinning = False
# Core reserved for the coordinating/main process (set to None to leave it floating).
pinning_parent_core = 0
# Cores assigned to PNA worker subprocesses round-robin. Should have at least
# num_processes entries; extras are ignored.
pinning_worker_cores = [1, 2, 3, 4, 5, 6, 7, 8]

###
# Resource Profiling Parameters
###

# Sampling interval in seconds
profiler_interval_s = 1.0
# Directory to store profiling CSV files
profiler_output_dir = "pdata"
# Enable/disable specific collectors
profiler_use_perf = True
profiler_use_gpu = True

###
# Backend Configuration
###

# Name of the backend to execute on
backend_name = "ibm_kingston"

# Import token from JSON file

token = json.loads(open("owen_token.json").read())["token"]

###
# Temporary global variables
###

profiler: ResourceProfiler = ResourceProfiler()
working_dir: str = ""
temp_time: float = 0
temp_times: dict[str, float] = {}


def start_profile(factory: BatchedFactory, folding_method: Any, scale_factor: float):
    """
    Starts a profiler operation in the background
    """

    global profiler, working_dir, temp_time

    # Define the CSV file to store results

    factory_name = type(factory).__name__
    folding_method_name = folding_method.__name__ if callable(folding_method) else str(folding_method)

    final_csv_name = f"pna_exp_{num_qubits}q_{factory_name}_{folding_method_name}_sf{scale_factor}.csv"

    # Create the profiler directory if it doesn't exist

    profiler = ResourceProfiler(
        interval_s=profiler_interval_s,
        output=final_csv_name,
        output_dir=working_dir,
        pid=os.getpid(),
        include_children=True,
    )
    load_defaults(profiler, use_perf=profiler_use_perf, use_gpu=profiler_use_gpu)

    print("Starting profiler in background...")

    profiler.start_background()

    temp_time = time.time()


def stop_profile(factory: BatchedFactory, folding_method: Any, scale_factor: float):
    """
    Stops the profiler operation and moves the CSV file to the final location
    with a name that reflects the parameters of the experiment.
    """

    global profiler, temp_time, temp_times

    factory_name = type(factory).__name__
    folding_method_name = folding_method.__name__ if callable(folding_method) else str(folding_method)

    temp_times[f"{factory_name}_{folding_method_name}_{scale_factor}"] = time.time() - temp_time

    # Stop the profiler as we are done doing error mitigation

    print("Stopping profiler...")

    profiler.stop()


def parse_args():
    parser = argparse.ArgumentParser(description="Run PNA experiments with resource profiling.")
    parser.add_argument("--qasm-path", type=str, default=qasm_path, help="Path to QASM files.")
    parser.add_argument("--path-file", type=str, help="Path to a text file containing paths to QASM files, one per line.")
    parser.add_argument("--enable-pinning", action="store_true", help="Enable CPU core pinning for PNA workers.")
    parser.add_argument("--backend-name", type=str, default=backend_name, help="Name of the backend to execute on.")
    return parser.parse_args()

if __name__ == "__main__":

    # Parse command-line arguments

    args = parse_args()

    # Iterate over all qasm files recursively in the qasm_path directory

    progs = []

    for root, dirs, files in os.walk(args.qasm_path):
        
        for file in files:

            if file.endswith(".qasm"):

                qasm_file_path = os.path.join(root, file)

                print(f"Adding QASM file: {qasm_file_path}")
                progs.append(qasm_file_path)

    if args.path_file:

        with open(args.path_file, "r") as f:
            for line in f:
                qasm_file_path = line.strip()

                # Add the path to the git repository as the path is relative

                qasm_file_path = os.path.join("/local/qasm/", qasm_file_path)

                if os.path.isfile(qasm_file_path) and qasm_file_path.endswith(".qasm"):
                    print(f"Adding QASM file from path file: {qasm_file_path}")
                    progs.append(qasm_file_path)
                else:
                    print(f"Warning: Invalid QASM file path in path file: {qasm_file_path}")

    # Create profile directory, it will contain the different programs and methods we run

    if not os.path.exists("pdata"):
        os.makedirs("pdata")

    ###
    # Backend Setup
    ###

    backend_config = BackendConfig(
        backend_name=args.backend_name,
        apikey=token,
        backend_type=BackendType.IBM.AER_FROM_NOISE,
    )

    backend_info = IBMBackendProvider(backend_config).get_backend()
    print(f"Backend Name: {backend_info.name}")

    # Iterate over each program we found

    for prog in progs:

        print(f"\n\n=== Running experiment for program: {prog} ===")

        # Define the new output directory for resource profiling

        working_dir = f"pdata/{os.path.basename(prog).replace('.qasm', '')}"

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

        ###
        # Noise Learning
        ###

        # Execution involving the workload and backend provided.
        # Without involving the entire mitigation module currently!

        result = IBMBackendProvider.execute_sampler(backend_info, problem)

        with open(f"{working_dir}/raw_counts.json", "w") as f:
            json.dump(result.raw_result.data.meas.get_counts(), f, indent=4)

        with open(f"{working_dir}/exp_metadata.json", "w") as f:
            json.dump({
                "num_qubits": num_qubits,
                "depth": depth,
                "backend": backend_info.name,
                "expectation_value": result.expectation_value,
                "circuit": open(prog).read(),
            }, f, indent=4)

        # Execution involving the workload and backend provided
        # Without involving the entire mitigation module currently!

        result = IBMBackendProvider.execute_estimator(backend_info, problem)

        with open(f"{working_dir}/raw_evs.json", "w") as f:
            json.dump(result.raw_result.data.evs.tolist(), f, indent=4)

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

        start_time = time.time()

        mitigated_result = ZNE_Mitiq(backend_info, technique_config).run(problem, pre_function=start_profile, post_function=stop_profile)

        stop_time = time.time()

        with open(f"{working_dir}/mitigated_result.json", "w") as f:
            json.dump({
                "raw_value": mitigated_result.raw_value,
                "mitigated_value": mitigated_result.mitigated_value,
                "num_circuits_executed": mitigated_result.num_circuits_executed,
                "execution_time": stop_time - start_time,
                "mitigation_times": temp_times,
            }, f, indent=4)
