"""
A demo program that preform PNA methods for analysis 
"""

import json
import os

from typing import Any

import qiskit.qasm3

from mitiq.zne.inference import BatchedFactory

from qem_profiler.src.workloads.generators.trotter import TrotterGenerator
from qem_profiler.src.utils.config import ProblemConfig, WorkloadType
from qem_profiler.src.utils.config import BackendConfig, BackendType
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import TechniqueConfig, QEMTechnique, QEMProvider
from qem_profiler.src.techniques.base import NoMitigation
from qem_profiler.src.profiler.profile import ResourceProfiler, load_defaults
from qem_profiler.src.profiler.pinning import CorePinner
from qem_profiler.src.utils.config import ZNEConfig
from qem_profiler.src.techniques.zne.mitiq import ZNE_Mitiq


###
# Circuit Generation Parameters
###

# Number of QBITs to use in the circuit
num_qubits = 10

# Depth of the circuit to generate
depth = 5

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

token = json.loads(open("token.json").read())["token"]

###
# Temporary global variables
###

profiler: ResourceProfiler = ResourceProfiler()


def start_profile(factory: BatchedFactory, folding_method: Any, scale_factor: float):
    """
    Starts a profiler operation in the background
    """

    global profiler

    # Define the CSV file to store results

    factory_name = type(factory).__name__
    folding_method_name = folding_method.__name__ if callable(folding_method) else str(folding_method)

    final_csv_name = f"pna_exp_{num_qubits}q_{factory_name}_{folding_method_name}_sf{scale_factor}.csv"

    # Create the profiler directory if it doesn't exist

    profiler = ResourceProfiler(
        interval_s=profiler_interval_s,
        output=final_csv_name,
        pid=os.getpid(),
        include_children=True,
    )
    load_defaults(profiler, use_perf=profiler_use_perf, use_gpu=profiler_use_gpu)

    print("Starting profiler in background...")

    profiler.start_background()


def stop_profile(factory: BatchedFactory, folding_method: Any, scale_factor: float):
    """
    Stops the profiler operation and moves the CSV file to the final location
    with a name that reflects the parameters of the experiment.
    """

    global profiler

    # Stop the profiler as we are done doing error mitigation

    print("Stopping profiler...")

    profiler.stop()


if __name__ == "__main__":

    # Create profile directory

    if not os.path.exists(profiler_output_dir):
        os.makedirs(profiler_output_dir)

    ###
    # Backend Setup
    ###

    backend_config = BackendConfig(
        backend_name=backend_name,
        apikey=token,
        backend_type=BackendType.IBM.AER_FROM_NOISE,
    )

    backend_info = IBMBackendProvider(backend_config).get_backend()
    print(f"Backend Name: {backend_info.name}")

    ###
    # Circuit Generation
    ###

    config = ProblemConfig(problem_type=WorkloadType.Application.TROTTER, num_qubits=num_qubits, depth=depth, generate_mirror=True)
    problem = TrotterGenerator(config=config).generate()
    circuit = problem.circuit

    ###
    # Noise Learning
    ###

    # Execution involving the workload and backend provided.
    # Without involving the entire mitigation module currently!

    result = IBMBackendProvider.execute_sampler(backend_info, problem)

    with open("pdata/raw_counts.json", "w") as f:
        json.dump(result.raw_result.data.meas.get_counts(), f, indent=4)

    with open("pdata/exp_metadata.json", "w") as f:
        json.dump({
            "num_qubits": num_qubits,
            "depth": depth,
            "backend": backend_info.name,
            "expectation_value": result.expectation_value,
            "circuit": qiskit.qasm3.dumps(circuit),
        }, f, indent=4)

    # Execution involving the workload and backend provided
    # Without involving the entire mitigation module currently!

    result = IBMBackendProvider.execute_estimator(backend_info, problem)

    with open("pdata/raw_evs.json", "w") as f:
        json.dump(result.raw_result.data.evs.tolist(), f, indent=4)

    # No mitigation

    technique_config = TechniqueConfig(
        technique=QEMTechnique.NONE,
        provider=QEMProvider.Custom.UNMITIGATED,
        technique_config=None
    )

    mitigated_result = NoMitigation(backend_info, technique_config).run(problem)

    with open("pdata/unmitigated_result.json", "w") as f:
        json.dump({
            "raw_value": mitigated_result.raw_value.tolist(),
            "mitigated_value": mitigated_result.mitigated_value.tolist(),
        }, f, indent=4)

    # ZNE Mitigation with Mitiq (open source)

    technique_config = TechniqueConfig(
        technique=QEMTechnique.ZNE,
        provider=QEMProvider.Mitiq.ZNE,
        technique_config=ZNEConfig(
            scale_factors=[1.0, 1.5, 2.0, 2.5, 3.0],
            extrapolator=["exponential", "linear", "polynomial", "richardson"],
            folding_method=["global", "random"]
        )
    )

    mitigated_result = ZNE_Mitiq(backend_info, technique_config).run(problem, start_profile, stop_profile)

    with open("pdata/mitigated_result.json", "w") as f:
        json.dump({
            "raw_value": mitigated_result.raw_value.tolist(),
            "mitigated_value": mitigated_result.mitigated_value.tolist(),
            "num_circuits_executed": mitigated_result.num_circuits_executed,
        }, f, indent=4)
