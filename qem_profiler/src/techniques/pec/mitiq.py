"""
Probabilistic Error Cancellation (PEC) technique.

PEC learns a quasi-probability representation of ideal gates in terms of
noisy implementable operations, then samples from this representation to
construct an unbiased estimator of the noise-free expectation value.

Two provider backends:
  - IBM:   Uses qiskit-ibm-runtime Estimator resilience_level=3 (PEC mode)
  - Mitiq: Uses mitiq's pec module for local simulation
"""

import logging
import time
from typing import List, Any, Callable, Sequence
import numpy as np

from qiskit.circuit import QuantumCircuit

from qem_profiler.src.utils.helpers import fidelity_calculation
from qem_profiler.src.workloads.base import GeneratedProblem
from qem_profiler.src.techniques.base import QEMTechniqueBase, MitigatedResult, REMTechniqueBase
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import QEMProvider, QEMTechnique, PECConfig

from mitiq import Observable, pec
from mitiq.executor import Executor
from mitiq.pec.representations.depolarizing import (
    QPROGRAM,
    represent_operation_with_local_depolarizing_noise,
)

logger = logging.getLogger(__name__)


class DummyExecutor(Executor):

    def __init__(
        self,
        executor: Callable[[QPROGRAM | Sequence[QPROGRAM]], Any],
        max_batch_size: int = 75,
        profile_executor: Callable[[int], None] | None = None,
        num_samples: int = 0,
    ) -> None:
        
        # Just pass the arguments to the parent

        super().__init__(executor, max_batch_size)

        self.profile_executor = profile_executor
        self.num_samples = num_samples

    def evaluate(
        self,
        circuits: QPROGRAM | list[QPROGRAM],
        observable: Observable | None = None,
        force_run_all: bool = True,
        **kwargs: Any,
    ) -> list[float]:
        # Run the real executor for each circuit

        print(f"Executing batch of {len(circuits)} circuits with DummyExecutor...")

        res = super().evaluate(circuits, observable, force_run_all, **kwargs)

        # Start the profiler

        if self.profile_executor:

            print("Starting profiler...")
            self.profile_executor(self.num_samples)

        return res


class PEC_Mitiq(QEMTechniqueBase):
    """PEC via Mitiq (works with local backends / simulators).
    (or real backend).

    Requires a noise model to learn the quasi-probability representations.
    """

    _SKIP_OPS = {"barrier", "measure", "reset", "delay", "snapshot"}

    def run(
        self,
        problem: GeneratedProblem,
        pre_function: Callable[[int], None] | None = None,
        post_function: Callable[[int], None] | None = None,

    ) -> MitigatedResult:

        assert(self.config.technique == QEMTechnique.PEC)
        assert(self.config.provider == QEMProvider.Mitiq.PEC)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])
        assert isinstance(self.config.technique_config, PECConfig)

        pec_cfg = self.config.technique_config

        num_samples = pec_cfg.max_num_samples

        # -- Get transpiled circuit --
        transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, problem)

        noise_build_t = time.perf_counter()

        # -- Learn quasi-probability representations --
        representations = self._build_representations(transpiled_problem.circuit)

        noise_build_time = time.perf_counter() - noise_build_t

        results = []

        total_time_qpus = []
        time_milestones = []

        def estimator_executor(qc: QPROGRAM) -> float:
            assert isinstance(qc, QuantumCircuit), "Current executor only supports QuantumCircuit"
            if len(results) == 1:
                time_milestones.append(time.perf_counter() - time_milestones[0])
                
            updated_problem = GeneratedProblem(
                config=transpiled_problem.config,
                circuit=qc,
                observable=transpiled_problem.observable,
                ideal_bitstring=transpiled_problem.ideal_bitstring,
                ideal_measurement_value=transpiled_problem.ideal_measurement_value,
                extra_params=transpiled_problem.extra_params,
            )

            start_time_local = time.perf_counter()
            result = REMTechniqueBase.call_method(self.backend_info,
                                                            self.config.rem_config,
                                                            updated_problem)
            results.append(result)
            end_time_local = time.perf_counter()
            
            total_time_qpus.append(end_time_local - start_time_local)
            logger.info(f"Sample {len(results)} took {end_time_local - start_time_local} seconds")
            
            if len(results) == num_samples+1:
                time_milestones.append(time.perf_counter() - time_milestones[0])

            return result.measurement_value

        unmitigated_value = estimator_executor(transpiled_problem.circuit)
        logger.info(f"Unmitigated value: {unmitigated_value}")
        logger.info(f"Running PEC with {num_samples} samples")

        time_milestones.append(time.perf_counter())
        time_milestones.append(0)

        exec = DummyExecutor(
            executor=estimator_executor,
            profile_executor=pre_function if pre_function else None,
            num_samples=num_samples,
        )

        pec_data = pec.execute_with_pec(
            circuit=transpiled_problem.circuit,
            executor=exec,
            representations=representations,
            num_samples=num_samples,
            random_state=42,
            full_output=True
        )

        # All classical operations are done, stop the profiler

        post_function(num_samples) if post_function else None

        assert isinstance(pec_data, tuple), "Expected a tuple of (mitigated_value, pec_data)"
        mitigated_value, _ = pec_data
        std_error = pec_data[1]["pec_error"]

        # Calculate fidelity value compared to the ideal value
        result_fidelity = fidelity_calculation(
            transpiled_problem.ideal_measurement_value,
            mitigated_value
        )

        results.pop(0)
        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=results,
            mitigated_value=mitigated_value,
            raw_value=unmitigated_value,
            std_error=std_error,
            mitigated_fidelity=result_fidelity,
            num_circuits_executed=len(results),
            total_shots=len(results) * transpiled_problem.config.shots,
            metadata={
                "technique": "pec",
                "provider": "mitiq",
                "num_samples": num_samples,
                "qpu_times": total_time_qpus,
                "time_milestones": time_milestones,
                "noise_build_time": noise_build_time,
            },
        )

    def _build_representations(
        self,
        transpiled_circuit: QuantumCircuit,
        fallback_1q_error: float = 1e-4,
        fallback_2q_error: float = 1e-2,
    ) -> List:
        """
        Build PEC representations from IBM calibration data.
    
        For each unique (gate, qubits) pair in the transpiled circuit, we:
        1. Look up the gate error from backend.properties()
        2. Approximate the noise as a local depolarizing channel
        3. Build a quasi-probability representation using Mitiq
    
        Args:
            transpiled_circuit: Circuit transpiled to backend's native gates
            fallback_1q_error: Default error for 1-qubit gates without calibration
            fallback_2q_error: Default error for 2-qubit gates without calibration
            
        Returns:
            List of OperationRepresentation objects for PEC

        For now we use mitiq's built-in depolarizing representations as a
        stand-in, which assumes a simple depolarizing noise channel.
        """
        cache = {}
        representations = []

        # Map circuit qubits to integer indices
        qubit_to_index = {q: i for i, q in enumerate(transpiled_circuit.qubits)}
        num_qubits = transpiled_circuit.num_qubits

        logger.info(f"\nBuilding PEC representations for {num_qubits}-qubit circuit...")

        for instr in transpiled_circuit.data:
            op = instr.operation
            name = op.name

            # Skip non-unitary operations
            if name in self._SKIP_OPS:
                continue
            
            # Get physical qubit indices
            phys_qubits = tuple(qubit_to_index[q] for q in instr.qubits)

            # Create cache key (gate name, qubits, parameters)
            params_key = tuple(np.round(op.params, 10)) if op.params else ()
            key = (name, phys_qubits, params_key)

            # Skip if already processed
            if key in cache:
                continue
            
            properties = self.backend_info.source_backend.properties()

            # Look up gate error from calibration data
            try:
                error_rate = properties.gate_error(name, list(phys_qubits))
            except Exception:
                error_rate = None

            # Use fallback if no calibration data available
            if error_rate is None or not (0.0 <= error_rate < 1.0):
                error_rate = (
                    fallback_2q_error if len(phys_qubits) >= 2 
                    else fallback_1q_error
                )
                logger.warning(f"  [warn] No calibration for {name}{phys_qubits}, "
                      f"using fallback ε={error_rate}")

            # Build a single-operation circuit on the full register
            # This ensures qubit indices match the transpiled circuit
            single_op_circ = QuantumCircuit(num_qubits)
            single_op_circ.append(op, instr.qubits)

            # Create quasi-probability representation
            rep = represent_operation_with_local_depolarizing_noise(
                ideal_operation=single_op_circ,
                noise_level=error_rate,
            )

            cache[key] = rep
            representations.append(rep)

            logger.info(f"  ✓ {name}{phys_qubits}  ε={error_rate}")

        logger.info(f"\nTotal unique representations: {len(representations)}")

        return representations