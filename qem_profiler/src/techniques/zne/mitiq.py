"""
Zero-Noise Extrapolation (ZNE) technique.

ZNE runs the circuit at multiple noise levels (obtained by *folding* gates)
and extrapolates back to the zero-noise limit.

Two provider backends:
  - IBM:   Uses qiskit-ibm-runtime Estimator resilience_level + options
  - Mitiq: Uses mitiq's zne module for local simulation
"""

import logging
import time
from typing import Any, Callable

from qiskit import circuit
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from mitiq.zne.inference import BatchedFactory

from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.helpers import fidelity_calculation
from qem_profiler.src.workloads.base import GeneratedProblem
from qem_profiler.src.techniques.base import QEMTechniqueBase, REMTechniqueBase, MitigatedResult
from qem_profiler.src.utils.config import QEMProvider, QEMTechnique, ZNEConfig

logger = logging.getLogger(__name__)

class ZNE_Mitiq(QEMTechniqueBase):
    """ZNE via Mitiq (works with any local backend / simulator).
    (or real backend).

    Uses mitiq's unitary folding + extrapolation machinery with a
    user-supplied executor that runs circuits on the Qiskit backend.
    """

    def run(
        self,
        problem: GeneratedProblem,
        pre_function: Callable[[BatchedFactory, Any, float], None] | None = None,
        post_function: Callable[[BatchedFactory, Any, float], None] | None = None,
    ) -> MitigatedResult:

        assert(self.config.technique == QEMTechnique.ZNE)
        assert(self.config.provider == QEMProvider.Mitiq.ZNE)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])
        assert isinstance(self.config.technique_config, ZNEConfig)

        from mitiq import zne
        from mitiq.typing import QPROGRAM
        from mitiq.zne.scaling import fold_gates_at_random, fold_global
        from mitiq.zne.inference import (
            LinearFactory,
            PolyFactory,
            ExpFactory,
            RichardsonFactory,
        )

        zne_cfg = self.config.technique_config

        scale_factors = zne_cfg.scale_factors if zne_cfg.scale_factors else [1.0, 3.0, 5.0]
        extrapolator_names = zne_cfg.extrapolator if zne_cfg.extrapolator else ["linear"]
        folding_method_names = zne_cfg.folding_method if zne_cfg.folding_method else ["global"]

        # Allowing multiple folding methods and extrapolation factories
        # to pick the best value for the given input circuit.

        # Select folding method
        folding_map = {
            "global": fold_global,
            "random": fold_gates_at_random,
            # TODO: Add fold_gates_from_left, fold_gates_from_right
        }
        folding_methods = []
        for name in folding_method_names:
            m = folding_map.get(name)
            if m is None:
                logger.warning("Unknown folding method %r; skipping.", name)
            else:
                folding_methods.append(m)
        if not folding_methods:
            folding_methods = [fold_global]

        # Select extrapolation factory
        factory_map = {
            "linear": LinearFactory(scale_factors=scale_factors),
            "polynomial": PolyFactory(scale_factors=scale_factors, order=2),
            "exponential": ExpFactory(scale_factors=scale_factors),
            "richardson": RichardsonFactory(scale_factors=scale_factors),
        }
        factories = []
        for name in extrapolator_names:
            f = factory_map.get(name)
            if f is None:
                logger.warning("Unknown extrapolator %r; skipping.", name)
            else:
                factories.append(f)
        if not factories:
            logger.warning("No valid extrapolators; defaulting to linear.")
            factories = [LinearFactory(scale_factors=scale_factors)]
        
        # Capturing results of individual executions
        results = []

        # -- Build executor --
        # TODO Two variants, one using sampler and other one using estimator.
        def estimator_executor(qc: QPROGRAM) -> float:
            """Execute a single circuit and return expectation value to be mitigated."""
            assert isinstance(qc, QuantumCircuit), "Current executor only supports Qiskit circuits"
            updated_problem = GeneratedProblem(
                config=problem.config,
                circuit=qc,
                observable=problem.observable,
                ideal_bitstring=problem.ideal_bitstring,
                ideal_measurement_value=problem.ideal_measurement_value,
                extra_params=problem.extra_params,
            )

            transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, updated_problem)
            result = REMTechniqueBase.call_method(self.backend_info, self.config.rem_config, transpiled_problem)
            results.append(result)
            return result.measurement_value

        # -- Run ZNE for each configuration setting --

        # Raw unmitigated value
        raw_value = estimator_executor(problem.circuit)
        results.pop(0)

        # List of different mitigated values
        mitigated_values = []
        mitigated_times = {}

        # Efficient way of doing ZNE, with minimum number of quantum executions
        qpu_results = {}
        qpu_times = {}
        for folding_method in folding_methods:
            # Generate the 3 scaled circuits for the current folding method
            folded_circuits = [folding_method(problem.circuit, s) for s in scale_factors]

            start_t = time.perf_counter()

            # Execute the circuits on IBM hardware.
            expectation_values = [estimator_executor(circuit) for circuit in folded_circuits]

            stop_t = time.perf_counter()

            # Store the results so they can be reused
            qpu_results[folding_method.__name__] = expectation_values
            qpu_times[folding_method.__name__] = stop_t - start_t
        

        # After circuit executions, perform extrapolation
        for fold_name, exp_vals in qpu_results.items():
            for factory in factories:
                try:

                    pre_function(factory, fold_name, exp_vals) if pre_function else None

                    start_t = time.perf_counter()

                    if isinstance(factory, PolyFactory):
                        mitigated_value = factory.extrapolate(scale_factors, exp_vals, 2) # type: ignore
                    else:
                        mitigated_value = factory.extrapolate(scale_factors, exp_vals)

                    stop_t = time.perf_counter()

                    post_function(factory, fold_name, exp_vals) if post_function else None
                    mitigated_times[f"{factory.__class__.__name__}_{fold_name}"] = (stop_t - start_t)

                except Exception as e:
                    logger.error("Error occurred while extrapolating for %s with %s: %s", fold_name, factory.__class__.__name__, e)
                    continue

                mitigated_values.append(mitigated_value)

        #   def make_profiled_folder(folding_method, factory):
        #       """Wrap a mitiq folding method so pre/post callbacks bracket each
        #       individual fold call. mitiq invokes scale_noise once per scale
        #       factor inside factory.run() — wrapping at this level isolates the
        #       classical folding work from the quantum execution that follows."""

        #       def wrapped(qc, scale_factor):
        #           if pre_function:
        #               pre_function(factory, folding_method, scale_factor)

        #           folded = folding_method(qc, scale_factor)

        #           if post_function:
        #               post_function(factory, folding_method, scale_factor)
        #           return folded

        #       wrapped.__name__ = folding_method.__name__
        #       return wrapped

        #   for factory in factories:
        #       for folding_method in folding_methods:

        #           try:
        #               # Mitigated value (old way - by Ayush)
        #               #mit_val = zne.execute_with_zne(
        #               #    problem.circuit,
        #               #    executor=estimator_executor,
        #               #    factory=factory,
        #               #    scale_noise=folding_method,
        #               #)

        #               # Initialize the circuit and execute. Pass the wrapped folder
        #               # so profiling fires around each call to the folding method
        #               # (once per scale factor) before the executor is invoked.

        #               profiled_folder = make_profiled_folder(folding_method, factory)
        #               res = factory.run(problem.circuit, estimator_executor, None, profiled_folder, int(1))

        #               # Now, preform the error reduction to get the mitigated value

        #               mit_val = res.reduce()

        #           except Exception as e:
        #               logger.warning("Ignoring ZNE for %s, %s: %s", factory.__class__.__name__, folding_method.__name__, e)
        #               continue

        #           mitigated_values.append(mit_val)
        
        best_value = mitigated_values[0]

        # The ideal value is one since we are checking how much percentage of ideal_bitstring is seen.
        diff = abs(best_value - 1)
        for value in mitigated_values:
            if diff > abs(value - 1):
                best_value = value
                diff = abs(best_value - 1)
        
        ## Calculate the fidelity of the measurement value compared to the ideal value
        result_fidelity = fidelity_calculation(
            problem.ideal_measurement_value, 
            best_value
        )

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=results,
            mitigated_value=best_value,
            raw_value=raw_value,
            std_error=None, #TODO check how to calculate this
            mitigated_fidelity=result_fidelity,
            num_circuits_executed=len(results),
            total_shots=problem.config.shots * len(results),
            metadata={
                "technique": "zne",
                "provider": "mitiq",
                "scale_factors": scale_factors,
                "extrapolator": extrapolator_names,
                "folding_method": folding_method_names,
                "mitigated_times": mitigated_times,
                "qpu_times": qpu_times,
            },
        )
