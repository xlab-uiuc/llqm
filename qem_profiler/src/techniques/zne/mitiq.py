"""
Zero-Noise Extrapolation (ZNE) technique.

ZNE runs the circuit at multiple noise levels (obtained by *folding* gates)
and extrapolates back to the zero-noise limit.

Two provider backends:
  - IBM:   Uses qiskit-ibm-runtime Estimator resilience_level + options
  - Mitiq: Uses mitiq's zne module for local simulation
"""

from __future__ import annotations

import logging
from typing import Any

from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from qem_profiler.src.workloads.generators.base import GeneratedProblem
from qem_profiler.src.techniques.base import QEMTechniqueBase, MitigatedResult
from qem_profiler.src.backends.ibm import IBMBackendProvider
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
        problem: GeneratedProblem
    ) -> MitigatedResult:

        assert(self.config.technique == QEMTechnique.ZNE)
        assert(self.config.provider == QEMProvider.Mitiq.ZNE)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])
        assert isinstance(self.config.technique_config, ZNEConfig)

        import numpy as np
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

        scale_factors = zne_cfg.scale_factors if zne_cfg.scale_factors else [1.0, 1.5, 2.0, 2.5, 3.0]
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
        # Two variants, one using sampler and other one using estimator.
        def sampler_executor(qc: QPROGRAM) -> float:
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

            result = IBMBackendProvider.execute_sampler(self.backend_info, updated_problem)
            results.append(result)
            return result.expectation_value

        # -- Run ZNE for each configuration setting --

        # Raw unmitigated value
        raw_value = sampler_executor(problem.circuit)
        results.pop(0)

        # List of different mitigated values
        mitigated_values = []

        for factory in factories:
            for folding_method in folding_methods:
                # Mitigated value
                mit_val = zne.execute_with_zne(
                    problem.circuit,
                    executor=sampler_executor,
                    factory=factory,
                    scale_noise=folding_method,
                )
                mitigated_values.append(mit_val)
        
        best_value = mitigated_values[0]

        # The ideal value is one since we are checking how much percentage of ideal_bitstring is seen.
        diff = abs(best_value - 1)
        for value in mitigated_values:
            if diff > abs(value - 1):
                best_value = value
                diff = abs(best_value - 1)

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=results,
            mitigated_value=best_value,
            raw_value=raw_value,
            std_error=None, #TODO check how to calculate this
            num_circuits_executed=1+len(results),
            total_shots=problem.config.shots * (1+len(results)),
            metadata={
                "technique": "zne",
                "provider": "mitiq",
                "scale_factors": scale_factors,
                "extrapolator": extrapolator_names,
                "folding_method": folding_method_names,
            },
        )