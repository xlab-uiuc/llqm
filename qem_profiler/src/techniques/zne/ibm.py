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

from qem_profiler.src.techniques.base import QEMTechniqueBase, MitigatedResult
from qem_profiler.src.workloads.generators.base import GeneratedProblem
from qem_profiler.src.backends.ibm import IBMBackendProvider

logger = logging.getLogger(__name__)


class ZNE_IBM(QEMTechniqueBase):
    """ZNE via IBM Runtime Estimator (resilience_level=2).

    This approach works on real IBM hardware and uses IBM's built-in
    noise amplification + extrapolation pipeline.

    NOTE: This does NOT work with local simulators (FakeBackend, Aer)
    because the IBM Runtime Estimator requires a cloud session.
    """

    def run(
        self,
        problem: GeneratedProblem,
    ) -> MitigatedResult:
        from qiskit_ibm_runtime import EstimatorV2, EstimatorOptions

        # Build options
        options = EstimatorOptions()
        options.default_shots = problem.config.shots

        # Configure ZNE-specific options
        scale_factors = self.config.technique_config.scale_factors
        extrapolator = self.config.technique_config.extrapolator

        # TODO: The exact options API changes between qiskit-ibm-runtime versions.
        #       As of ~0.23, resilience options are under options.resilience.
        #       Verify and update for your installed version.
        try:
            options.resilience.zne_mitigation = True
            options.resilience.zne.noise_factors = scale_factors
            options.resilience.zne.extrapolator = extrapolator
        except AttributeError:
            logger.warning(
                "Could not set detailed ZNE options; using resilience_level=2 defaults."
            )
            options.resilience_level = 2

        problem.extra_params["estimator_options"] = options
        result = IBMBackendProvider.execute_estimator(self.backend_info, problem)

        return MitigatedResult(
            technique=self.config.technique,
            results=[result],
            mitigated_value=result.raw_result.data.evs[0],
            raw_values=None,  # IBM doesn't easily expose unmitigated in same call
            std_errors=result.raw_result.data.stds[0],
            num_circuits_executed=len(problem.observable) * len(scale_factors),
            total_shots=problem.config.shots * len(problem.observable) * len(scale_factors),
            metadata={
                "technique": "zne",
                "provider": "ibm",
                "scale_factors": scale_factors,
                "extrapolator": extrapolator,
            },
        )