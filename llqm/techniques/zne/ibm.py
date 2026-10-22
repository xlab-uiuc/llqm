"""
Zero-Noise Extrapolation (ZNE) technique.

ZNE runs the circuit at multiple noise levels (obtained by *folding* gates)
and extrapolates back to the zero-noise limit.

Two provider backends:
  - IBM:   Uses qiskit-ibm-runtime Estimator zne_mitigation option (overrides resilience_level)
  - Mitiq: Uses mitiq's zne module for open-source option
"""

from __future__ import annotations

import logging

from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import QEMTechnique, QEMProvider, ZNEConfig, REMTechnique
from qem_profiler.src.techniques.base import QEMTechniqueBase, MitigatedResult, REMTechniqueBase
from qem_profiler.src.workloads.base import GeneratedProblem

logger = logging.getLogger(__name__)


class ZNE_IBM(QEMTechniqueBase):
    """ZNE via IBM Runtime Estimator (zne_mitigation=True).

    This approach works on real IBM hardware and uses IBM's built-in
    noise amplification + extrapolation pipeline.

    NOTE: This does NOT work with local simulators (FakeBackend, Aer)
    because the IBM Runtime Estimator requires a cloud session.
    """

    def run(
        self,
        problem: GeneratedProblem,
    ) -> MitigatedResult:

        # Required Mitigation
        assert(self.config.technique == QEMTechnique.ZNE)
        assert(self.config.provider == QEMProvider.Qiskit.ZNE)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])
        assert isinstance(self.config.technique_config, ZNEConfig)

        from qiskit_ibm_runtime import EstimatorOptions
        from qem_profiler.src.techniques.base import set_shot_budget

        zne_cfg = self.config.technique_config
        rem_cfg = self.config.rem_config

        # REM with IBM closed source ZNE will only be IBM's closed source TREX
        if rem_cfg.enabled:
            assert(rem_cfg.technique == REMTechnique.QISKIT)

        # Build options
        options = EstimatorOptions()
        set_shot_budget(options, problem.config.shots)

        # Configure ZNE-specific options
        scale_factors = zne_cfg.scale_factors
        extrapolator = zne_cfg.extrapolator


        # TODO: The exact options API changes between qiskit-ibm-runtime versions.
        #       As of ~0.23, resilience options are under options.resilience.
        #       Verify and update for your installed version.
        try:
            if scale_factors or extrapolator:
                options.resilience.zne_mitigation = True                    # type: ignore[union-attr]
                if scale_factors:
                    options.resilience.zne.noise_factors = scale_factors        # type: ignore[union-attr]
                if extrapolator:
                    options.resilience.zne.extrapolator = tuple(extrapolator)   # type: ignore[union-attr]
            else:
                raise ValueError("Neither scale_factors nor extrapolator are provided for ZNE, switching to default options.")
        except Exception as e:
            logger.warning(f"Error occurred while configuring ZNE options: {e}")
            if rem_cfg.enabled:
                logger.info(
                    "Since REM enabled, for ZNE options; using resilience_level=2 defaults."
                )
                options.resilience_level = 2  # type: ignore[misc]
            else:
                logger.info(
                    "Since REM disabled, for ZNE options; using default options."
                )
                options.resilience.zne_mitigation = True                    # type: ignore[union-attr]


        transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, problem)
        result = REMTechniqueBase.call_method(self.backend_info, self.config.rem_config, transpiled_problem, options)

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=[result],
            mitigated_value=result.measurement_value,
            raw_value=result.raw_result.data.evs_noise_factors[0],  # IBM doesn't easily expose unmitigated in same call, inferring for extrapolated value
            std_error=result.raw_result.data.stds,
            mitigated_fidelity=result.fidelity,
            num_circuits_executed=len(transpiled_problem.observable) * len(scale_factors),
            total_shots=transpiled_problem.config.shots * len(transpiled_problem.observable) * len(scale_factors),
            metadata={
                "technique": "zne",
                "provider": "ibm",
                "scale_factors": scale_factors,
                "extrapolator": extrapolator,
                "rem": rem_cfg.enabled,
                "results_metadata": result.metadata
            },
        )