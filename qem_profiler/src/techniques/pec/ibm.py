"""
Probabilistic Error Cancellation (PEC) technique.

PEC learns a quasi-probability representation of ideal gates in terms of
noisy implementable operations, then samples from this representation to
construct an unbiased estimator of the noise-free expectation value.

Two provider backends:
  - IBM:   Uses qiskit-ibm-runtime Estimator using pec_mitigation
  - Mitiq: Uses mitiq's pec module for open source option
"""

from __future__ import annotations

import logging

from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.techniques.base import QEMTechniqueBase, MitigatedResult, REMTechniqueBase
from qem_profiler.src.utils.config import QEMTechnique, QEMProvider, PECConfig, REMTechnique
from qem_profiler.src.workloads.base import GeneratedProblem

logger = logging.getLogger(__name__)


class PEC_IBM(QEMTechniqueBase):
    """PEC via IBM Runtime Estimator (pec_mitigation=True).

    Requires a real IBM backend (cloud session).

    NOTE: This does NOT work with local simulators (FakeBackend, Aer)
    because the IBM Runtime Estimator requires a cloud session.
    """

    def run(
        self,
        problem: GeneratedProblem,
    ) -> MitigatedResult:

        # Required Mitigation
        assert(self.config.technique == QEMTechnique.PEC)
        assert(self.config.provider == QEMProvider.Qiskit.PEC)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])
        assert isinstance(self.config.technique_config, PECConfig)

        from qiskit_ibm_runtime import EstimatorOptions

        pec_cfg = self.config.technique_config
        rem_cfg = self.config.rem_config

        # REM with IBM closed source PEC will only be IBM's closed source TREX
        if rem_cfg.enabled:
            assert(rem_cfg.technique == REMTechnique.QISKIT)

        # Build options
        options = EstimatorOptions()
        options.default_shots = problem.config.shots   # type: ignore[misc]

        # Configure PEC-specific options
        max_overhead = pec_cfg.max_overhead
        noise_gain = pec_cfg.noise_gain
        max_num_samples = pec_cfg.max_num_samples

        # Since max_overhead is not set, getting it from the max_num_samples
        if max_overhead is None and max_num_samples > 1:
            max_overhead = max_num_samples * 1.0

        assert(max_overhead is not None)
        options.resilience.pec_mitigation = True                # type: ignore[union-attr]
        options.resilience.pec.max_overhead = max_overhead      # type: ignore[union-attr] 
        if noise_gain:
            options.resilience.pec.noise_gain = noise_gain          # type: ignore[union-attr] 

        problem.extra_params["estimator_options"] = options
        transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, problem)
        result = REMTechniqueBase.call_method(self.backend_info, self.config.rem_config, transpiled_problem)

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=[result],
            mitigated_value=result.measurement_value,
            raw_value=None,   # IBM doesn't easily expose unmitigated in same call
            std_error=result.raw_result.data.stds,
            mitigated_fidelity=result.fidelity,
            num_circuits_executed=int(max_overhead*transpiled_problem.config.shots),
            total_shots=int(max_overhead*transpiled_problem.config.shots),
            metadata={
                "technique": "pec",
                "provider": "ibm",
                "num_samples": int(max_overhead*transpiled_problem.config.shots),
                "max_overhead": max_overhead,
                "rem": rem_cfg.enabled
            },
        )