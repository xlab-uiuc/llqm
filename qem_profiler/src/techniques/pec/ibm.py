"""
Probabilistic Error Cancellation (PEC) technique.

PEC learns a quasi-probability representation of ideal gates in terms of
noisy implementable operations, then samples from this representation to
construct an unbiased estimator of the noise-free expectation value.

Two provider backends:
  - IBM:   Uses qiskit-ibm-runtime Estimator resilience_level=3 (PEC mode)
  - Mitiq: Uses mitiq's pec module for local simulation
"""

from __future__ import annotations

import logging
from typing import Any

from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from qem_profiler.src.techniques.base import QEMTechniqueBase, MitigatedResult
from qem_profiler.src.utils.config import QEMTechnique, QEMProvider, PECConfig
from qem_profiler.src.workloads.generators.base import GeneratedProblem
from qem_profiler.src.backends.ibm import IBMBackendProvider

logger = logging.getLogger(__name__)


class PEC_IBM(QEMTechniqueBase):
    """PEC via IBM Runtime Estimator.

    Requires a real IBM backend (cloud session).
    Uses resilience_level that activates PEC internally.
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

        options = EstimatorOptions()
        options.default_shots = problem.config.shots   # type: ignore[misc]

        try:
            options.resilience.pec_mitigation = True                    # type: ignore[union-attr]
            options.resilience.pec_max_overhead = pec_cfg.num_samples   # type: ignore[union-attr] 
        except AttributeError:
            logger.warning(
                "Could not set PEC-specific options. Check qiskit-ibm-runtime version."
            )
            options.resilience_level = 3  # type: ignore[union-attr] (adjust per version)

        problem.extra_params["estimator_options"] = options
        result = IBMBackendProvider.execute_estimator(self.backend_info, problem)

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=[result],
            mitigated_value=result.raw_result.data.evs,
            raw_value=None,   # IBM doesn't easily expose unmitigated in same call
            std_error=result.raw_result.data.stds,
            num_circuits_executed=pec_cfg.num_samples,
            total_shots=problem.config.shots * pec_cfg.num_samples,
            metadata={
                "technique": "pec",
                "provider": "ibm",
                "num_samples": pec_cfg.num_samples,
            },
        )