"""
Twirled Readout Error eXtinction (TREX) technique.

TREX is a technique for mitigating readout errors in quantum circuits by applying a series of twirling operations to the measurement basis.

Two provider backends:
  - IBM:   Uses qiskit-ibm-runtime Estimator resilience_level + options
  - Mitiq: Uses mitiq's trex module for open source option
"""

from __future__ import annotations

import logging

from qem_profiler.src.techniques.base import REMTechniqueBase
from qem_profiler.src.workloads.base import GeneratedProblem
from qem_profiler.src.backends.base import ExecutionResult
from qem_profiler.src.utils.config import REMTechnique

logger = logging.getLogger(__name__)

class TREX_IBM(REMTechniqueBase):
    """TREX via IBM Runtime Estimator (resilience_level=1).

    This approach works on real IBM hardware and uses IBM's built-in
    TREX functionality.

    NOTE: This does NOT work with local simulators (FakeBackend, Aer)
    because the IBM Runtime Estimator requires a cloud session.
    """

    def run(
        self,
        problem: GeneratedProblem
    ) -> ExecutionResult:
        
        # Required mitigation
        assert(self.config.enabled == True)
        assert(self.config.technique == REMTechnique.QISKIT)

        from qem_profiler.src.backends.ibm import IBMBackendProvider
        from qiskit_ibm_runtime import EstimatorOptions

        options = problem.extra_params.get("estimator_options", None)
        if not (options and options.resilience_level == 2):
            options = EstimatorOptions()
            options.default_shots = problem.config.shots  # type: ignore[misc]
            # Set the resilience level to 1 (TREX error mitigation)
            # Might be overridden by specific QEM techniques if needed like ZNE
            options.resilience_level = 1                  # type: ignore[misc]

        problem.extra_params["estimator_options"] = options
        result = IBMBackendProvider.execute_estimator(self.backend_info, problem)
        result.metadata["measurement_mitigation"] = REMTechnique.QISKIT
        return result