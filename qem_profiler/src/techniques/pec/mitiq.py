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

from qem_profiler.src.workloads.generators.base import GeneratedProblem
from qem_profiler.src.techniques.base import QEMTechniqueBase, MitigatedResult
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import QEMProvider, QEMTechnique, PECConfig

logger = logging.getLogger(__name__)

class PEC_Mitiq(QEMTechniqueBase):
    """PEC via Mitiq (works with local backends / simulators).
    (or real backend).

    Requires a noise model to learn the quasi-probability representations.
    """

    def run(
        self,
        problem: GeneratedProblem,
    ) -> MitigatedResult:

        assert(self.config.technique == QEMTechnique.PEC)
        assert(self.config.provider == QEMProvider.Mitiq.PEC)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])
        assert isinstance(self.config.technique_config, PECConfig)

        from mitiq import pec
        from mitiq.pec.types import OperationRepresentation
        import numpy as np

        pec_cfg = self.config.technique_config

        num_samples = pec_cfg.num_samples
        noise_model_source = pec_cfg.noise_model_source

        backend = self.backend_info.backend
        noise_model = self.backend_info.noise_model

        if noise_model is None:
            raise RuntimeError(
                "PEC requires a noise model but none is available on this backend. "
                "Use BackendKind.FAKE_IBM or AER_FROM_NOISE, or supply a noise model."
            )

        # -- Learn quasi-probability representations --
        representations = self._learn_representations(problem.circuit, noise_model)

        # -- Build executor --
        mitigated_values = []
        raw_values = []

        for obs in observables:
            def obs_executor(qc, _obs=obs):
                from qiskit import transpile
                tc = transpile(qc, backend=backend, optimization_level=1)
                tc.measure_all()
                job = backend.run(tc, shots=shots)
                counts = job.result().get_counts()
                return self._expectation_from_counts(counts, _obs)

            raw_val = obs_executor(circuit)
            raw_values.append(raw_val)

            mit_val = pec.execute_with_pec(
                circuit,
                executor=obs_executor,
                representations=representations,
                num_samples=num_samples,
                random_state=np.random.RandomState(self.params.get("seed", 42)),
            )
            mitigated_values.append(mit_val)

        return MitigatedResult(
            mitigated_values=mitigated_values,
            raw_values=raw_values,
            num_circuits_executed=num_samples * len(observables),
            total_shots=shots * num_samples * len(observables),
            metadata={
                "technique": "pec",
                "provider": "mitiq",
                "num_samples": num_samples,
                "noise_model_source": noise_model_source,
            },
        )

    def _learn_representations(
        self, circuit: QuantumCircuit, noise_model
    ) -> list:
        """Learn OperationRepresentations for gates in the circuit.

        TODO: This is a simplified placeholder. A production implementation should:
          1. Decompose the circuit into a gate set matching the noise model
          2. For each gate type + qubit(s), learn the quasi-probability
             representation using mitiq.pec.representations or
             mitiq.cdr (Clifford data regression) as a learning backend
          3. Cache representations for reuse across runs

        For now we use mitiq's built-in depolarizing representations as a
        stand-in, which assumes a simple depolarizing noise channel.
        """
        from mitiq.pec.representations.depolarizing import (
            represent_operations_in_circuit_with_local_depolarizing_noise,
        )

        # Estimate an effective noise level from the noise model
        # TODO: Extract per-gate error rates from the NoiseModel for more
        #       accurate representations.  Currently using a blanket estimate.
        noise_level = self.params.get("noise_level", 0.01)

        representations = represent_operations_in_circuit_with_local_depolarizing_noise(
            ideal_circuit=circuit,
            noise_level=noise_level,
        )

        logger.info("Learned %d PEC representations.", len(representations))
        return representations

    @staticmethod
    def _expectation_from_counts(counts, observable):
        """Reuse the same logic as ZNE_Mitiq."""
        from qem_profiler.techniques.zne import ZNE_Mitiq
        return ZNE_Mitiq._expectation_from_counts(counts, observable)