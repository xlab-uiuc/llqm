"""
Propagated Noise Absorption (PNA) technique.

PNA takes a sparse Pauli-Lindblad noise model of every entangling layer,
propagates the inverse of that noise forward through the rest of the circuit,
and absorbs it into the observable. Measuring the resulting noise-mitigating
observable on the unmodified noisy circuit estimates the noise-free
expectation value of the original observable.

Pauli twirling turns non-Pauli noise (such as thermal relaxation) into the
Pauli noise the model describes. It applies to any technique rather than to PNA
alone, so it is configured separately, via ``TechniqueConfig.twirling_config``
(see ``techniques/twirling``). It runs before the noise model is built, since
it decides the circuits that are actually executed.

One provider backend:
  - Open: Uses qiskit-addon-pna with the shared Pauli-Lindblad noise model
"""

from __future__ import annotations

import dataclasses
import logging
import time

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit_ibm_runtime import EstimatorOptions
from qiskit_addon_pna import generate_noise_mitigating_observable

from qem_profiler.src.utils.helpers import fidelity_calculation
from qem_profiler.src.workloads.base import GeneratedProblem
from qem_profiler.src.techniques.base import (
    QEMTechniqueBase,
    MitigatedResult,
    REMTechniqueBase,
    TwirlingTechniqueBase,
)
from qem_profiler.src.utils.noise import (
    PauliLindbladNoiseModel,
    build_pauli_lindblad_model,
)
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import QEMProvider, QEMTechnique, PNAConfig, ProblemConfig

logger = logging.getLogger(__name__)


class PNA_Open(QEMTechniqueBase):
    """PNA via qiskit-addon-pna (works with local backends / simulators).

    Requires a Pauli-Lindblad noise model of the circuit's layers.

    NOTE: qiskit-addon-pna spawns worker processes, so the calling script
    must run this inside an ``if __name__ == "__main__":`` guard.
    """

    def run(
        self,
        problem: GeneratedProblem,
    ) -> MitigatedResult:

        # Required Mitigation
        assert(self.config.technique == QEMTechnique.PNA)
        assert(self.config.provider == QEMProvider.Qiskit.PNA)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])
        assert isinstance(self.config.technique_config, PNAConfig)

        time_milestones = {}

        pna_cfg = self.config.technique_config
        rem_cfg = self.config.rem_config
        twirl_cfg = self.config.twirling_config

        time_milestones["start_transpilation"] = time.perf_counter()
        # -- Get transpiled circuit --
        transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, problem)
        time_milestones["end_transpilation"] = time.perf_counter()

        time_milestones["start_twirling"] = time.perf_counter()
        # -- Pauli twirl the executed circuit --
        # Twirling comes first because it fixes the circuits that are actually
        # executed, and the noise model has to describe those.
        twirled = TwirlingTechniqueBase.call_method(
            self.backend_info, twirl_cfg, transpiled_problem.circuit
        )
        circuits = twirled.circuits
        time_milestones["end_twirling"] = time.perf_counter()

        time_milestones["start_noise_model"] = time.perf_counter()
        # -- Build the noise model whose inverse gets propagated --
        model = self._build_noise_model(transpiled_problem.circuit, pna_cfg)
        noise_model_summary = model.summary()
        time_milestones["end_noise_model"] = time.perf_counter()

        time_milestones["start_propagation"] = time.perf_counter()
        # -- Absorb the inverse noise into the observable --
        mitigating_observable = self._generate_mitigating_observable(
            model.to_noisy_circuit(), transpiled_problem.observable, pna_cfg
        )
        measured_observable, truncated_one_norm = self._truncate_observable(
            mitigating_observable, pna_cfg.num_terms_to_measure
        )
        time_milestones["end_propagation"] = time.perf_counter()

        logger.info(f"Mitigating observable has {len(mitigating_observable)} terms, "
                    f"measuring {len(measured_observable)} (truncated 1-norm {truncated_one_norm})")

        # The problem's shots are split evenly across the twirls
        shots_config = dataclasses.replace(
            transpiled_problem.config,
            shots=max(1, transpiled_problem.config.shots // len(circuits)),
        )

        def estimator_executor(
            circuit: QuantumCircuit,
            observable: SparsePauliOp,
            config: ProblemConfig,
            sink: list,
        ) -> float:
            """Execute a circuit and return the expectation value of the observable."""
            updated_problem = GeneratedProblem(
                config=config,
                circuit=circuit,
                observable=observable,
                ideal_bitstring=transpiled_problem.ideal_bitstring,
                ideal_measurement_value=transpiled_problem.ideal_measurement_value,
                extra_params=transpiled_problem.extra_params,
            )

            new_transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, updated_problem)
            options = EstimatorOptions()
            result = REMTechniqueBase.call_method(self.backend_info, rem_cfg, new_transpiled_problem, options)
            sink.append(result)
            return result.measurement_value

        time_milestones["start_executions"] = time.perf_counter()

        # Raw unmitigated value, measured on the same randomizations so that the
        # two values form a paired comparison
        raw_results: list = []
        raw_value = float(np.mean([
            estimator_executor(circuit, transpiled_problem.observable, shots_config, raw_results)
            for circuit in circuits
        ]))

        mitigated_results: list = []
        mitigated_value = float(np.mean([
            estimator_executor(circuit, measured_observable, shots_config, mitigated_results)
            for circuit in circuits
        ]))

        time_milestones["end_executions"] = time.perf_counter()

        logger.info(f"Unmitigated value: {raw_value}")
        logger.info(f"Mitigated value: {mitigated_value}")

        # Standard error of the mean over the twirls
        std_error = float(np.sqrt(np.sum(
            [np.square(result.raw_result.data.stds) for result in mitigated_results]
        ))) / len(mitigated_results)

        # Calculate fidelity value compared to the ideal value
        result_fidelity = fidelity_calculation(
            transpiled_problem.ideal_measurement_value,
            mitigated_value
        )

        # Both passes are submitted to the backend, so both are charged for
        results = raw_results + mitigated_results

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            rem_technique=rem_cfg.technique if rem_cfg.enabled else None,
            rem_config=rem_cfg,
            results=results,
            mitigated_value=mitigated_value,
            raw_value=raw_value,
            std_error=std_error,
            mitigated_fidelity=result_fidelity,
            num_circuits_executed=len(results),
            total_shots=len(results) * shots_config.shots,
            metadata={
                "technique": "pna",
                "provider": "open",
                "noise_model": "pauli_lindblad",
                "noise_model_source": noise_model_summary["source"],
                "noise_model_summary": noise_model_summary,
                "num_boxed_layers": (
                    sum(1 for i in twirled.boxed_circuit.data if i.name == "box")
                    if twirled.boxed_circuit is not None else None
                ),
                "observable_terms": len(transpiled_problem.observable),
                "mitigating_observable_terms": len(mitigating_observable),
                "measured_terms": len(measured_observable),
                "measured_one_norm": float(np.abs(measured_observable.coeffs).sum()),
                "truncated_one_norm": truncated_one_norm,
                "num_randomizations": len(circuits),
                "shots_per_randomization": shots_config.shots,
                "num_raw_circuits": len(raw_results),
                "num_mitigated_circuits": len(mitigated_results),
                "twirling": twirled.metadata,
                "time_milestones": time_milestones,
                "rem": rem_cfg.enabled,
            },
        )

    def _build_noise_model(
        self,
        circuit: QuantumCircuit,
        pna_cfg: PNAConfig,
    ) -> PauliLindbladNoiseModel:
        """
        Build the sparse Pauli-Lindblad model whose inverse is absorbed into the
        observable.

        The model travels to qiskit-addon-pna as ``PauliLindbladError``
        instructions embedded after each layer of a rebuilt circuit, which is
        the form the addon reads when its circuit is not boxed.

        Twirling leaves the circuit's unitary and its entangling layers alone,
        so the same layering describes the twirled randomizations. The addon
        also accepts a model keyed by samplomatic's ``InjectNoise`` box refs;
        that is not used here because those annotations are how samplomatic
        *injects* noise into the circuits it samples.

        Args:
            circuit: Circuit transpiled to the backend's native gates
            pna_cfg: PNA parameters, whose ``noise_model_source`` picks the rates

        Returns:
            The noise model, ready for :meth:`to_noisy_circuit`.
        """
        return build_pauli_lindblad_model(
            self.backend_info,
            circuit,
            source=pna_cfg.noise_model_source,
        )

    def _generate_mitigating_observable(
        self,
        noisy_circuit: QuantumCircuit,
        observable: SparsePauliOp,
        pna_cfg: PNAConfig,
    ) -> SparsePauliOp:
        """
        Propagate the inverse of the noise model into the observable.

        Args:
            noisy_circuit: Circuit with PauliLindbladError instructions after each layer
            observable: Observable laid out on the transpiled circuit
            pna_cfg: PNA parameters passed to qiskit-addon-pna

        Returns:
            The noise-mitigating observable
        """
        # qiskit-addon-pna only accepts real coefficients
        coeffs = np.asarray(observable.coeffs)
        if not np.allclose(coeffs.imag, 0.0):
            raise ValueError("PNA needs an observable with real coefficients.")
        observable = SparsePauliOp(observable.paulis, coeffs.real)

        max_obs_terms = pna_cfg.max_obs_terms
        if max_obs_terms < len(observable):
            logger.warning(f"max_obs_terms={max_obs_terms} is smaller than the observable "
                           f"({len(observable)} terms), raising it.")
            max_obs_terms = len(observable)

        return generate_noise_mitigating_observable(
            noisy_circuit,
            observable,
            max_err_terms=pna_cfg.max_err_terms,
            max_obs_terms=max_obs_terms,
            search_step=pna_cfg.search_step,
            num_processes=pna_cfg.num_processes,
            print_progress=pna_cfg.print_progress,
            atol=pna_cfg.atol,
            batch_size=pna_cfg.batch_size,
            mp_start_method=pna_cfg.mp_start_method,
        )

    def _truncate_observable(
        self,
        observable: SparsePauliOp,
        num_terms: int | None,
    ) -> tuple[SparsePauliOp, float]:
        """
        Keep the largest-magnitude terms of the observable.

        Args:
            observable: Observable to truncate
            num_terms: Number of terms to keep, None keeps all of them

        Returns:
            ``(truncated_observable, truncated_one_norm)`` where the second value
            is the 1-norm of the dropped coefficients.
        """
        if num_terms is None or len(observable) <= num_terms:
            return observable, 0.0

        order = np.argsort(np.abs(observable.coeffs))[::-1]
        kept, dropped = order[:num_terms], order[num_terms:]
        return observable[kept], float(np.abs(observable.coeffs[dropped]).sum())
