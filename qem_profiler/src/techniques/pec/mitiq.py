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
import math
import time
from typing import List, Any, Callable, Sequence
import numpy as np

from qiskit.circuit import QuantumCircuit
from qiskit_ibm_runtime import EstimatorOptions

from qem_profiler.src.utils.helpers import fidelity_calculation
from qem_profiler.src.workloads.base import GeneratedProblem
from qem_profiler.src.backends.base import ExecutionResult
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


#class DummyExecutor(Executor):
#
#    def __init__(
#        self,
#        executor: Callable[[QPROGRAM | Sequence[QPROGRAM]], Any],
#        max_batch_size: int = 75,
#        profile_executor: Callable[[int], None] | None = None,
#        num_samples: int = 0,
#    ) -> None:
#        
#        # Just pass the arguments to the parent
#
#        super().__init__(executor, max_batch_size)
#
#        self.profile_executor = profile_executor
#        self.num_samples = num_samples
#
#    def evaluate(
#        self,
#        circuits: QPROGRAM | list[QPROGRAM],
#        observable: Observable | None = None,
#        force_run_all: bool = True,
#        **kwargs: Any,
#    ) -> list[float]:
#        # Run the real executor for each circuit
#
#        print(f"Executing batch of {len(circuits)} circuits with DummyExecutor...")
#
#        res = super().evaluate(circuits, observable, force_run_all, **kwargs)
#
#        # Start the profiler
#
#        if self.profile_executor:
#
#            print("Starting profiler...")
#            self.profile_executor(self.num_samples)
#
#        return res


class PEC_Mitiq(QEMTechniqueBase):
    """PEC via Mitiq (works with local backends / simulators).
    (or real backend).

    Requires a noise model to learn the quasi-probability representations.
    """

    _SKIP_OPS = {"barrier", "measure", "reset", "delay", "snapshot"}

    def run(
        self,
        problem: GeneratedProblem,
    ) -> MitigatedResult:

        assert(self.config.technique == QEMTechnique.PEC)
        assert(self.config.provider == QEMProvider.Mitiq.PEC)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])
        assert isinstance(self.config.technique_config, PECConfig)

        time_milestones = {}

        pec_cfg = self.config.technique_config

        # Derived from the representations once sampling starts (see _derive_num_samples)
        num_samples: int | None = None

        time_milestones["start_transpilation_representations"] = time.perf_counter()
        # -- Get transpiled circuit --
        transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, problem)

        # -- Learn quasi-probability representations --
        noise_model_summary = None
        if pec_cfg.noise_model == "pauli_lindblad":
            representations, noise_model_summary = self._build_pl_representations(
                transpiled_problem.circuit, source=pec_cfg.noise_model_source
            )
        elif pec_cfg.noise_model == "local_depolarizing":
            representations = self._build_representations(transpiled_problem.circuit)
        else:
            raise ValueError(
                f"Unknown PEC noise model {pec_cfg.noise_model!r}, expected "
                "'local_depolarizing' or 'pauli_lindblad'."
            )

        time_milestones["end_transpilation_representations"] = time.perf_counter()

        results = []

        def estimator_executor(qc: QPROGRAM) -> float:
            assert isinstance(qc, QuantumCircuit), "Current executor only supports QuantumCircuit"
            if len(results) == 1:
                time_milestones["end_circuit_sampling"] = time.perf_counter()
                time_milestones["start_executions"] = time.perf_counter()

            result = self._execute_circuit(transpiled_problem, qc)
            results.append(result)
            
            logger.info(f"Ran Sample number {len(results)-1}")
            
            # None while the unmitigated baseline runs, before the count is derived
            expected_samples = num_samples
            if expected_samples is not None and len(results) == expected_samples+1:
                time_milestones["end_executions"] = time.perf_counter()
                time_milestones["start_estimation"] = time.perf_counter()

            return result.measurement_value

        unmitigated_value = estimator_executor(transpiled_problem.circuit)
        logger.info(f"Unmitigated value: {unmitigated_value}")

        time_milestones["start_circuit_sampling"] = time.perf_counter()

        num_samples, gamma, required_num_samples = self._derive_num_samples(
            transpiled_problem.circuit,
            representations,
            precision=pec_cfg.precision,
            max_num_samples=pec_cfg.max_num_samples,
        )
        logger.info(f"Running PEC with {num_samples} samples")

        pec_data = pec.execute_with_pec(
            circuit=transpiled_problem.circuit,
            executor=estimator_executor,
            representations=representations,
            num_samples=num_samples,
            random_state=42,
            full_output=True
        )

        time_milestones["end_estimation"] = time.perf_counter()

        # All classical operations are done, stop the profiler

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
                "gamma": gamma,
                "precision": pec_cfg.precision,
                "required_num_samples": required_num_samples,
                "max_num_samples": pec_cfg.max_num_samples,
                "num_samples_capped": required_num_samples > pec_cfg.max_num_samples,
                "time_milestones": time_milestones,
                "noise_model": pec_cfg.noise_model,
                "noise_model_summary": noise_model_summary,
            },
        )

    def _execute_circuit(
        self,
        transpiled_problem: GeneratedProblem,
        circuit: QuantumCircuit,
    ) -> ExecutionResult:
        """Run one (sampled) circuit with the problem's observable, under the configured REM."""
        updated_problem = GeneratedProblem(
            config=transpiled_problem.config,
            circuit=circuit,
            observable=transpiled_problem.observable,
            ideal_bitstring=transpiled_problem.ideal_bitstring,
            ideal_measurement_value=transpiled_problem.ideal_measurement_value,
            extra_params=transpiled_problem.extra_params,
        )

        new_transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, updated_problem)
        options = EstimatorOptions()
        return REMTechniqueBase.call_method(self.backend_info,
                                            self.config.rem_config,
                                            new_transpiled_problem,
                                            options)

    @staticmethod
    def _derive_num_samples(
        circuit: QuantumCircuit,
        representations: Sequence,
        precision: float,
        max_num_samples: int,
    ) -> tuple[int, float, float]:
        """
        Derive the PEC sample count the way Mitiq's ``construct_circuits`` does,
        ``(one_norm / precision)**2``, and cap it at ``max_num_samples``.

        The one-norm (gamma) is the product of the per-gate norms of the
        representations, which Mitiq only exposes through a one-sample draw.
        The rule assumes an observable bounded by 1 (Temme et al., 2017).

        Args:
            circuit: Circuit the representations were built for
            representations: Quasi-probability representations of its operations
            precision: Target precision, in (0, 1]
            max_num_samples: Upper bound on the returned sample count

        Returns:
            ``(num_samples, gamma, required_num_samples)``, where the required
            count is uncapped and kept as a float since gamma grows exponentially
            with gate count and can overflow to inf.
        """
        _, _, gamma = pec.sample_circuit(circuit, representations, num_samples=1)
        num_samples, required_num_samples = PEC_Mitiq._num_samples_for_gamma(
            gamma, precision, max_num_samples
        )
        return num_samples, gamma, required_num_samples

    @staticmethod
    def _num_samples_for_gamma(
        gamma: float,
        precision: float,
        max_num_samples: int,
    ) -> tuple[int, float]:
        """
        Mitiq's sample-count rule, ``(gamma / precision)**2``, capped at ``max_num_samples``.

        Returns:
            ``(num_samples, required_num_samples)``, with the required count uncapped.
        """
        if not (0 < precision <= 1):
            raise ValueError(f"PEC precision must be in (0, 1], got {precision}.")
        if max_num_samples < 1:
            raise ValueError(f"max_num_samples must be at least 1, got {max_num_samples}.")

        required_num_samples = (gamma / precision) ** 2

        if math.isfinite(required_num_samples) and required_num_samples <= max_num_samples:
            num_samples = max(1, int(required_num_samples))
        else:
            num_samples = max_num_samples
            logger.warning(
                "PEC needs %.3g samples for precision %g (gamma=%.4g); capping at "
                "max_num_samples=%d, so the expected precision is only ~%.3g.",
                required_num_samples, precision, gamma, max_num_samples,
                gamma / math.sqrt(max_num_samples),
            )

        logger.info(f"PEC gamma={gamma:.4g}, required samples={required_num_samples:.3g}")
        return num_samples, required_num_samples

    def _build_pl_representations(
        self,
        transpiled_circuit: QuantumCircuit,
        source: str = "auto",
        fallback_1q_error: float = 1e-4,
        fallback_2q_error: float = 1e-2,
    ) -> tuple[List, dict]:
        """
        Build PEC representations from a sparse Pauli-Lindblad noise model.

        This is the model of arXiv:2201.09866 and the one PNA consumes, so a PEC
        run and a PNA run can be profiled against the *same* noise model rather
        than against two different approximations of the device.

        The circuit is split into layers (hard cycles); each layer carries a PL
        channel whose generators are the weight-1 Paulis on its support plus the
        weight-2 Paulis on its 2q gate edges.  Each layer generator is then
        attributed to a single gate, and that gate's sub-model is inverted
        exactly (Walsh-Hadamard transform of its Pauli fidelities) to give the
        quasi-probability representation Mitiq samples from.

        Compared with :meth:`_build_representations`, the difference is what the
        rates mean: one uniform depolarizing rate per gate there, versus up to 15
        independent rates per edge here.  With ``source="calibration"`` the rates
        are still synthesized from reported gate errors and so carry no
        correlated-noise information; ``source="learned"`` runs the IBM noise
        learner and is the real protocol.

        Args:
            transpiled_circuit: Circuit transpiled to the backend's native gates
            source: "calibration", "learned", or "auto"
            fallback_1q_error: Default error for 1-qubit gates without calibration
            fallback_2q_error: Default error for 2-qubit gates without calibration

        Returns:
            ``(representations, summary)`` where summary describes the model and
            is worth keeping in the result metadata.
        """
        from qem_profiler.src.utils.noise import build_pauli_lindblad_model

        model = build_pauli_lindblad_model(
            self.backend_info,
            transpiled_circuit,
            source=source,
            fallback_1q_error=fallback_1q_error,
            fallback_2q_error=fallback_2q_error,
        )
        summary = model.summary()
        logger.info(
            "PEC noise model: %d layers, %d generators, gamma=%.4g (source=%s)",
            summary["num_layers"], summary["num_generators"],
            summary["gamma"], summary["source"],
        )
        if summary["dropped_rate"] > 0:
            logger.warning(
                "%.3g of the model's rate mass is not gate-local and was dropped "
                "from the PEC representations; PNA can still use the full model.",
                summary["dropped_rate"],
            )

        representations = model.to_mitiq_representations()
        logger.info("Total representations: %d", len(representations))
        return representations, summary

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