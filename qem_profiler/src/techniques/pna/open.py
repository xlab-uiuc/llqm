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

This is the baseline variant, kept close to the reference PNA workflow: the
propagation runs on a single worker process with single-threaded maths, and
every measurement basis of the (truncated) mitigating observable gets the same
number of shots. ``PNA_OpenOptimized`` (``optimized_pna.py``) parallelises the
propagation and the Estimator jobs and spreads the shots by 1-norm.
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
from qem_profiler.src.backends.base import ExecutionResult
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
from qem_profiler.src.techniques.pna.common import (
    check_sampling_overhead,
    sanitize_mitigating_observable,
    single_threaded_workers,
)
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import QEMProvider, QEMTechnique, PNAConfig, ProblemConfig

logger = logging.getLogger(__name__)

# EstimatorV2's server-side default when neither ``default_shots`` nor
# ``default_precision`` is set. Only a last resort: the run normally prices itself
# off the problem's own shot budget (see ``run``).
DEFAULT_ESTIMATOR_PRECISION = 0.015625


@dataclasses.dataclass
class _ObservableTier:
    """One slice of the measured observable, with the precision it is measured to."""

    observable: SparsePauliOp
    # Precision asked of the Estimator. None means "spend the run's shot budget",
    # i.e. the tier is measured at ``fallback_precision`` without saying so.
    precision: float | None
    one_norm: float
    num_bases: int
    # What the run's shot budget is worth as a precision, used to price a tier that
    # asks for none of its own so the prediction matches what actually executes.
    fallback_precision: float = DEFAULT_ESTIMATOR_PRECISION

    @property
    def effective_precision(self) -> float:
        """The precision this tier is really measured to."""
        return self.precision if self.precision is not None else self.fallback_precision

    @property
    def shots_per_basis(self) -> float:
        """Shots the Estimator spends on each of this tier's measurement bases."""
        return 1.0 / self.effective_precision**2

    def summary(self) -> dict:
        return {
            "terms": len(self.observable),
            "bases": self.num_bases,
            "one_norm": self.one_norm,
            "precision": self.precision,
            "effective_precision": self.effective_precision,
            "predicted_shots": self.num_bases * self.shots_per_basis,
        }


def _count_measurement_bases(observable: SparsePauliOp) -> int:
    """Number of circuits the Estimator runs for this observable.

    The Estimator measures a group of qubit-wise-commuting Paulis in one basis, so
    the group count, not the term count, is what the backend is actually charged for.
    """
    return len(observable.group_commuting(qubit_wise=True))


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
        # The inverse of this model scales the observable by exp(2*sum|lambda|),
        # which is unrepresentable past sum|lambda| ~ 354. Checking here fails
        # before the propagation and before any job reaches the backend.
        overhead = check_sampling_overhead(model)
        time_milestones["end_noise_model"] = time.perf_counter()

        time_milestones["start_propagation"] = time.perf_counter()
        # -- Absorb the inverse noise into the observable --
        mitigating_observable = self._generate_mitigating_observable(
            model.to_noisy_circuit(), transpiled_problem.observable, pna_cfg
        )

        time_milestones["end_propagation"] = time.perf_counter()

        time_milestones["start_truncation"] = time.perf_counter()
        measured_observable, truncated_one_norm = self._truncate_observable(
            mitigating_observable, pna_cfg.num_terms_to_measure
        )
        time_milestones["end_truncation"] = time.perf_counter()

        # A tier that asks for no precision of its own is measured at the problem's
        # shot budget, so that budget, not EstimatorV2's server-side default, is what
        # a uniform pass costs here and what the tier precisions scale from. Pricing
        # the baseline anywhere else would make the reported saving fictional and
        # would leave the raw pass (which runs at ``base_precision``) unmatched to it.
        base_precision = (
            pna_cfg.base_precision
            if pna_cfg.base_precision is not None
            else 1.0 / np.sqrt(transpiled_problem.config.shots)
        )

        time_milestones["start_tiering_and_counting"] = time.perf_counter()
        # -- Decide how many shots each part of the observable deserves --
        tiers = self._partition_observable(measured_observable, pna_cfg, base_precision)

        # Splitting the observable can break a qubit-wise-commuting group across two
        # tiers, so the executed basis count is not the unsplit one. The uniform
        # baseline has to be priced on the unsplit count or the saving is overstated.
        measured_bases = sum(tier.num_bases for tier in tiers)
        unsplit_bases = (
            measured_bases if len(tiers) == 1
            else _count_measurement_bases(measured_observable)
        )
        predicted_shots = sum(tier.num_bases * tier.shots_per_basis for tier in tiers)
        uniform_shots = unsplit_bases / base_precision**2

        time_milestones["end_tiering_and_counting"] = time.perf_counter()

        logger.info(f"Mitigating observable has {len(mitigating_observable)} terms, "
                    f"measuring {len(measured_observable)} (truncated 1-norm {truncated_one_norm}) "
                    f"over {measured_bases} measurement bases")
        if len(tiers) > 1:
            logger.info(
                f"Tiered shot allocation: {[tier.summary() for tier in tiers]} "
                f"({predicted_shots:.0f} shots vs {uniform_shots:.0f} uniform, "
                f"{uniform_shots / max(predicted_shots, 1.0):.2f}x saving)"
            )

        def estimator_executor(
            circuit: QuantumCircuit,
            observable: SparsePauliOp,
            config: ProblemConfig,
            precision: float | None = None,
        ) -> ExecutionResult:
            """Execute a circuit and return the result for the observable."""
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
            if precision is not None:
                options.default_precision = precision
            result = REMTechniqueBase.call_method(self.backend_info, rem_cfg, new_transpiled_problem, options)

            # The Estimator reports its shot count per measurement basis, and it runs
            # one circuit per basis, so neither the circuit count nor the shot count
            # of a job is knowable from the config alone: a tier measured at its own
            # precision spends something else entirely. Record both from what came back.
            bases = _count_measurement_bases(new_transpiled_problem.observable)
            shots_per_basis = result.quantum_usage_data.get("num_shots") or config.shots
            result.metadata["measurement_bases"] = bases
            result.metadata["shots_per_basis"] = int(shots_per_basis)
            result.metadata["shots_executed"] = int(shots_per_basis) * bases
            self._record_execution(result)

            return result

        # One job per randomization for the raw value, then one per randomization and
        # tier for the mitigated value. Every job is independent of the others.
        raw_jobs = [
            # ``pna_cfg.base_precision``, not the resolved ``base_precision``: when the
            # config names no precision the pass falls through to the shot budget, which
            # is the same measurement ``base_precision`` was resolved from. Passing the
            # resolved value instead would only re-derive the same budget, with rounding.
            (lambda circuit=circuit: estimator_executor(
                circuit, transpiled_problem.observable, transpiled_problem.config,
                pna_cfg.base_precision,
            ))
            for circuit in circuits
        ]
        mitigated_jobs = [
            (lambda circuit=circuit, tier=tier: estimator_executor(
                circuit, tier.observable, transpiled_problem.config, tier.precision,
            ))
            for circuit in circuits
            for tier in tiers
        ]

        self._before_execution(transpiled_problem)
        time_milestones["start_executions"] = time.perf_counter()

        job_results = [job() for job in raw_jobs + mitigated_jobs]

        time_milestones["end_executions"] = time.perf_counter()

        raw_results = job_results[:len(raw_jobs)]
        mitigated_results = job_results[len(raw_jobs):]

        # Raw unmitigated value, measured on the same randomizations so that the
        # two values form a paired comparison
        raw_value = float(np.mean([result.measurement_value for result in raw_results]))

        # The tiers partition the observable, so the expectation value of the whole is
        # the sum of the parts; only the shots behind each part differ
        num_tiers = len(tiers)
        mitigated_value = float(np.mean([
            sum(result.measurement_value for result in mitigated_results[start:start + num_tiers])
            for start in range(0, len(mitigated_results), num_tiers)
        ]))

        logger.info(f"Unmitigated value: {raw_value}")
        logger.info(f"Mitigated value: {mitigated_value}")

        # Standard error of the mean over the twirls. Each twirl contributes one job
        # per tier and the tiers are summed, so every job's variance adds, but the mean
        # is taken over the twirls alone.
        std_error = float(np.sqrt(np.sum(
            [np.square(result.raw_result.data.stds) for result in mitigated_results]
        ))) / len(circuits)

        # Calculate fidelity value compared to the ideal value
        result_fidelity = fidelity_calculation(
            transpiled_problem.ideal_measurement_value,
            mitigated_value
        )

        # Resource totals describe mitigation only; raw jobs are diagnostics.
        results = mitigated_results

        def executed(jobs: list, key: str) -> int:
            return int(sum(job.metadata.get(key, 0) for job in jobs))

        executed_circuits = executed(results, "measurement_bases")
        executed_shots = executed(results, "shots_executed")
        mitigated_shots = executed(mitigated_results, "shots_executed")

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
            # One circuit per measurement basis per job, not one per job
            num_circuits_executed=executed_circuits,
            total_shots=executed_shots,
            metadata={
                "technique": "pna",
                "provider": "open",
                "noise_model": "pauli_lindblad",
                "noise_model_source": noise_model_summary["source"],
                "noise_model_summary": noise_model_summary,
                "sampling_overhead": overhead,
                "num_boxed_layers": (
                    sum(1 for i in twirled.boxed_circuit.data if i.name == "box")
                    if twirled.boxed_circuit is not None else None
                ),
                "observable_terms": len(transpiled_problem.observable),
                "mitigating_observable_terms": len(mitigating_observable),
                "measured_terms": len(measured_observable),
                "measured_one_norm": float(np.abs(measured_observable.coeffs).sum()),
                "truncated_one_norm": truncated_one_norm,
                # Bases, not terms, are what the backend is charged for
                "measured_bases": measured_bases,
                "unsplit_bases": unsplit_bases,
                "num_terms_to_measure": pna_cfg.num_terms_to_measure,
                "precision_tiers": [tier.summary() for tier in tiers],
                "base_precision": base_precision,
                # Shots one randomization of the mitigated pass is predicted to cost,
                # against what a single uniform-precision pass would have cost
                "predicted_shots_per_randomization": predicted_shots,
                "predicted_shots_uniform": uniform_shots,
                "predicted_shot_saving": uniform_shots / max(predicted_shots, 1.0),
                # What the backend actually charged, to check the prediction against
                "executed_shots_total": executed_shots,
                "executed_shots_raw": executed(raw_results, "shots_executed"),
                "executed_shots_mitigated": mitigated_shots,
                "executed_shots_per_randomization": mitigated_shots / len(circuits),
                "executed_circuits_total": executed_circuits,
                "num_randomizations": len(circuits),
                "shots_per_randomization": transpiled_problem.config.shots,
                "num_raw_jobs": len(raw_results),
                "num_mitigated_jobs": len(mitigated_results),
                "twirling": twirled.metadata,
                "variant": "basic",
                "propagation_processes": 1,
                "propagation_batch_size": 1,
                "num_execution_workers": 1,
                "time_milestones": time_milestones,
                "rem": rem_cfg.enabled,
            },
        )

    def _before_execution(self, problem: GeneratedProblem) -> None:
        """Optional experiment admission hook, before any measurement jobs are submitted.

        Raising here discards prepared classical artifacts without spending shots.
        This is a client-side submission boundary, not a device execution hook.
        """

    def _record_execution(self, result: ExecutionResult) -> None:
        """Optional experiment journal hook for completed jobs, including raw jobs."""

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

        # One worker process with single-threaded maths, applying one generator at a
        # time, as the reference workflow does
        if pna_cfg.num_processes != 1 or pna_cfg.batch_size != 1:
            logger.warning(
                "PNA_Open propagates on one process with batch_size=1, as the reference "
                "workflow does; num_processes and batch_size are ignored (use PNA_OpenOptimized)."
            )
        with single_threaded_workers():
            mitigating_observable = generate_noise_mitigating_observable(
                noisy_circuit,
                observable,
                max_err_terms=pna_cfg.max_err_terms,
                max_obs_terms=max_obs_terms,
                search_step=pna_cfg.search_step,
                num_processes=1,
                print_progress=pna_cfg.print_progress,
                atol=pna_cfg.atol,
                batch_size=1,
                mp_start_method=pna_cfg.mp_start_method,
            )

        # The Estimator rejects any imaginary part above an absolute 100*eps, which
        # the propagation's rounding can exceed on its own once the 1-norm is large.
        return sanitize_mitigating_observable(mitigating_observable)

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

    def _partition_observable(
        self,
        observable: SparsePauliOp,
        pna_cfg: PNAConfig,
        base_precision: float,
    ) -> list[_ObservableTier]:
        """
        Measure the whole observable as one tier, every basis with the same shots.

        This is what the reference PNA workflow does. ``PNA_OpenOptimized``
        (``optimized_pna.py``) instead splits the observable by 1-norm and gives each
        part its own precision.

        Args:
            observable: The (already truncated) observable that will be measured
            pna_cfg: PNA parameters; only ``base_precision`` is used here
            base_precision: The precision a uniform pass measures to, resolved by the
                caller from the run's shot budget

        Returns:
            A single tier carrying the whole observable.
        """
        if pna_cfg.precision_tier_fractions:
            logger.warning(
                "PNA_Open measures every basis with the same shots, as the reference "
                "workflow does; precision_tier_fractions is ignored (use PNA_OpenOptimized)."
            )
        return [_ObservableTier(
            observable=observable,
            precision=pna_cfg.base_precision,
            one_norm=float(np.abs(observable.coeffs).sum()),
            num_bases=_count_measurement_bases(observable),
            fallback_precision=base_precision,
        )]
