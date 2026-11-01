"""
Zero-Noise Extrapolation (ZNE) via Mitiq, with independent execution tasks.

Each noise scale factor is folded and executed on its own: the folded circuit
for one scale factor never depends on another, and only the extrapolation
needs all of the expectation values.  So:

  1. The unmitigated baseline runs first, outside the phase windows.
  2. The scale factors are folded one after another on the calling thread.
     Only global folding is used: it scales both the two-qubit gate count and
     the circuit duration by the nominal scale factor, which is what the
     extrapolation assumes, while local folding stretches the duration further
     (and, once routing adds SWAPs, under-scales the gate count).
  3. Each folded circuit is handed to a pool of execution threads as soon as it
     exists, so folding and execution overlap.  With ``ZNEConfig.pipelined``
     off (used for profiled runs), executions start only after every circuit is
     folded, so the two phases are disjoint and resource samples can be
     attributed to one phase.
  4. Extrapolation joins on all execution tasks.

Folding is not parallelised.  It is pure Python, so threads serialize on the
GIL, and all scale factors together fold in a few seconds, about what spawned
workers take to start.  Executions mostly wait on the QPU, during which the GIL
is released, so they do run concurrently on threads.

Tasks never write shared state: each returns an immutable record with its own
timings, and the phase milestones are derived from those records after the join.
"""

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from qiskit.circuit import QuantumCircuit
from qiskit_ibm_runtime import EstimatorOptions

from qem_profiler.src.backends.base import ExecutionResult
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.helpers import fidelity_calculation
from qem_profiler.src.workloads.base import GeneratedProblem
from qem_profiler.src.techniques.base import REMTechniqueBase, MitigatedResult
from qem_profiler.src.techniques.zne.mitiq import ZNE_Mitiq
from qem_profiler.src.utils.config import QEMProvider, QEMTechnique, ZNEConfig

from mitiq.zne.scaling import fold_global
from mitiq.zne.inference import (
    LinearFactory,
    PolyFactory,
    ExpFactory,
    RichardsonFactory,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _FoldedCircuit:
    """Output of one folding step."""
    index: int
    scale_factor: float
    circuit: QuantumCircuit
    folding_start: float
    folding_end: float


@dataclass(frozen=True)
class _ExecutedCircuit:
    """Output of one execution task."""
    folded: _FoldedCircuit
    result: ExecutionResult
    execution_start: float
    execution_end: float


class ZNE_MitiqOptimized(ZNE_Mitiq):
    """ZNE via Mitiq with global folding and concurrent execution tasks.

    Same scale factors, extrapolators and value selection as :class:`ZNE_Mitiq`;
    only the folding method (global only) and the scheduling differ.
    """

    def run(
        self,
        problem: GeneratedProblem,
    ) -> MitigatedResult:

        assert(self.config.technique == QEMTechnique.ZNE)
        assert(self.config.provider == QEMProvider.Mitiq.ZNE)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])
        assert isinstance(self.config.technique_config, ZNEConfig)

        time_milestones = {}

        zne_cfg = self.config.technique_config

        scale_factors = zne_cfg.scale_factors if zne_cfg.scale_factors else [1.0, 3.0, 5.0]
        extrapolator_names = zne_cfg.extrapolator if zne_cfg.extrapolator else ["linear"]

        ignored_folding_methods = [name for name in (zne_cfg.folding_method or []) if name != "global"]
        if ignored_folding_methods:
            logger.warning(
                "Optimized ZNE only uses global folding; ignoring %s.", ignored_folding_methods
            )

        # Select extrapolation factories (same as ZNE_Mitiq)
        factory_map = {
            "linear": LinearFactory(scale_factors=scale_factors),
            "polynomial": PolyFactory(scale_factors=scale_factors, order=2),
            "exponential": ExpFactory(scale_factors=scale_factors),
            "richardson": RichardsonFactory(scale_factors=scale_factors),
        }
        factories = {}
        for name in extrapolator_names:
            factory = factory_map.get(name)
            if factory is None:
                logger.warning("Unknown extrapolator %r; skipping.", name)
            else:
                factories[name] = factory
        if not factories:
            logger.warning("No valid extrapolators; defaulting to linear.")
            factories = {"linear": LinearFactory(scale_factors=scale_factors)}

        # Raw unmitigated value, run before the pipeline as in ZNE_Mitiq so it stays
        # outside the folding and execution windows
        raw_value = self._execute_circuit(problem, problem.circuit).measurement_value

        # No more threads than scale factors: there is one execution per scale factor
        num_execution_workers = min(zne_cfg.num_execution_workers, len(scale_factors))
        execution_pool = ThreadPoolExecutor(
            max_workers=num_execution_workers, thread_name_prefix="zne-execution"
        )
        try:
            # Futures are only created and read on this thread
            folded: list[_FoldedCircuit] = []
            execution_futures: list[Future[_ExecutedCircuit]] = []
            for index, scale_factor in enumerate(scale_factors):
                circuit = self._fold_task(index, problem.circuit, scale_factor)
                folded.append(circuit)
                if zne_cfg.pipelined:
                    # Execute each circuit as soon as it is folded
                    execution_futures.append(execution_pool.submit(self._execute_task, problem, circuit))

            if not zne_cfg.pipelined:
                # Barrier between the phases, so that every profiler interval belongs to one
                # phase: all circuits are folded before the first execution starts
                execution_futures = [
                    execution_pool.submit(self._execute_task, problem, circuit)
                    for circuit in folded
                ]

            # re-raises a failed task's exception as soon as it completes
            executed = [future.result() for future in as_completed(execution_futures)]

            # -- Extrapolation needs every result, in scale-factor order --
            executed.sort(key=lambda task: task.folded.index)
        finally:
            # On failure, drop queued tasks; running ones still finish before shutdown returns
            execution_pool.shutdown(wait=True, cancel_futures=True)

        # -- Phase windows: first task start to last task end --
        # When pipelined, folding and execution windows may overlap, so their durations
        # must not be summed as if they were sequential phases.
        time_milestones["start_folding"] = min(circuit.folding_start for circuit in folded)
        time_milestones["end_folding"] = max(circuit.folding_end for circuit in folded)
        time_milestones["start_executions"] = min(task.execution_start for task in executed)
        time_milestones["end_executions"] = max(task.execution_end for task in executed)

        time_milestones["start_extrapolation"] = time.perf_counter()

        expectation_values = [float(task.result.measurement_value) for task in executed]

        extrapolated_values = {}
        for name, factory in factories.items():
            try:
                if isinstance(factory, PolyFactory):
                    extrapolated_values[name] = factory.extrapolate(scale_factors, expectation_values, 2)  # type: ignore
                else:
                    extrapolated_values[name] = factory.extrapolate(scale_factors, expectation_values)
            except Exception as e:
                logger.error("Error occurred while extrapolating with %s: %s", factory.__class__.__name__, e)

        time_milestones["end_extrapolation"] = time.perf_counter()

        if not extrapolated_values:
            raise RuntimeError("Every ZNE extrapolation failed.")

        # Same selection as ZNE_Mitiq: the value closest to one, the ideal value of
        # the mirror circuits
        best_value = min(extrapolated_values.values(), key=lambda value: abs(value - 1))

        folding_execution_overlap = max(
            0.0,
            min(time_milestones["end_folding"], time_milestones["end_executions"])
            - max(time_milestones["start_folding"], time_milestones["start_executions"]),
        )

        # Per-task timings, in seconds from start_folding
        reference_time = time_milestones["start_folding"]
        task_timings = [
            {
                "index": task.folded.index,
                "scale_factor": task.folded.scale_factor,
                "folding_start": task.folded.folding_start - reference_time,
                "folding_end": task.folded.folding_end - reference_time,
                "execution_start": task.execution_start - reference_time,
                "execution_end": task.execution_end - reference_time,
            }
            for task in executed
        ]

        ## Calculate the fidelity of the measurement value compared to the ideal value
        result_fidelity = fidelity_calculation(
            problem.ideal_measurement_value,
            best_value
        )

        results = [task.result for task in executed]
        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=results,
            mitigated_value=best_value,
            raw_value=raw_value,
            std_error=None, #TODO check how to calculate this
            mitigated_fidelity=result_fidelity,
            num_circuits_executed=len(results),
            total_shots=problem.config.shots * len(results),
            metadata={
                "technique": "zne",
                "provider": "mitiq",
                "execution_mode": "pipelined" if zne_cfg.pipelined else "barrier",
                "scale_factors": scale_factors,
                "extrapolator": list(factories),
                "folding_method": ["global"],
                "expectation_values": expectation_values,
                "extrapolated_values": extrapolated_values,
                "num_execution_workers": num_execution_workers,
                "folding_execution_overlap": folding_execution_overlap,
                "task_timings": task_timings,
                "time_milestones": time_milestones,
            },
        )

    @staticmethod
    def _fold_task(
        index: int,
        circuit: QuantumCircuit,
        scale_factor: float,
    ) -> _FoldedCircuit:
        """Globally fold ``circuit`` to one noise scale factor."""
        folding_start = time.perf_counter()

        # Mitiq folds a converted copy, so the input circuit is never mutated
        folded_circuit = fold_global(circuit, scale_factor)
        # Mitiq returns the input's circuit type
        assert isinstance(folded_circuit, QuantumCircuit), "Expected a folded QuantumCircuit"

        return _FoldedCircuit(
            index=index,
            scale_factor=scale_factor,
            circuit=folded_circuit,
            folding_start=folding_start,
            folding_end=time.perf_counter(),
        )

    def _execute_task(
        self,
        problem: GeneratedProblem,
        folded: _FoldedCircuit,
    ) -> _ExecutedCircuit:
        """Execute one folded circuit on the backend."""
        execution_start = time.perf_counter()
        result = self._execute_circuit(problem, folded.circuit)
        execution_end = time.perf_counter()

        logger.info(f"Ran scale factor {folded.scale_factor}")

        return _ExecutedCircuit(
            folded=folded,
            result=result,
            execution_start=execution_start,
            execution_end=execution_end,
        )

    def _execute_circuit(self, problem: GeneratedProblem, qc: QuantumCircuit) -> ExecutionResult:
        """Transpile and execute one circuit, as ZNE_Mitiq's executor does."""
        updated_problem = GeneratedProblem(
            config=problem.config,
            circuit=qc,
            observable=problem.observable,
            ideal_bitstring=problem.ideal_bitstring,
            ideal_measurement_value=problem.ideal_measurement_value,
            extra_params=problem.extra_params,
        )

        transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, updated_problem)
        options = EstimatorOptions()
        return REMTechniqueBase.call_method(self.backend_info, self.config.rem_config, transpiled_problem, options)
