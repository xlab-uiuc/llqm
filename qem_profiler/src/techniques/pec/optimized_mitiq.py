"""
Probabilistic Error Cancellation (PEC) via Mitiq, pipelined into independent tasks.

PEC's estimator is the mean of i.i.d. terms ``gamma * sign_i * <O>_i``, one per
sampled circuit, and gamma is fixed by the noise model before any sampling.  So
each circuit can be sampled and executed on its own, and only the final
estimation has to wait for all of them.

This variant builds on Mitiq's low-level API (``sample_circuit`` and
``combine_results``) instead of ``execute_with_pec``:

  1. A pilot sample (task 0) yields gamma, which fixes the sample count.
  2. The remaining circuits are sampled on a pool of sampling workers, each
     task with its own random stream.  Sampling is pure Python and holds the
     GIL, so the default pool uses spawned processes; threads are kept as an
     option.  The pool starts up during the pilot, inside the sampling window.
  3. Each sampled circuit is handed to a pool of execution threads as soon as
     it exists, so sampling and QPU execution overlap.  With
     ``PECConfig.pipelined`` off (used for profiled runs), executions start only
     after every sample is drawn and the sampling workers have exited, so the
     two phases are disjoint and resource samples can be attributed to one phase.
  4. Estimation joins on all execution tasks.

Tasks never write shared state: each returns an immutable record with its own
timings, and the phase milestones are derived from those records after the join
(the sampling window opens at pool start-up instead of at its first task).
Timings taken in worker processes are comparable with the parent's because
``time.perf_counter`` reads the system-wide monotonic clock on Linux.
"""

import logging
import math
import multiprocessing
import os
import pickle
import tempfile
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    as_completed,
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from qiskit.circuit import QuantumCircuit

from qem_profiler.src.utils.helpers import fidelity_calculation
from qem_profiler.src.workloads.base import GeneratedProblem
from qem_profiler.src.backends.base import ExecutionResult
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.techniques.base import MitigatedResult
from qem_profiler.src.techniques.pec.mitiq import PEC_Mitiq
from qem_profiler.src.utils.config import QEMProvider, QEMTechnique, PECConfig

from mitiq import pec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SampledCircuit:
    """Output of one sampling task."""
    index: int
    circuit: QuantumCircuit
    sign: int
    norm: float
    sampling_start: float
    sampling_end: float


@dataclass(frozen=True)
class _ExecutedCircuit:
    """Output of one execution task."""
    sample: _SampledCircuit
    result: ExecutionResult
    execution_start: float
    execution_end: float


# -- Process-pool sampling workers --
# Each spawned worker loads the circuit and representations once, in the pool
# initializer, and keeps them in these globals; tasks then only carry an index and a seed.
_worker_circuit: QuantumCircuit | None = None
_worker_representations: Sequence | None = None


def _init_sampling_worker(payload_path: str) -> None:
    """Pool initializer: load the circuit and representations in the worker."""
    global _worker_circuit, _worker_representations
    with open(payload_path, "rb") as payload_file:
        _worker_circuit, _worker_representations = pickle.load(payload_file)


def _sample_in_worker(index: int, seed: np.random.SeedSequence) -> _SampledCircuit:
    """Sampling task run inside a worker process."""
    assert _worker_circuit is not None and _worker_representations is not None, \
        "Sampling worker was not initialised"
    return PEC_MitiqOptimized._sample_task(index, _worker_circuit, _worker_representations, seed)


def _warm_up_worker() -> None:
    """No-op task: makes the pool spawn and initialise a worker ahead of the real tasks."""


class _SamplingPool:
    """Sampling workers behind one interface: threads, or spawned processes."""

    def __init__(
        self,
        backend: str,
        num_workers: int,
        circuit: QuantumCircuit,
        representations: Sequence,
    ) -> None:
        self._circuit = circuit
        self._representations = representations
        self._payload_path: str | None = None

        if backend == "thread":
            self._pool: Executor = ThreadPoolExecutor(
                max_workers=num_workers, thread_name_prefix="pec-sampling"
            )
        elif backend == "process":
            # The payload goes through a file, not initargs: spawn streams initargs down a
            # pipe that the child drains only while importing what it needs to unpickle
            # them, which blocks the parent for about one worker start-up per spawn
            with tempfile.NamedTemporaryFile(
                prefix="pec-sampling-", suffix=".pkl", delete=False
            ) as payload_file:
                pickle.dump((circuit, representations), payload_file)
            self._payload_path = payload_file.name

            try:
                # Spawn, not fork: execution threads are already running when workers start,
                # and forking a multi-threaded process can deadlock the child
                self._pool = ProcessPoolExecutor(
                    max_workers=num_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_sampling_worker,
                    initargs=(self._payload_path,),
                )
                # Workers are spawned on demand, one per submit that finds none idle,
                # so one no-op per worker starts them all now
                for _ in range(num_workers):
                    self._pool.submit(_warm_up_worker)
            except BaseException:
                os.unlink(self._payload_path)
                raise
        else:
            raise ValueError(
                f"Unknown PEC sampling backend {backend!r}, expected 'process' or 'thread'."
            )
        self._backend = backend

    def submit(self, index: int, seed: np.random.SeedSequence) -> Future[_SampledCircuit]:
        """Queue one sampling task."""
        if self._backend == "process":
            return self._pool.submit(_sample_in_worker, index, seed)
        return self._pool.submit(
            PEC_MitiqOptimized._sample_task, index, self._circuit, self._representations, seed
        )

    def shutdown(self, wait: bool) -> None:
        """Stop the workers; with ``wait``, also drop queued tasks and remove the payload."""
        self._pool.shutdown(wait=wait, cancel_futures=wait)
        if wait and self._payload_path is not None:
            # Every worker has exited, so none can still need the file
            os.unlink(self._payload_path)
            self._payload_path = None


class PEC_MitiqOptimized(PEC_Mitiq):
    """PEC via Mitiq with independent, overlapping sampling and execution tasks.

    Same noise models, sample-count rule and estimator as :class:`PEC_Mitiq`;
    only the scheduling differs.
    """

    # Same base seed as PEC_Mitiq; per-task streams are spawned from it
    _BASE_SEED = 42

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

        # Independent random stream per task. spawn() is deterministic in call order,
        # so the pilot always gets child 0 and the remaining tasks children 1..N-1.
        seed_sequence = np.random.SeedSequence(self._BASE_SEED)

        # Unmitigated baseline, run before the pipeline as in PEC_Mitiq so it stays
        # outside the sampling and execution windows
        unmitigated_value = self._execute_circuit(
            transpiled_problem, transpiled_problem.circuit
        ).measurement_value
        logger.info(f"Unmitigated value: {unmitigated_value}")

        # The sampling window opens here, not at the first task: worker start-up (spawn,
        # imports, loading the payload) is a cost of parallel sampling, and it runs
        # concurrently with the pilot sample below
        sampling_pool_setup_start = time.perf_counter()
        sampling_pool = _SamplingPool(
            pec_cfg.sampling_backend,
            pec_cfg.num_sampling_workers,
            transpiled_problem.circuit,
            representations,
        )
        sampling_pool_setup = time.perf_counter() - sampling_pool_setup_start
        execution_pool = ThreadPoolExecutor(
            max_workers=pec_cfg.num_execution_workers, thread_name_prefix="pec-execution"
        )
        # Set when the sampling workers have exited, in barrier (non-pipelined) mode only
        sampling_barrier: float | None = None
        try:
            # -- Pilot sample: gives gamma, hence the sample count, and is kept as sample 0 --
            pilot = self._sample_task(
                0, transpiled_problem.circuit, representations, seed_sequence.spawn(1)[0]
            )
            gamma = pilot.norm
            num_samples, required_num_samples = self._num_samples_for_gamma(
                gamma, pec_cfg.precision, pec_cfg.max_num_samples
            )
            logger.info(
                f"Running {'pipelined' if pec_cfg.pipelined else 'barrier'} PEC with {num_samples} samples"
            )

            # Futures are only created and read on this thread
            sampling_futures = [
                sampling_pool.submit(index, child_seed)
                for index, child_seed in enumerate(seed_sequence.spawn(num_samples - 1), start=1)
            ]
            executed: list[_ExecutedCircuit] = []

            if pec_cfg.pipelined:
                # Waiting on sampling and execution futures together dispatches each circuit
                # as soon as it is sampled, and surfaces a failed task of either kind as soon
                # as it happens.
                pending: set[Future] = {execution_pool.submit(self._execute_task, transpiled_problem, pilot)}
                pending.update(sampling_futures)
                remaining_samples = num_samples - 1
                if remaining_samples == 0:
                    sampling_pool.shutdown(wait=False)

                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        outcome = future.result()  # re-raises a failed task's exception
                        if isinstance(outcome, _SampledCircuit):
                            pending.add(execution_pool.submit(self._execute_task, transpiled_problem, outcome))
                            remaining_samples -= 1
                            if remaining_samples == 0:
                                # Release the sampling workers while executions finish
                                sampling_pool.shutdown(wait=False)
                        else:
                            executed.append(outcome)
            else:
                # Barrier between the phases, so that every profiler interval belongs to one
                # phase: all samples are drawn and the sampling workers have exited before the
                # first execution starts. Parallelism within each phase is kept.
                sampled = [pilot]
                sampled.extend(future.result() for future in as_completed(sampling_futures))
                sampling_pool.shutdown(wait=True)
                sampling_barrier = time.perf_counter()

                execution_futures = [
                    execution_pool.submit(self._execute_task, transpiled_problem, sample)
                    for sample in sampled
                ]
                executed.extend(future.result() for future in as_completed(execution_futures))

            # -- Estimation needs every result --
            executed.sort(key=lambda task: task.sample.index)
        finally:
            # On failure, drop queued tasks; running ones still finish before shutdown returns
            sampling_pool.shutdown(wait=True)
            execution_pool.shutdown(wait=True, cancel_futures=True)

        # -- Phase windows: first task start (pool start-up for sampling) to last task end --
        # When pipelined, sampling and execution windows may overlap, so their durations
        # must not be summed as if they were sequential phases. With the barrier, sampling
        # ends once its workers have exited, so their teardown stays in the sampling window.
        time_milestones["start_circuit_sampling"] = sampling_pool_setup_start
        if sampling_barrier is not None:
            time_milestones["end_circuit_sampling"] = sampling_barrier
        else:
            time_milestones["end_circuit_sampling"] = max(task.sample.sampling_end for task in executed)
        time_milestones["start_executions"] = min(task.execution_start for task in executed)
        time_milestones["end_executions"] = max(task.execution_end for task in executed)

        time_milestones["start_estimation"] = time.perf_counter()

        # Gamma is a property of the representations, so every task must report the same norm
        assert all(
            math.isclose(task.sample.norm, gamma) for task in executed
        ), "Sampling tasks disagree on the representation norm"

        signs = [task.sample.sign for task in executed]
        measured_values = [float(task.result.measurement_value) for task in executed]
        mitigated_value = pec.combine_results(measured_values, gamma, signs)

        # Same error estimate as Mitiq's execute_with_pec
        unbiased_estimators = [gamma * sign * value for sign, value in zip(signs, measured_values)]
        std_error = float(np.std(unbiased_estimators) / np.sqrt(len(unbiased_estimators)))

        time_milestones["end_estimation"] = time.perf_counter()

        sampling_execution_overlap = max(
            0.0,
            min(time_milestones["end_circuit_sampling"], time_milestones["end_executions"])
            - max(time_milestones["start_circuit_sampling"], time_milestones["start_executions"]),
        )

        # Per-task timings, in seconds from start_transpilation_representations
        reference_time = time_milestones["start_transpilation_representations"]
        task_timings = [
            {
                "index": task.sample.index,
                "sampling_start": task.sample.sampling_start - reference_time,
                "sampling_end": task.sample.sampling_end - reference_time,
                "execution_start": task.execution_start - reference_time,
                "execution_end": task.execution_end - reference_time,
            }
            for task in executed
        ]

        # Calculate fidelity value compared to the ideal value
        result_fidelity = fidelity_calculation(
            transpiled_problem.ideal_measurement_value,
            mitigated_value
        )

        results = [task.result for task in executed]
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
                "execution_mode": "pipelined" if pec_cfg.pipelined else "barrier",
                "num_samples": num_samples,
                "gamma": gamma,
                "precision": pec_cfg.precision,
                "required_num_samples": required_num_samples,
                "max_num_samples": pec_cfg.max_num_samples,
                "num_samples_capped": required_num_samples > pec_cfg.max_num_samples,
                "sampling_backend": pec_cfg.sampling_backend,
                "sampling_pool_setup": sampling_pool_setup,
                "num_sampling_workers": pec_cfg.num_sampling_workers,
                "num_execution_workers": pec_cfg.num_execution_workers,
                "sampling_execution_overlap": sampling_execution_overlap,
                "task_timings": task_timings,
                "time_milestones": time_milestones,
                "noise_model": pec_cfg.noise_model,
                "noise_model_summary": noise_model_summary,
            },
        )

    @staticmethod
    def _sample_task(
        index: int,
        circuit: QuantumCircuit,
        representations: Sequence,
        seed: np.random.SeedSequence,
    ) -> _SampledCircuit:
        """Sample one circuit from the quasi-probability representation of ``circuit``."""
        sampling_start = time.perf_counter()

        # Own copy of the circuit and own random stream: nothing mutable is shared.
        # A RandomState is passed explicitly, since Mitiq falls back to the global
        # np.random (shared across threads) for a falsy random_state.
        random_state = np.random.RandomState(np.random.MT19937(seed))
        sampled_circuits, signs, norm = pec.sample_circuit(
            circuit.copy(), representations, random_state=random_state, num_samples=1
        )
        # Mitiq returns the input's circuit type
        assert isinstance(sampled_circuits[0], QuantumCircuit), "Expected a sampled QuantumCircuit"

        return _SampledCircuit(
            index=index,
            circuit=sampled_circuits[0],
            sign=signs[0],
            norm=norm,
            sampling_start=sampling_start,
            sampling_end=time.perf_counter(),
        )

    def _execute_task(
        self,
        transpiled_problem: GeneratedProblem,
        sample: _SampledCircuit,
    ) -> _ExecutedCircuit:
        """Execute one sampled circuit on the backend."""
        execution_start = time.perf_counter()
        result = self._execute_circuit(transpiled_problem, sample.circuit)
        execution_end = time.perf_counter()

        logger.info(f"Ran Sample number {sample.index}")

        return _ExecutedCircuit(
            sample=sample,
            result=result,
            execution_start=execution_start,
            execution_end=execution_end,
        )
