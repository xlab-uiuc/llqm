"""
IBM backend provider.

Handles all four backend kinds:
  - REAL_IBM       → live IBM Quantum hardware via QiskitRuntimeService
  - FAKE_IBM       → qiskit-ibm-runtime FakeBackend (local noisy simulator)
  - AER_FROM_NOISE → AerSimulator seeded with a real device's noise model
  - IDEAL          → noiseless AerSimulator
"""

from __future__ import annotations

import os
import logging
import copy
import time
from typing import Any

from qiskit_ibm_runtime.fake_provider.local_service import LocalRuntimeJob

from qem_profiler.src.backends.base import BackendProvider, BackendInfo, ExecutionResult
from qem_profiler.src.utils.config import BackendType, QEMTechnique, QEMProvider, ResultType
from qem_profiler.src.utils.helpers import compute_layout_error_metrics, fidelity_calculation
from qem_profiler.src.workloads.base import GeneratedProblem

from qiskit_aer.noise import NoiseModel
from qiskit_aer import AerSimulator
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorOptions, SamplerV2 as Sampler
from qiskit_ibm_runtime import EstimatorV2 as Estimator

logger = logging.getLogger(__name__)

# -- Mapping of shorthand names to FakeBackend classes --
# These are the qiskit-ibm-runtime fake backends that ship with the library.
# The mapping is built lazily to avoid import-time failures.
_FAKE_BACKEND_CACHE: dict[str, Any] = {}

def _get_fake_backend_class(name: str) -> Any:
    """Lazily import and return a FakeBackend class by name."""
    if name in _FAKE_BACKEND_CACHE:
        return _FAKE_BACKEND_CACHE[name]

    # qiskit-ibm-runtime ≥ 0.20 ships fake backends under this path
    try:
        from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
        provider = FakeProviderForBackendV2()
        for be in provider.backends():
            _FAKE_BACKEND_CACHE[be.name] = be
        if name in _FAKE_BACKEND_CACHE:
            return _FAKE_BACKEND_CACHE[name]
    except (ImportError, Exception):
        pass

    # Fallback: just return FakeFez (already known)
    from qiskit_ibm_runtime.fake_provider import FakeFez
    logger.warning("Could not find fake backend %r; defaulting to FakeFez. Available fake backends: %s", name, list(_FAKE_BACKEND_CACHE.keys()))
    return FakeFez()


_USAGE_POLL_INTERVAL_S = 5    # seconds between retries
_USAGE_POLL_MAX_S = 120       # give up after this many seconds


def _poll_for_complete_usage(job: Any, poll_interval: float = _USAGE_POLL_INTERVAL_S, timeout: float = _USAGE_POLL_MAX_S) -> dict[str, Any]:
    """Return ``job.metrics()`` with a best-effort resolved usage block.

    IBM's usage ledger is populated asynchronously after a job finishes.
    ``job_metadata()`` may initially return ``usage.status = "pending"`` with
    ``quantum_seconds = 0``.  This helper polls until status becomes
    ``"complete"`` or until *timeout* seconds elapse.

    Fallback hierarchy when usage is still pending after *timeout*:
      1. ``bss.seconds`` — the IBM billing/scheduling-system field in the same
         metrics response.  It tracks QPU time independently of the usage ledger
         and is almost always settled immediately.  This is the best proxy.
      2. ``timestamps.finished - timestamps.running`` — wall-clock time the job
         was in the RUNNING state.  This includes any intra-job queue overhead
         but is always present and non-zero.

    A WARNING is logged whenever the fallback is used so the caller can
    distinguish confirmed billed values from estimates.
    """
    deadline = time.monotonic() + timeout
    metrics = job.metrics()

    while metrics.get("usage", {}).get("status") == "pending":
        if time.monotonic() >= deadline:
            break
        logger.debug(
            "Job %s usage still pending; retrying in %gs …",
            job.job_id(), poll_interval,
        )
        time.sleep(poll_interval)
        metrics = job.metrics()

    usage = metrics.get("usage", {})
    if usage.get("status") == "pending":
        # Usage ledger not yet settled — use bss.seconds first, then wall-clock.
        bss_seconds = (metrics.get("bss") or {}).get("seconds")
        if bss_seconds is not None:
            fallback = float(bss_seconds)
            fallback_source = "bss.seconds"
        else:
            ts = metrics.get("timestamps", {})
            running = ts.get("running")
            finished = ts.get("finished")
            if running and finished:
                from datetime import datetime, timezone
                fmt = "%Y-%m-%dT%H:%M:%S.%fZ"
                try:
                    fallback = (
                        datetime.strptime(finished, fmt).replace(tzinfo=timezone.utc)
                        - datetime.strptime(running, fmt).replace(tzinfo=timezone.utc)
                    ).total_seconds()
                except ValueError:
                    fallback = 0.0
            else:
                fallback = 0.0
            fallback_source = "wall-clock (timestamps.finished - timestamps.running)"

        logger.warning(
            "Job %s usage status is still 'pending' after %gs; "
            "falling back to %s=%.2fs as quantum_seconds. "
            "The actual billed value may differ.",
            job.job_id(), timeout, fallback_source, fallback,
        )
        usage["quantum_seconds"] = fallback
        usage["seconds"] = fallback
        metrics["usage"] = usage

    return metrics


class IBMBackendProvider(BackendProvider):
    """Provision any of the four IBM-related backend kinds."""

    def get_backend(self) -> BackendInfo:
        kind = self.config.backend_type
        dispatch = {
            BackendType.IBM.REAL_IBM: self._real_ibm,
            BackendType.IBM.FAKE_IBM: self._fake_ibm,
            BackendType.IBM.AER_FROM_NOISE: self._aer_from_noise,
            BackendType.IBM.IDEAL: self._ideal,
        }
        builder = dispatch.get(kind)
        if builder is None:
            raise ValueError(f"IBMBackendProvider does not handle type = {kind}")
        return builder()
    
    # TODO May remove sampler not needed right now!
    # Leaving as a comment for now!
    #@staticmethod
    #def execute_sampler(backend_info: BackendInfo, problem: GeneratedProblem) -> ExecutionResult:
    #    """Execute the given problem on the provided backend and return standardized results."""
    #    
    #    circuit = problem.circuit
    #    
    #    # TODO add a qubit-picking functionality depending on the strategy mentioned in backend config

    #    pm = generate_preset_pass_manager(
    #        backend=backend_info.backend,
    #        optimization_level=backend_info.config.optimization_level,
    #    )

    #    exec_circuit = pm.run(circuit)

    #    # Score how error-prone the chosen hardware layout is, using the
    #    # backend's current calibration data.
    #    layout_metrics = None
    #    if backend_info.source_backend is not None:
    #        layout_metrics = compute_layout_error_metrics(backend_info.source_backend, exec_circuit)
    #        logger.info(
    #            "Layout error metrics for %s: circuit-weighted avg error=%.4g, ESP=%.4g "
    #            "(%d ops scored, %d skipped)",
    #            backend_info.name,
    #            layout_metrics.circuit_weighted_avg_error,
    #            layout_metrics.expected_success_probability,
    #            layout_metrics.num_operations,
    #            layout_metrics.num_skipped,
    #        )

    #    options = problem.extra_params.get("sampler_options")
    #    if options:
    #        sampler = Sampler(mode=backend_info.backend, options=options)
    #    else:
    #        sampler = Sampler(backend_info.backend)

    #    job = sampler.run([exec_circuit], shots=problem.config.shots)

    #    counts = job.result()[0].data.meas.get_counts()

    #    result_string = problem.ideal_bitstring
    #    if counts.get(result_string) is None:
    #        expectation_value = 0.
    #    else:
    #        expectation_value = counts.get(result_string) / problem.config.shots
    #    
    #    return ExecutionResult(
    #        raw_result = job.result()[0],
    #        result_type = ResultType.BITSTRINGS,
    #        expectation_value = expectation_value,
    #        metadata={
    #            "primitive_type": "sampler",
    #            "num_qubits": exec_circuit.num_qubits,
    #            "layout_metrics": layout_metrics,
    #        }
    #    )

    @staticmethod
    def transpiler(backend_info: BackendInfo, problem: GeneratedProblem) -> GeneratedProblem:
        """Transpile the given problem on the provided backend and return the transpiled problem."""

        circuit = problem.circuit

        # TODO add a qubit-picking functionality depending on the strategy mentioned in backend config

        pm = generate_preset_pass_manager(
            backend=backend_info.backend,
            optimization_level=backend_info.config.optimization_level,
        )

        exec_circuit = pm.run(circuit)
        exec_observable = problem.observable.apply_layout(exec_circuit.layout)

        transpiled_problem = GeneratedProblem(
            config=problem.config,
            circuit=exec_circuit,
            observable=exec_observable,
            ideal_bitstring=problem.ideal_bitstring,
            ideal_measurement_value=problem.ideal_measurement_value,
            extra_params=problem.extra_params,
        )

        return transpiled_problem


    @staticmethod
    def execute_estimator(backend_info: BackendInfo, problem: GeneratedProblem, options: EstimatorOptions) -> ExecutionResult:
        """Execute the given problem on the provided backend and return measured observable results."""
        
        logging.info(f"Estimator options: {options}")
        if options:
            estimator = Estimator(mode=backend_info.backend, options=options)
        else:
            estimator = Estimator(mode=backend_info.backend)

        job = estimator.run([(problem.circuit, problem.observable)])

        ## Get the measurement value from the job result
        # Cache the primitive result once — subsequent accesses below reuse this local.
        primitive_result = job.result()[0]
        measurement_value = primitive_result.data.evs

        ## Collecting Backend calibration data on the time of run
        # Score how error-prone the chosen hardware layout is, using the
        # backend's current calibration data.
        layout_metrics = None
        if backend_info.source_backend is not None:
            layout_metrics = compute_layout_error_metrics(backend_info.source_backend, problem.circuit)
            logger.info(
                "Layout error metrics for %s: circuit-weighted avg error=%.4g, ESP=%.4g "
                "(%d ops scored, %d skipped)",
                backend_info.name,
                layout_metrics.circuit_weighted_avg_error,
                layout_metrics.expected_success_probability,
                layout_metrics.num_operations,
                layout_metrics.num_skipped,
            )

        backend_data = {
            "name": backend_info.name,
            "backend_properties": backend_info.source_backend.properties().to_dict(),
            "layout_metrics": layout_metrics.to_dict() if layout_metrics else None,
        }

        # Collecting the usage statistics:
        # IBM's usage pipeline is asynchronous: job_metadata() may return
        # status="pending" with quantum_seconds=0 for recently completed jobs.
        # We poll briefly (up to _USAGE_POLL_MAX_S for status="complete" before
        # giving up and falling back to bss.seconds / wall-clock time.
        metrics = _poll_for_complete_usage(job)
        # usage_estimation reads estimated_running_time_seconds from job_get().
        # IBM writes this field asynchronously *after* the job reaches DONE, so it
        # is frequently absent for fast/short jobs fetched immediately after result().
        # We store None here and rely on patch_estimation_in_result_file() (in
        # qem_profiler.src.utils.helpers) to back-fill the value from each job_id
        # once IBM has settled the field (usually minutes later).  The job_id is
        # always saved in the result JSON so the patch is lossless and idempotent.
        estimation = None if isinstance(job, LocalRuntimeJob) else job.usage_estimation
        metadata = primitive_result.metadata
        quantum_usage_data = {
            "estimation": estimation,
            "actual": metrics["usage"],
            "num_shots": metadata["shots"],
            "metrics": metrics,
            "metadata": metadata
        }

        ## Calculate the fidelity of the measurement value compared to the ideal value
        fidelity = fidelity_calculation(
            problem.ideal_measurement_value,
            measurement_value
        )

        return ExecutionResult(
            job_id=job.job_id(),
            raw_result=primitive_result,
            result_type=ResultType.OBSERVABLE,
            measurement_value=measurement_value,
            fidelity=fidelity,
            backend_data=backend_data,
            quantum_usage_data=quantum_usage_data,
            metadata={
                "primitive_type": "estimator",
                "num_qubits": problem.circuit.num_qubits,
                "layout_metrics": layout_metrics,
            }
        )

    
    # -- Real IBM backend --

    def _real_ibm(self) -> BackendInfo:
        from qiskit_ibm_runtime import QiskitRuntimeService

        token = self.config.apikey or os.environ.get("IBM_APIKEY")
        if not token:
            raise EnvironmentError(
                "IBM_APIKEY must be set (env var or config) for real backend."
            )

        service = QiskitRuntimeService(
            token=token,
        )

        name = self.config.backend_name
        if name:
            backend = service.backend(name, use_fractional_gates=self.config.use_fractional_gates)
        else:
            # Pick the least-busy backend with enough qubits
            # TODO: Add min_num_qubits filtering based on problem config
            backend = service.least_busy(operational=True, simulator=False)
            name = backend.name

        logger.info("Using real IBM backend: %s (%d qubits)", name, backend.num_qubits)

        return BackendInfo(
            backend=backend,
            source_backend=backend,
            service=service,
            kind=BackendType.IBM.REAL_IBM,
            config=self.config,
            name=name,
            num_qubits=backend.num_qubits,
            is_noisy=True,
            noise_model=None,  # Noise model not directly exposed for real HW
            coupling_map=backend.coupling_map if hasattr(backend, "coupling_map") else None,
            basis_gates=[],
            supported_qem_techniques={QEMTechnique.ZNE: [QEMProvider.Mitiq.ZNE, QEMProvider.Qiskit.ZNE],
                                      QEMTechnique.PEC: [QEMProvider.Mitiq.PEC, QEMProvider.Qiskit.PEC],
                                      QEMTechnique.PNA: [QEMProvider.Qiskit.PNA],
                                      QEMTechnique.SQD: [QEMProvider.Qiskit.SQD],},
            metadata={},
        )
    
    def _noise_model_from_backend(self, backend) -> NoiseModel:
        """Build a device noise model with only the channels enabled in the config."""
        return NoiseModel.from_backend(
            backend,
            gate_error=self.config.depolarizing_error,
            readout_error=self.config.readout_error,
            thermal_relaxation=self.config.thermal_relaxation,
        )

    # -- Fake IBM backend --

    def _fake_ibm(self) -> BackendInfo:
        name = self.config.backend_name or "fake_fez"
        backend = _get_fake_backend_class(name)

        # Extract noise model for techniques that need it
        noise_model = None
        try:
            noise_model = self._noise_model_from_backend(backend)
        except Exception as exc:
            logger.warning("Could not extract noise model from FakeBackend: %s", exc)

        logger.info("Using fake IBM backend: %s (%d qubits)", name, backend.num_qubits)

        return BackendInfo(
            backend=backend,
            source_backend=None,
            service=None,
            kind=BackendType.IBM.FAKE_IBM,
            config=self.config,
            name=name,
            num_qubits=backend.num_qubits,
            is_noisy=True,
            noise_model=noise_model,
            coupling_map=backend.coupling_map if hasattr(backend, "coupling_map") else None,
            basis_gates=backend.operation_names if hasattr(backend, "operation_names") else [],
            supported_qem_techniques={QEMTechnique.ZNE: [QEMProvider.Mitiq.ZNE],
                                      QEMTechnique.PEC: [QEMProvider.Mitiq.PEC],
                                      QEMTechnique.PNA: [QEMProvider.Qiskit.PNA]},
            metadata={"fake": True},
        )
    
    # -- Aer from noise model --

    def _aer_from_noise(self) -> BackendInfo:
        """Build an AerSimulator using the noise profile of a real device.

        This fetches the noise model from QiskitRuntimeService and applies it
        to a local AerSimulator, giving a noisy simulation without needing
        queue time on real hardware.
        """
        name = self.config.backend_name
        if not name:
            raise ValueError(
                "backend_name is required for AER_FROM_NOISE (the real device "
                "whose noise model to clone)."
            )

        # Get the real backend's properties to build the noise model
        service = None
        token = self.config.apikey or os.environ.get("IBM_APIKEY")
        if not token:
            # Try using a FakeBackend as the noise source instead
            logger.warning(
                "No IBM API key set; using FakeBackend %s as noise source.", name
            )
            source_backend = _get_fake_backend_class(name)
        else:
            from qiskit_ibm_runtime import QiskitRuntimeService
            service = QiskitRuntimeService(
                token=token,
            )
            source_backend = service.backend(name, use_fractional_gates=self.config.use_fractional_gates)

        noise_model = self._noise_model_from_backend(source_backend)
        coupling_map = (
            source_backend.coupling_map
            if hasattr(source_backend, "coupling_map")
            else None
        )
        basis_gates = noise_model.basis_gates

        backend = AerSimulator(noise_model=noise_model)

        logger.info(
            "Using AerSimulator with noise model from %s (%d qubits)",
            name, backend.num_qubits,
        )

        return BackendInfo(
            backend=backend,
            source_backend=source_backend,
            service=service,
            kind=BackendType.IBM.AER_FROM_NOISE,
            config=self.config,
            name=f"aer_noise_{name}",
            num_qubits=backend.num_qubits,
            is_noisy=True,
            noise_model=noise_model,
            coupling_map=coupling_map,
            basis_gates=basis_gates,
            supported_qem_techniques={QEMTechnique.ZNE: [QEMProvider.Mitiq.ZNE],
                                      QEMTechnique.PEC: [QEMProvider.Mitiq.PEC],
                                      QEMTechnique.PNA: [QEMProvider.Qiskit.PNA],
                                      QEMTechnique.SQD: [QEMProvider.Qiskit.SQD]},
            metadata={"noise_source": name},
        )
    
    # -- Ideal Aer backend --

    def _ideal(self) -> BackendInfo:
        from qiskit_aer import AerSimulator

        backend = AerSimulator()

        logger.info("Using ideal AerSimulator")

        return BackendInfo(
            backend=backend,
            source_backend=None,
            service=None,
            kind=BackendType.IBM.IDEAL,
            config=self.config,
            name=f"aer_ideal",
            num_qubits=backend.num_qubits,
            is_noisy=False,
            noise_model=None,
            coupling_map=None,
            basis_gates=[],
            supported_qem_techniques={},
            metadata={},
        )