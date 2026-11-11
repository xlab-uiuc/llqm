"""
Miscellaneous helper utilities shared across the profiler.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

from qem_profiler.src.backends.base import ExecutionResult
from qem_profiler.src.techniques.base import ConsolidatedExecutionResult, MitigatedResult

logger = logging.getLogger(__name__)


@dataclass
class LayoutErrorMetrics:
    """Two complementary scores describing how error-prone a circuit's mapping
    onto a specific hardware layout is.

    Both are derived from the device calibration data for exactly the physical
    qubits / couplings / readouts that the (already transpiled) circuit touches.

    Attributes:
        circuit_weighted_avg_error:
            The mean per-operation error, where each hardware resource's error
            rate is implicitly weighted by how many times the circuit uses it.
            A resource used 50 times contributes 50x as much as one used once.
            Lower is better. Range: [0, 1].
        expected_success_probability:
            ESP = prod_i (1 - e_i) over every operation i (gates + measurements)
            mapped to the hardware. The probability the entire circuit runs with
            no error. Higher is better. Range: [0, 1].
        log_expected_success_probability:
            ``log(ESP)``, accumulated directly so it stays finite on wide
            circuits whose ESP underflows to 0.0. Higher is better.
            Range: (-inf, 0].
        num_operations:
            Number of operations that contributed to the metrics.
        num_skipped:
            Number of operations skipped (no calibration data available, e.g.
            barriers, delays, or gates without an error entry in the target).
    """
    circuit_weighted_avg_error: float
    expected_success_probability: float
    num_operations: int
    num_skipped: int
    log_expected_success_probability: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_weighted_avg_error": self.circuit_weighted_avg_error,
            "expected_success_probability": self.expected_success_probability,
            "log_expected_success_probability": self.log_expected_success_probability,
            "num_operations": self.num_operations,
            "num_skipped": self.num_skipped,
        }


# Operations that carry no physical error and should never count toward the
# metrics (they are bookkeeping / scheduling instructions, not real gates).
_NON_PHYSICAL_OPS = frozenset({"barrier", "delay", "snapshot", "id"})


def _resolve_target(backend_or_target: Any) -> Any:
    """Accept either a BackendV2 (with a ``.target``) or a Target directly."""
    target = getattr(backend_or_target, "target", None)
    if target is not None:
        return target
    return backend_or_target


def _physical_qargs(circuit: Any, instruction: Any) -> tuple[int, ...]:
    """Return the physical qubit indices an instruction acts on.

    For a transpiled circuit the bit index in the circuit register corresponds
    to the physical qubit on the device, so ``find_bit(...).index`` gives the
    physical qubit used for calibration lookups.
    """
    return tuple(circuit.find_bit(q).index for q in instruction.qubits)


def compute_layout_error_metrics(backend_or_target: Any, circuit: Any) -> LayoutErrorMetrics:
    """Score a transpiled circuit's hardware layout using the backend calibration.

    Walks every operation in the (already transpiled / physically mapped)
    ``circuit``, looks up the calibrated error rate of the exact physical qubit
    or coupling it runs on, and combines them two different ways:

      1. **Circuit-Weighted Average** (pragmatic): the average error across all
         operations. Because each use of a resource is counted once, a noisy
         qubit that is rarely used barely moves the score, while a qubit used in
         many gates dominates it.

      2. **Expected Success Probability / ESP** (standard): the product of the
         per-operation success probabilities ``(1 - e_i)``, i.e. the probability
         the whole circuit executes without a single error.

    Measurement errors are included automatically, since ``measure`` is just
    another instruction with a calibrated error in ``backend.target``.

    Calibration data is read via the IBM QPU information API:
    ``backend.target[op_name][qubit_tuple].error``
    (see https://quantum.cloud.ibm.com/docs/en/guides/qpu-information).

    Args:
        backend_or_target: A ``BackendV2`` (its ``.target`` is used) or a
            ``Target`` object holding the current calibration data.
        circuit: The transpiled circuit whose layout is being scored. Its qubit
            indices must be physical (true for any circuit produced by a preset
            pass manager bound to the backend).

    Returns:
        LayoutErrorMetrics with both scores plus counts of operations used /
        skipped.
    """
    target = _resolve_target(backend_or_target)

    total_error = 0.0
    log_success = 0.0  # accumulate log(1 - e) to keep ESP numerically stable
    num_operations = 0
    num_skipped = 0

    for instruction in circuit.data:
        op = instruction.operation
        name = op.name

        if name in _NON_PHYSICAL_OPS:
            num_skipped += 1
            continue

        error = _lookup_error(target, name, circuit, instruction)
        if error is None:
            logger.debug("No calibration error for op %r on layout; skipping.", name)
            num_skipped += 1
            continue

        # Clamp into a sane range; a reported error of exactly 1.0 would send
        # ESP to 0 and the log to -inf, so cap just below 1.
        error = min(max(error, 0.0), 1.0 - 1e-12)

        total_error += error
        log_success += math.log1p(-error)
        num_operations += 1

    if num_operations == 0:
        logger.warning(
            "No operations with calibration data found; layout metrics are undefined."
        )
        return LayoutErrorMetrics(
            circuit_weighted_avg_error=0.0,
            expected_success_probability=1.0,
            num_operations=0,
            num_skipped=num_skipped,
        )

    return LayoutErrorMetrics(
        circuit_weighted_avg_error=total_error / num_operations,
        expected_success_probability=math.exp(log_success),
        num_operations=num_operations,
        num_skipped=num_skipped,
        log_expected_success_probability=log_success,
    )


def _lookup_error(target: Any, name: str, circuit: Any, instruction: Any) -> float | None:
    """Return the calibrated error for an instruction, or None if unavailable."""
    try:
        qargs = _physical_qargs(circuit, instruction)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not resolve physical qubits for %r: %s", name, exc)
        return None

    try:
        props_by_qargs = target[name]
    except (KeyError, TypeError):
        return None

    props = None
    if hasattr(props_by_qargs, "get"):
        props = props_by_qargs.get(qargs)
    if props is None:
        # Some entries are keyed without qargs (global / variadic instructions).
        props = getattr(props_by_qargs, "get", lambda *_: None)(None)
    if props is None:
        return None

    error = getattr(props, "error", None)
    if error is None:
        return None
    return float(error)


def fidelity_calculation(ideal_measurement_value: float | None, measurement_value: float) -> float:
    result = 0.0
    if ideal_measurement_value is None:
        logger.warning("No ideal measurement value provided for fidelity calculation, fidelity value set to 0.0")
    else:
        diff = abs(ideal_measurement_value - measurement_value) / ideal_measurement_value
        result = 1.0 - diff

        # The value is highly inaccurate
        if result < 0.0:
            logger.warning("Fidelity value is highly inaccurate, setting to 0.0, value: %f", result)
            result = 0.0
    
    return result


def consolidate_execution_results(mitigated_result: MitigatedResult) -> ConsolidatedExecutionResult:
    results = mitigated_result.results
    assert(results), "The results list in the mitigated_results can't be None or empty"
    job_ids = [results[0].job_id]
    raw_results = [results[0].raw_result]
    measurement_values = [results[0].measurement_value]
    backend_data = [results[0].backend_data]
    def _actual_qs(qud: dict) -> float:
        """Return quantum_seconds from an 'actual' usage block.

        IBM's usage ledger can be in status 'pending' (not yet settled) with a
        value of 0 that would under-count the total.  Treat pending entries as
        0 here — _poll_for_complete_usage in the IBM backend already replaces
        pending zeros with a wall-clock fallback before storing, so this guard
        is only a last-resort safety net for pre-existing data.
        """
        actual = qud.get("actual", {})
        if actual.get("status") == "pending":
            logger.warning(
                "Skipping pending usage entry (quantum_seconds=%s) during aggregation; "
                "value may be 0 or unreliable.",
                actual.get("quantum_seconds"),
            )
            return 0.0
        return float(actual.get("quantum_seconds") or 0)

    def _actual_s(qud: dict) -> float:
        actual = qud.get("actual", {})
        if actual.get("status") == "pending":
            return 0.0
        return float(actual.get("seconds") or 0)

    def _bases(result: ExecutionResult) -> int:
        """Measurement bases a job ran, one circuit each.

        Only techniques that measure an observable in slices (PNA's precision
        tiers) record this; 1 is the right answer for a job whose cost is already
        one basis' worth, and the only safe one when nothing recorded it.
        """
        return int(result.metadata.get("measurement_bases", 1))

    def _job_shots(result: ExecutionResult) -> int:
        """Shots a job actually spent.

        ``num_shots`` comes from the Estimator, which counts per measurement basis,
        so a job measuring several bases spends a multiple of what it reports.
        """
        return int(result.quantum_usage_data["num_shots"]) * _bases(result)

    quantum_usage_data = {
        "estimation": results[0].quantum_usage_data["estimation"],
        "actual": {
            **results[0].quantum_usage_data["actual"],
            "quantum_seconds": _actual_qs(results[0].quantum_usage_data),
            "seconds": _actual_s(results[0].quantum_usage_data),
        },
        # Per measurement basis, as IBM reports it; kept as-is so older result
        # files stay comparable. ``shots_executed`` is the total actually spent.
        "num_shots": results[0].quantum_usage_data["num_shots"],
        "measurement_bases": _bases(results[0]),
        "shots_executed": _job_shots(results[0]),
        "metrics": [results[0].quantum_usage_data["metrics"]],
        "metadata": [results[0].quantum_usage_data["metadata"]]
    }
    metadata = {
        "primitive_type": results[0].metadata["primitive_type"],
        "num_qubits": results[0].metadata["num_qubits"],
        "layout_metrics": [results[0].metadata["layout_metrics"]]
    }

    for i in range(1, len(results)):
        job_ids.append(results[i].job_id)
        raw_results.append(results[i].raw_result)
        measurement_values.append(results[i].measurement_value)
        if results[i].backend_data not in backend_data:
            backend_data.append(results[i].backend_data)

        if (quantum_usage_data["estimation"] and
            "quantum_seconds" in quantum_usage_data["estimation"] and
            isinstance(quantum_usage_data["estimation"]["quantum_seconds"], float) and
            "quantum_seconds" in results[i].quantum_usage_data["estimation"] and
            isinstance(results[i].quantum_usage_data["estimation"]["quantum_seconds"], float)):
            quantum_usage_data["estimation"]["quantum_seconds"] += results[i].quantum_usage_data["estimation"]["quantum_seconds"]
        quantum_usage_data["actual"]["quantum_seconds"] += _actual_qs(results[i].quantum_usage_data)
        quantum_usage_data["actual"]["seconds"] += _actual_s(results[i].quantum_usage_data)
        quantum_usage_data["num_shots"] += results[i].quantum_usage_data["num_shots"]
        quantum_usage_data["measurement_bases"] += _bases(results[i])
        quantum_usage_data["shots_executed"] += _job_shots(results[i])
        quantum_usage_data["metrics"].append(results[i].quantum_usage_data["metrics"])
        quantum_usage_data["metadata"].append(results[i].quantum_usage_data["metadata"])

        metadata["layout_metrics"].append(results[i].metadata["layout_metrics"])
    
    return ConsolidatedExecutionResult(
        job_ids=job_ids,
        raw_results=raw_results,
        result_type=results[0].result_type,
        measurement_values=measurement_values,
        backend_data=backend_data,
        quantum_usage_data=quantum_usage_data,
        metadata=metadata
    )


def patch_estimation_in_result_file(
    result_path: str,
    service: Any,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Back-fill ``quantum_usage_data.estimation`` in a saved result JSON.

    IBM writes ``estimated_running_time_seconds`` asynchronously after a job
    completes.  For short/fast jobs it is often absent when the profiler saves
    results.  This utility re-fetches the value from each ``job_id`` stored in
    the result file and patches the ``estimation`` field in-place.

    Parameters
    ----------
    result_path:
        Path to a ``*_result.json`` file produced by the profiler.
    service:
        An authenticated ``QiskitRuntimeService`` instance.
    dry_run:
        If True, return the patched dict without writing it to disk.

    Returns
    -------
    The (possibly updated) result dict.  ``estimation.quantum_seconds`` will be
    the sum over all job IDs when more than one job contributed to the result.
    The key ``estimation.patched_job_ids`` lists which job IDs contributed.

    Usage example
    -------------
    ::

        from qiskit_ibm_runtime import QiskitRuntimeService
        from qem_profiler.src.utils.helpers import patch_estimation_in_result_file

        service = QiskitRuntimeService(token="...")
        patch_estimation_in_result_file("path/to/zne_mitiq_result.json", service)
    """
    import json as _json

    with open(result_path) as fh:
        result = _json.load(fh)

    job_ids = result.get("job_id")
    if job_ids is None:
        logger.warning("patch_estimation: no 'job_id' key in %s — nothing to patch.", result_path)
        return result

    if not isinstance(job_ids, list):
        job_ids = [job_ids]

    total_qs: float = 0.0
    patched_ids: list[str] = []
    failed_ids: list[str] = []

    for jid in job_ids:
        try:
            job = service.job(jid)
            est = job.usage_estimation  # calls job_get() — field settled by now
            qs = est.get("quantum_seconds")
            if qs is not None:
                total_qs += float(qs)
                patched_ids.append(jid)
            else:
                logger.warning(
                    "patch_estimation: job %s still has no estimated_running_time_seconds.", jid
                )
                failed_ids.append(jid)
        except Exception as exc:
            logger.warning("patch_estimation: could not fetch job %s: %s", jid, exc)
            failed_ids.append(jid)

    if not patched_ids:
        logger.warning(
            "patch_estimation: no estimation data obtained from any job_id in %s.", result_path
        )
        return result

    result.setdefault("quantum_usage_data", {})["estimation"] = {
        "quantum_seconds": total_qs,
        "patched_job_ids": patched_ids,
        **({"failed_job_ids": failed_ids} if failed_ids else {}),
    }
    logger.info(
        "patch_estimation: %s → estimation.quantum_seconds=%.3fs from %d job(s)%s",
        result_path,
        total_qs,
        len(patched_ids),
        f" ({len(failed_ids)} failed)" if failed_ids else "",
    )

    if not dry_run:
        with open(result_path, "w") as fh:
            _json.dump(result, fh, indent=2)

    return result


def load_api_key(api_file: str, name: str | None = None) -> str:
    """
    Fetch an IBM Quantum API key from api_file, which lists the keys under
    "_all_keys" as {"name": ..., "apikey": ...} entries.  name selects one of
    them; without a name, the file's top-level "apikey" is used if it has one.
    """
    import json as _json

    with open(api_file, "r") as fh:
        data = _json.load(fh)

    if name is None:
        if "apikey" not in data:
            raise ValueError(f"{api_file} has no default \"apikey\"; pass the name of one of its keys")
        return data["apikey"]

    entries = data.get("_all_keys", [])
    for entry in entries:
        if entry.get("name") == name:
            return entry["apikey"]
    names = ", ".join(entry.get("name", "?") for entry in entries)
    raise ValueError(f"No API key named {name!r} in {api_file} (names: {names})")
