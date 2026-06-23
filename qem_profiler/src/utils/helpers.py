"""
Miscellaneous helper utilities shared across the profiler.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_weighted_avg_error": self.circuit_weighted_avg_error,
            "expected_success_probability": self.expected_success_probability,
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
            logger.warning("Fidelity value is highly inaccurate, setting to 0.0, value: %f", fidelity)
            result = 0.0
    
    return result
 