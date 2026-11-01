"""
Guards shared by the PNA implementations.

PNA absorbs the inverse of the noise model into the observable, so the operator
it measures carries the overhead PEC pays in samples: the anti-noise channel
scales the observable by ``gamma = exp(2 * sum |lambda|)``, summed over every
generator of every layer. That is exponential in the circuit's total error rate,
and past ``sum |lambda| ~ 354`` it leaves the float64 range altogether.

qiskit-addon-pna accumulates the factor as a plain float and multiplies the
propagated observable by it once the propagation is done, so an overflow turns
every coefficient into ``inf + nan*j``. Nothing notices until the Estimator
coerces the observable and reports a *non-Hermitian* input, because
``np.real_if_close`` cannot drop a NaN imaginary part. The real cause is then
several layers away from the error. These helpers catch it where it happens.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import sys
from collections.abc import Iterator

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from qem_profiler.src.utils.noise import PauliLindbladNoiseModel

logger = logging.getLogger(__name__)

# ``gamma = exp(2 * rate_mass)`` overflows float64 beyond this, and the mitigating
# observable becomes inf/NaN. ~354.0.
MAX_RATE_MASS = 0.5 * math.log(sys.float_info.max)

# Overheads above this are still representable but need ``gamma**2`` shots, so the
# run is reported as unusable rather than left to look like a normal result.
WARN_LOG10_GAMMA = 8.0

# Thread counts the BLAS and OpenMP runtimes read when a process starts
_THREAD_ENV_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@contextlib.contextmanager
def single_threaded_workers() -> Iterator[None]:
    """
    Make processes started inside the block run single-threaded maths.

    qiskit-addon-pna spawns its propagation workers, and a spawned process reads
    these variables once, at start-up. Setting them only for the duration of the
    call keeps each worker on one core without touching the calling process.
    """
    saved = {name: os.environ.get(name) for name in _THREAD_ENV_VARS}
    os.environ.update({name: "1" for name in _THREAD_ENV_VARS})
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def rate_mass(model: PauliLindbladNoiseModel) -> float:
    """``sum |lambda|`` over every generator of the model."""
    return float(sum(abs(rate) for layer in model.layers for rate in layer.rates.values()))


def check_sampling_overhead(model: PauliLindbladNoiseModel) -> dict[str, float]:
    """
    Check that the noise model's inverse is representable before propagating it.

    Args:
        model: The Pauli-Lindblad model whose inverse PNA will absorb

    Returns:
        ``{"rate_mass": ..., "log10_gamma": ...}``, for the result metadata.

    Raises:
        ValueError: The overhead overflows float64, so no mitigating observable
            can be built for this circuit and noise model.
    """
    mass = rate_mass(model)
    log10_gamma = 2.0 * mass / math.log(10.0)
    overhead = {"rate_mass": mass, "log10_gamma": log10_gamma}

    if mass > MAX_RATE_MASS:
        raise ValueError(
            f"PNA's sampling overhead overflows float64: the noise model's total rate "
            f"mass is sum|lambda|={mass:.1f} (limit {MAX_RATE_MASS:.0f}), so "
            f"gamma=exp(2*sum|lambda|) is ~1e{log10_gamma:.0f} against a float64 "
            f"maximum of ~1e308. qiskit-addon-pna would scale the propagated "
            f"observable by inf and hand the Estimator inf/NaN coefficients. "
            f"The circuit carries too much noise for PNA: transpile it onto better "
            f"qubits (optimization_level>=2 picks a layout by calibration, "
            f"optimization_level=0 uses a trivial layout and keeps every redundant "
            f"gate), or shorten it."
        )

    if log10_gamma > WARN_LOG10_GAMMA:
        logger.warning(
            "PNA sampling overhead is gamma~1e%.0f (sum|lambda|=%.1f). The mitigated "
            "estimate needs on the order of gamma**2 shots, so it will be dominated "
            "by shot noise.", log10_gamma, mass,
        )
    else:
        logger.info(
            "PNA sampling overhead: gamma~1e%.1f (sum|lambda|=%.3f)", log10_gamma, mass
        )
    return overhead


def sanitize_mitigating_observable(
    observable: SparsePauliOp,
    *,
    rtol: float = 1e-10,
) -> SparsePauliOp:
    """
    Check the propagated observable is usable and drop its imaginary rounding.

    The mitigating observable is Hermitian by construction, but the propagation
    accumulates it in a complex array, and the Estimator's Hermiticity check
    (``np.real_if_close``) is absolute at ``100*eps ~ 2e-14``. An observable with
    a large 1-norm can therefore fail it on rounding alone, so the imaginary part
    is dropped here when it is negligible *relative* to the coefficients.

    Args:
        observable: Observable returned by ``generate_noise_mitigating_observable``
        rtol: Largest imaginary part, relative to the largest coefficient, that
            still counts as rounding

    Returns:
        The same observable with real coefficients.

    Raises:
        ValueError: The observable is not finite, or is genuinely complex.
    """
    coeffs = np.asarray(observable.coeffs)

    if not np.all(np.isfinite(coeffs)):
        num_bad = int(np.count_nonzero(~np.isfinite(coeffs)))
        raise ValueError(
            f"The mitigating observable has {num_bad} non-finite coefficients out of "
            f"{len(coeffs)}. This is what an overflowed sampling overhead looks like: "
            f"qiskit-addon-pna scales the propagated observable by "
            f"gamma=exp(2*sum|lambda|), and inf*(x+0j) is inf+NaN*j. Check the noise "
            f"model's total rate mass (see check_sampling_overhead)."
        )

    scale = float(np.abs(coeffs.real).max()) if len(coeffs) else 0.0
    max_imag = float(np.abs(coeffs.imag).max()) if len(coeffs) else 0.0
    if max_imag > rtol * max(scale, 1.0):
        raise ValueError(
            f"The mitigating observable is not Hermitian: largest imaginary part "
            f"{max_imag:.3e} against largest coefficient {scale:.3e}."
        )

    if max_imag > 0.0:
        logger.debug("Dropping imaginary rounding of %.3e from the mitigating observable", max_imag)
    return SparsePauliOp(observable.paulis, coeffs.real)
