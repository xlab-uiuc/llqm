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
from typing import Any

from qem_profiler.src.backends.base import BackendProvider, BackendInfo
from qem_profiler.src.utils.config import BackendConfig, BackendType

from qiskit_aer.noise import NoiseModel

logger = logging.getLogger(__name__)

# -- Mapping of shorthand names to FakeBackend classes --
# These are the qiskit-ibm-runtime fake backends that ship with the library.
# The mapping is built lazily to avoid import-time failures.
_FAKE_BACKEND_CACHE: dict[str, Any] = {}

def _get_fake_backend_class(name: str):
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

    # Fallback: try direct class import (e.g. FakeFez, FakeManilaV2, FakeHanoiV2)

    raise ValueError(
        f"Could not find FakeBackend for name {name!r}. "
        "Check qiskit-ibm-runtime version or provide a valid fake backend name."
    )


class IBMBackendProvider(BackendProvider):
    """Provision any of the four IBM-related backend kinds."""

    def get_backend(self) -> BackendInfo:
        kind = self.config.kind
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
            kind=BackendType.IBM.REAL_IBM,
            name=name,
            num_qubits=backend.num_qubits,
            is_noisy=True,
            noise_model=None,  # Noise model not directly exposed for real HW
            coupling_map=backend.coupling_map if hasattr(backend, "coupling_map") else None,
            basis_gates=None,
            metadata={},
        )
    
    # -- Fake IBM backend --

    def _fake_ibm(self) -> BackendInfo:
        name = self.config.backend_name or "fake_fez"
        backend = _get_fake_backend_class(name)

        # Extract noise model for techniques that need it
        noise_model = None
        try:
            noise_model = NoiseModel.from_backend(backend)
        except Exception as exc:
            logger.warning("Could not extract noise model from FakeBackend: %s", exc)

        logger.info("Using fake IBM backend: %s (%d qubits)", name, backend.num_qubits)

        return BackendInfo(
            backend=backend,
            kind=BackendType.IBM.FAKE_IBM,
            name=name,
            num_qubits=backend.num_qubits,
            is_noisy=True,
            noise_model=noise_model,
            coupling_map=backend.coupling_map if hasattr(backend, "coupling_map") else None,
            basis_gates=backend.operation_names if hasattr(backend, "operation_names") else None,
            metadata={"fake": True},
        )