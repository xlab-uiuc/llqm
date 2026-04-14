"""
Abstract base for backend providers.

A backend provider is responsible for:
  1. Constructing and returning a Qiskit Backend object
  2. Exposing the noise model (if any) for techniques that need it
  3. Providing metadata (coupling map, basis gates, etc.)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from qiskit.providers import BackendV2
    from qiskit_aer.noise import NoiseModel

from qem_profiler.src.utils.config import BackendConfig, BackendType, QEMTechnique, QEMProvider


@dataclass
class BackendInfo:
    """Metadata bundle returned alongside the backend object."""
    backend: Any                       # BackendV2 or BackendV1
    kind: BackendType
    name: str
    num_qubits: int
    is_noisy: bool
    noise_model: Any | None = None     # NoiseModel when available
    coupling_map: Any | None = None
    basis_gates: list[str] = field(default_factory=list)
    supported_qem_techniques: dict[QEMTechnique, list[QEMProvider]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class BackendProvider(ABC):
    """Interface every backend family must implement."""

    def __init__(self, config: BackendConfig) -> None:
        self.config = config

    @abstractmethod
    def get_backend(self) -> BackendInfo:
        """Return a ready-to-use backend plus its metadata."""
        ...