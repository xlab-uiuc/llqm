"""Converting OpenQASM 2 and 3 programs into LLQM applications.

The version declared in the program selects the parser: Qiskit's
``qasm2`` loader with the legacy ``qelib1.inc`` gate set for OpenQASM 2,
and ``qasm3`` (which needs the optional ``qiskit-qasm3-import`` package)
for OpenQASM 3. The parsed circuit is used as the program unchanged;
measurements, layout, and execution preparation are decided later.
"""

from collections.abc import Sequence
from pathlib import Path
import re
from typing import Any

from llqm.common.types import JSONObject
from llqm.core.application import Application, Constraints, Hints
from llqm.frontends.base import FrontendAdapter

__all__ = ["OpenQASMFrontend"]

# Comments may precede the version statement; the statement itself is required.
_VERSION = re.compile(r"^\s*(?://[^\n]*\n\s*|/\*.*?\*/\s*)*OPENQASM\s+(\d+)(?:\.(\d+))?\s*;", re.DOTALL)


class OpenQASMFrontend(FrontendAdapter):
    """Load OpenQASM source text or a ``.qasm`` file path.

    ``source`` is a ``pathlib.Path`` or a string. A string is treated as
    program text when it contains an ``OPENQASM`` version statement and as a
    file path otherwise. File inputs record their path in metadata and
    default the application name to the file name.
    """

    def convert(self, source: Any, *, name: str | None = None, hints: Hints = Hints(),
                constraints: Constraints = Constraints(), observables: Sequence[Any] = (),
                parameters: dict[str, Any] | None = None,
                metadata: JSONObject | None = None) -> Application:
        """Parse ``source`` and return an Application around the circuit."""
        text, path = self._read(source)
        version = self._version(text)
        circuit = self._parse(text, version)
        metadata = {} if metadata is None else dict(metadata)
        if path is not None:
            metadata.setdefault("source_path", str(path))
            name = name or path.name
        if name is not None:
            circuit.name = name
        return Application(
            program=circuit, source_format=f"openqasm{version}", name=name, hints=hints,
            constraints=constraints, observables=observables, parameters=parameters or {},
            metadata=metadata,
        )

    @staticmethod
    def _read(source: Any) -> tuple[str, Path | None]:
        """Return program text and the file it came from, if any."""
        if isinstance(source, str) and "OPENQASM" in source:
            return source, None
        if not isinstance(source, (str, Path)):
            raise TypeError("source must be OpenQASM text or a file path")
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"OpenQASM file not found: {path}")
        return path.read_text(), path

    @staticmethod
    def _version(text: str) -> int:
        """Return the major version declared by the program."""
        match = _VERSION.match(text)
        if match is None:
            raise ValueError("OpenQASM input must start with an 'OPENQASM <version>;' statement")
        version = int(match.group(1))
        if version not in (2, 3):
            raise ValueError(f"unsupported OpenQASM version: {match.group(1)}")
        return version

    @staticmethod
    def _parse(text: str, version: int):
        """Parse program text with the loader for its version."""
        from qiskit import qasm2, qasm3

        if version == 2:
            try:
                return qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
            except qasm2.QASM2Error as exc:
                raise ValueError(f"OpenQASM 2 import failed: {exc}") from exc
        try:
            return qasm3.loads(text)
        except qasm3.QASM3ImporterError as exc:
            raise ValueError(f"OpenQASM 3 import failed: {exc}") from exc
        except ImportError as exc:
            raise ValueError("OpenQASM 3 input requires the 'qiskit-qasm3-import' package") from exc
