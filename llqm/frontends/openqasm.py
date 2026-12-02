"""Converting OpenQASM 2 and 3 programs into LLQM applications.

The version declared in the program selects the parser: Qiskit's
``qasm2`` loader with the legacy ``qelib1.inc`` gate set for OpenQASM 2,
and ``qasm3`` (which needs the optional ``qiskit-qasm3-import`` package)
for OpenQASM 3. The parsed circuit is used as the program unchanged;
measurements, layout, and execution preparation are decided later.
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from llqm.common.types import JSONObject
from llqm.core.application import Application, Constraints, Hints
from llqm.frontends.base import FrontendAdapter
from llqm.frontends.qiskit import to_sparse_pauli_op

__all__ = ["OpenQASMFrontend"]

_VERSION = re.compile(r"OPENQASM\s+(\d+)(?:\.\d+)?\s*;")


def _skip_comments(text: str) -> int:
    """Return the index after any leading whitespace and comments.

    Each comment is skipped with a single ``find``, so the scan is linear
    in the length of the text however many comments precede the version.
    """
    i = 0
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if text.startswith("//", i):
            end = text.find("\n", i)
            i = len(text) if end < 0 else end + 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                return i  # An unterminated comment cannot precede the version.
            i = end + 2
        else:
            return i


class OpenQASMFrontend(FrontendAdapter):
    """Load OpenQASM source text or a ``.qasm`` file path.

    ``source`` is a ``pathlib.Path`` or a string. A string is treated as
    program text when it contains an ``OPENQASM`` version statement and as a
    file path otherwise. File inputs record their path in metadata, default
    the application name to the file name, and may include files that sit
    next to them.
    """

    def convert(self, source: Any, *, name: str | None = None, hints: Hints | None = None,
                constraints: Constraints | None = None, observables: Sequence[Any] = (),
                parameters: dict[str, Any] | None = None,
                metadata: JSONObject | None = None,
                ideal_expectation_values: Sequence[float | None] = (),
                ideal_bitstring: str | None = None) -> Application:
        """Parse ``source`` and return an Application around the circuit.

        Observables are converted as in ``QiskitFrontend``; references are
        passed through unchanged.
        """

        if hints is None:
            hints = Hints()
        if constraints is None:
            constraints = Constraints()

        text, path = self._read(source)
        version = self._version(text)
        circuit = self._parse(text, version, path)
        metadata = {} if metadata is None else dict(metadata)
        if path is not None:
            metadata.setdefault("source_path", str(path))
            name = name or path.name
        if name is not None:
            circuit.name = name
        if isinstance(observables, (str, Mapping)) or not isinstance(observables, Sequence):
            observables = (observables,)
        return Application(
            program=circuit, source_format=f"openqasm{version}", name=name, hints=hints,
            constraints=constraints, parameters=parameters or {}, metadata=metadata,
            observables=tuple(to_sparse_pauli_op(o, circuit.num_qubits) for o in observables),
            ideal_expectation_values=ideal_expectation_values, ideal_bitstring=ideal_bitstring,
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
        # Comments may precede the version statement; the statement itself is required.
        match = _VERSION.match(text, _skip_comments(text))
        if match is None:
            raise ValueError("OpenQASM input must start with an 'OPENQASM <version>;' statement")
        version = int(match.group(1))
        if version not in (2, 3):
            raise ValueError(f"unsupported OpenQASM version: {match.group(1)}")
        return version

    @staticmethod
    def _parse(text: str, version: int, path: Path | None):
        """Parse program text with the loader for its version.

        OpenQASM 2 includes resolve as in ``qasm2.load``: the working
        directory first, then the directory of the source file, if any.
        Qiskit's OpenQASM 3 importer resolves includes the same way for files
        and text, so nothing is added there.
        """
        from qiskit import qasm2, qasm3

        if version == 2:
            include_path = (".",) if path is None else (".", str(path.parent))
            try:
                return qasm2.loads(text, include_path=include_path,
                                   custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
            except qasm2.QASM2Error as exc:
                raise ValueError(f"OpenQASM 2 import failed: {exc}") from exc
        try:
            return qasm3.loads(text)
        except qasm3.QASM3ImporterError as exc:
            raise ValueError(f"OpenQASM 3 import failed: {exc}") from exc
        except ImportError as exc:
            raise ValueError("OpenQASM 3 input requires the 'qiskit-qasm3-import' package") from exc
