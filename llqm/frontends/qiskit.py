"""Converting Qiskit circuits and observables into LLQM applications.

The program is copied, so later changes to the caller's circuit cannot
change the submitted computation. Observables are accepted as
``SparsePauliOp``, ``Pauli``, Pauli label strings, or ``{label: coefficient}``
mappings and are converted to ``SparsePauliOp`` on the program's qubits.
Labels follow Qiskit's order: the rightmost character acts on qubit 0.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Pauli, SparsePauliOp

from llqm.common.types import JSONObject
from llqm.core.application import Application, Constraints, Hints
from llqm.frontends.base import FrontendAdapter

__all__ = ["QiskitFrontend", "to_sparse_pauli_op"]


def to_sparse_pauli_op(observable: Any, num_qubits: int) -> Any:
    """Return ``observable`` as a SparsePauliOp acting on ``num_qubits`` qubits.

    Raise ValueError when its width differs from the program's, rather than
    padding or truncating it.
    """

    if isinstance(observable, SparsePauliOp):
        op = observable.copy()
    elif isinstance(observable, (Pauli, str)):
        op = SparsePauliOp(observable)
    elif isinstance(observable, Mapping):
        if not observable:
            raise ValueError("observable mapping must not be empty")
        op = SparsePauliOp(list(observable), list(observable.values()))
    else:
        raise TypeError("observables must be SparsePauliOp, Pauli, label strings, or label mappings")
    if op.num_qubits != num_qubits:
        raise ValueError(f"observable acts on {op.num_qubits} qubits; the program has {num_qubits}")
    return op


class QiskitFrontend(FrontendAdapter):
    """Wrap a Qiskit ``QuantumCircuit`` in an Application without altering it."""

    def convert(self, source: Any, *, name: str | None = None, hints: Hints | None = None,
                constraints: Constraints | None = None, observables: Sequence[Any] = (),
                parameters: dict[str, Any] | None = None,
                metadata: JSONObject | None = None,
                ideal_expectation_values: Sequence[float | None] = (),
                ideal_bitstring: str | None = None) -> Application:
        """Return an Application for a copy of the circuit ``source``.

        ``ideal_expectation_values`` and ``ideal_bitstring`` are references
        the caller knows independently (for example, from an exact
        simulation); they are never inferred here.
        """

        if hints is None:
            hints = Hints()

        if constraints is None:
            constraints = Constraints()

        if not isinstance(source, QuantumCircuit):
            raise TypeError("source must be a qiskit QuantumCircuit")
        circuit = source.copy()
        if name is not None:
            circuit.name = name
        if isinstance(observables, (str, Mapping)) or not isinstance(observables, Sequence):
            observables = (observables,)
        ops = tuple(to_sparse_pauli_op(o, circuit.num_qubits) for o in observables)
        return Application(
            program=circuit, source_format="qiskit", name=name or source.name, hints=hints,
            constraints=constraints, observables=ops, parameters=parameters or {},
            ideal_expectation_values=ideal_expectation_values, ideal_bitstring=ideal_bitstring,
            metadata={} if metadata is None else dict(metadata),
        )
