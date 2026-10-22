"""
Converts the incoming circuit into a QEM workload.    
"""

from abc import ABC, abstractmethod

from qiskit.circuit import QuantumCircuit

from llqm.utils.workload import Workload

class BaseClassifier(ABC):
    """Classifies a quantum circuit into a workload type.

    The classifier is responsible for determining the workload type of a given quantum circuit,
    and returning the appropriate workload configuration for that type.
    """

    @abstractmethod
    def classify(self, circuit: QuantumCircuit) -> Workload:
        """Classifies a quantum circuit into a workload type.

        Parameters
        ----------
        circuit : QuantumCircuit
            The quantum circuit to classify.

        Returns
        -------
        Workload
            The workload configuration for the given circuit.
        """
