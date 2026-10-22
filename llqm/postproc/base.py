"""
Base components for postprocessing of quantum workloads.

Postprocessing is the final step in the execution of a quantum workload,
where the results of each task are fused together to produce a final result for the workload.
"""

from abc import ABC, abstractmethod

from llqm.utils.workload import Workload
from llqm.orch.task import BaseTask

class BasePostprocessor(ABC):
    """
    Postprocesses the results of a workload.

    The postprocessing phase is responsible for fusing the results of each task together to produce a final result for the workload.
    This may involve aggregating the results of multiple tasks, or performing additional processing on the results of each task.
    """

    @abstractmethod
    def postprocess(self, workload: Workload, tasks: list[BaseTask]):
        """Postprocesses the results of a workload.

        Given a the tasks associated with a workload,
        this method is responsible for fusing the results of each task together.
        How this is done is up to the specific postprocessor implementation,
        and can vary greatly depending on the workload and the QEM technique used to execute it.

        Parameters
        ----------
        workload : Workload
            The quantum workload to be executed.
        tasks : list[BaseTask]
            The tasks that were executed as part of the workload.
        """
