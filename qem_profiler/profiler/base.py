"""
Base class for profiler components    
"""

import abc


class BaseProfiler(metaclass=abc.ABCMeta):
    """Base class for all profiler components"""

    @abc.abstractmethod
    def start(self) -> bool:
        """
        Called when the profiler must start recording stats.

        This is where any profiler-specific start logic should go.
        For example, if you are spinning up a process that runs in the background,
        then the invocation and state management should go here.

        Raises:
            NotImplementedError: Must be implemented in child class!

        Returns:
            bool: True if started correctly, False if not
        """

        raise NotImplementedError

    @abc.abstractmethod
    def stop(self) -> bool:
        """
        Called when the profiler must stop recording stats.

        When invoked, the profiler should stop ALL operations!
        It is safe to assume the profiler will not be started again once it's stopped.

        Raises:
            NotImplementedError: Must be implemented in child class!

        Returns:
            bool: True if stopped correctly, False if not
        """

        raise NotImplementedError
    
    @abc.abstractmethod
    def get(self) -> dict:
        """
        Called when the profiler is asked to return stats.

        This method should collect the necessary stats and return them
        as a dictionary.

        Raises:
            NotImplementedError: Must be implemented in child class!

        Returns:
            dict: Dictionary of metrics collected by this profiler
        """

        raise NotImplementedError
