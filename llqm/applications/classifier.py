"""Placeholder for application classification and initial candidate ranking."""

from abc import ABC, abstractmethod

from llqm.core.application import Application, Classification


@abstractmethod
class BaseClassifier(ABC):
    """
    Base class for all classifiers.

    Classifiers should at least implement the classify method,
    which will take an Application and return a Classification.
    This method is the only entrypoint used by LLQM.
    It is expected that any utilized classifiers will inherit this class.
    """

    @abstractmethod
    def classify(self, application: Application) -> Classification:
        """Return a classification for the given application."""
        raise NotImplementedError
