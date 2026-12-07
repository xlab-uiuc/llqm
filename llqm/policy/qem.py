"""
Policy for choosing and configuring a QEM method for a given job.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from llqm.backends.base import BackendView
from llqm.common.types import JSONObject, JSONValue
from llqm.core.application import Application
from llqm.core.layout import Layouts
from llqm.profiler.models import ConfigurationModel, calibration_key, circuit_fingerprint, select_configuration
from llqm.techniques.base import Technique
from llqm.techniques.registry import TechniqueRegistry

__all__ = ["QEMContext", "QEMPolicy", "HintedQEM"]


@dataclass(frozen=True, slots=True, kw_only=True)
class QEMContext:
    """
    All the info a QEM policy needs to make the decision.

    It is a read-only picklable record record (jobs are not picklable),
    as the policy may run in another process.

    ``placement`` is the backend and layout pair chosen by the placement policy,
    and ``backend`` the view of that backend (its target and calibration).
    ``candidates`` holds the layouts the layout policy chose on every admitted
    backend, in backend order, and ``backends`` maps each admitted backend's ID
    to its view. ``technique_options`` and ``configuration_model`` are what the
    submitter supplied; the policy decides how (or whether) to use them.
    """

    # Application we are trying to run
    # Contains the classification hints, if provided by the user
    application: Application

    # The backend and layout pair chosen by the placement policy
    placement: Layouts

    # The view of the backend chosen by the placement policy
    backend: BackendView = field(repr=False)

    # The layouts the layout policy chose on every admitted backend, in backend order
    candidates: Sequence[Layouts] = ()

    # The views of every admitted backend, keyed by backend ID
    backends: Mapping[str, BackendView] = field(default_factory=dict, repr=False)

    # The technique options and configuration model supplied by the submitter
    technique_options: Mapping[str, JSONValue] = field(default_factory=dict)

    # The configuration model supplied by the submitter, if any
    configuration_model: ConfigurationModel | None = None

    @property
    def initial_layout(self) -> tuple[int, ...] | None:
        """Return the layout the technique will start with, or None when the transpiler chooses."""
        selected = self.placement.selected
        return None if selected is None else tuple(selected.layout)


class QEMPolicy(ABC):
    """
    Abstract base class for QEM policies.

    This policy is responsible for creating a QEM technique
    that is effective for the given application.
    What is considered effective is up to the policy implementation,
    but this can include goals such as:
    - Maximizing the fidelity of the application
    - Minimizing the number of additional resources required
    - Minimizing the runtime of the application
    - Choosing a static technique for development purposes (e.g. for benchmarking)

    This policy will be ran in a CPU task,
    meaning that it is not in a time critical path
    and can take as long as it needs to choose/configure a QEM technique
    (although we recommend that it completes in a reasonable amount of time).
    Tasks may run in another process, so the policy must be picklable,
    and so must the technique it returns.

    The Preprocessor runs this after the placement policy has chosen the backend and layout,
    and starts the returned technique exactly as configured. It is first admitted on that
    backend: if it cannot run there (or exceeds the job's shot budget), the job ends as INFEASIBLE.
    """

    @abstractmethod
    def choose_technique(self, context: QEMContext) -> Technique:
        """
        Chooses and configures a QEM technique for a job.

        At this point, the context holds:
        - The application, with its classification (if provided by submitter)
        - Layouts for each admitted backend (selected by the layout policy)
        - Best backend+layout pair (selected by the placement policy) and that backend's view
        - The technique options and configuration model supplied by the submitter

        Args:
            context (QEMContext): What is known about the job, see ``QEMContext``.

        Returns:
            Technique: A configured QEM technique, started as is.
        """
        pass

    @property
    def configuration(self) -> JSONObject:
        """Returns the policy name"""
        return {"policy": type(self).__name__}


class HintedQEM(QEMPolicy):
    """
    Use the technique provided by the user.

    The technique is created from the registry with the submitter's options.    
    """

    def __init__(self, registry: TechniqueRegistry | None = None) -> None:
        self.registry = registry if registry is not None else TechniqueRegistry()

    def choose_technique(self, context: QEMContext) -> Technique:

        app = context.application
        if not app.hints.techniques:
            raise ValueError("select a technique explicitly: HintedQEM needs a technique in the application's hints")
        options = dict(context.technique_options)
        technique = self.registry.create(app.hints.techniques[0], options)
        model = context.configuration_model
        if model is None:
            return technique
        layout = context.initial_layout
        basis = {"circuit_sha256": circuit_fingerprint(app.program), "backend_id": context.backend.backend_id,
                 "technique": technique.name, "implementation": technique.implementation,
                 "layout": None if layout is None else list(layout),
                 "calibration": calibration_key(context.backend.calibration)}
        selected, _ = select_configuration(model, basis)
        return self.registry.create(technique.name, {**options, **selected})
