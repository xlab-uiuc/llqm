"""The technique interface; phases remain internal to each technique.

A technique owns its pipeline. Starting it registers the first tasks and
continuations with the job; each continuation handler then runs a later
phase, which stages further work or the final result with
``JobContext.stage_continuation``. The Preprocessor selects and starts a
technique, the Post-processor invokes handlers, and neither interprets
phases. One instance serves one job, so options are bound per request.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar
from uuid import uuid4

from llqm.backends.base import BackendDescription
from llqm.common.types import JSONObject
from llqm.core.application import Application
from llqm.core.continuation import Continuation, ContinuationHandler
from llqm.core.job import JobContext
from llqm.core.task import Task, TaskType

__all__ = ["Technique", "TechniqueContext", "new_id"]


def new_id() -> str:
    """Allocate a task or continuation ID before its record exists.

    Handlers are bound to their continuation ID, so the ID is chosen before
    the Continuation is constructed.
    """
    return str(uuid4())


@dataclass(frozen=True, slots=True, kw_only=True)
class TechniqueContext:
    """Decisions the Preprocessor hands to a technique when starting it.

    ``backend`` is the quantum backend selected for the job; QPU tasks bind
    to its ID. ``compilation_target`` is the SDK object that backend's
    adapter compiles circuits for, or None; it is kept by reference.
    """

    backend: BackendDescription
    compilation_target: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.backend, BackendDescription):
            raise TypeError("backend must be a BackendDescription")


class Technique(ABC):
    """A pipeline that turns an application into tasks, continuations, and a result.

    ``name`` is the registry key users select; ``implementation``
    distinguishes implementations of the same technique for profiling.
    ``configuration`` is the JSON description recorded on every task and
    continuation the technique creates.
    """

    name: ClassVar[str]
    implementation: ClassVar[str]

    @property
    @abstractmethod
    def configuration(self) -> JSONObject:
        """Return the technique options as JSON for provenance."""

    def planned_shots(self) -> int | None:
        """Return the total shots the pipeline will request, or None if unknown.

        Admission compares this with the shot budget; an unknown total
        cannot be admitted under a shot budget.
        """
        return None

    def admission_problems(self, application: Application, backend: BackendDescription) -> tuple[str, ...]:
        """Return reasons this technique cannot run the application on ``backend``."""
        return ()

    @abstractmethod
    def start(self, job: JobContext, context: TechniqueContext) -> None:
        """Run the first phase: register initial tasks and continuations with ``job``."""

    def recover(self, job: JobContext, continuation_id: str, reason: str) -> bool:
        """Handle a blocked continuation; return True if replacement work was registered.

        The default selects no recovery, so the Preprocessor ends the job.
        """
        return False

    def _task(self, job: JobContext, *, plan_version: int, task_type: TaskType, operation: Any,
              stage: str, continuation_id: str, expected_outputs: dict[str, str], **fields: Any) -> Task:
        """Construct a task carrying this job's identity and technique provenance."""
        return Task(
            job_id=job.job_id, application_id=job.application.application_id,
            plan_version=plan_version, task_type=task_type, operation=operation, stage=stage,
            continuation_id=continuation_id, expected_outputs=expected_outputs,
            technique=self.name, implementation=self.implementation,
            configuration=self.configuration, **fields,
        )

    def _continuation(self, job: JobContext, *, continuation_id: str, plan_version: int,
                      handler: ContinuationHandler, required_task_ids: tuple[str, ...], stage: str,
                      expected_outputs: dict[str, str] | None = None,
                      requires_common_snapshot: bool = False,
                      supersedes_continuation_id: str | None = None) -> Continuation:
        """Construct a continuation carrying this job's identity and technique provenance.

        ``supersedes_continuation_id`` names the continuation a recovery
        replacement takes over; register such a replacement with
        ``JobContext.supersede``.
        """
        return Continuation(
            continuation_id=continuation_id, job_id=job.job_id, plan_version=plan_version,
            handler=handler, required_task_ids=required_task_ids,
            requires_common_snapshot=requires_common_snapshot, stage=stage,
            expected_outputs=expected_outputs or {}, technique=self.name,
            implementation=self.implementation, supersedes_continuation_id=supersedes_continuation_id,
        )
