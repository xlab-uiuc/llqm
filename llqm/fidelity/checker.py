"""The fidelity checker and its verdicts for job completion.

No fidelity estimator is implemented yet. A job without a fidelity target
completes with a verdict stating that no threshold was requested, never
one implying that fidelity was measured. A job with a target is rejected at
admission, because no available plan can check it.
"""

from dataclasses import dataclass

from llqm.common.validation import validate_nonempty_string
from llqm.core.application import Application
from llqm.core.artifact import Artifact

__all__ = ["FidelityChecker", "FidelityVerdict"]


@dataclass(frozen=True, slots=True, kw_only=True)
class FidelityVerdict:
    """The checker's decision for one candidate artifact.

    ``requested`` states whether the application set a fidelity target.
    ``passed`` is the verdict for a requested target, or None when nothing
    was requested and nothing was assessed; it maps directly onto
    ``JobContext.finalize(fidelity_passed=...)``.
    """

    requested: bool
    passed: bool | None
    reason: str

    def __post_init__(self) -> None:
        validate_nonempty_string(self.reason, "reason")
        if not self.requested and self.passed is not None:
            raise ValueError("an unrequested check has no pass/fail verdict")
        if self.requested and not isinstance(self.passed, bool):
            raise ValueError("a requested check needs a pass/fail verdict")


class FidelityChecker:
    """Assess candidate results against the application's fidelity target."""

    def admission_problems(self, application: Application) -> tuple[str, ...]:
        """Return reasons a requested fidelity target cannot be checked."""
        target = application.constraints.fidelity_target
        if target is None:
            return ()
        return (f"fidelity_target={target} is not supported: no fidelity estimator is "
                "available yet, so the target could not be checked",)

    def assess(self, application: Application, candidate: Artifact) -> FidelityVerdict:
        """Return the verdict for ``candidate``.

        Raise ValueError for a requested target, which admission rejects.
        """
        if not isinstance(candidate, Artifact):
            raise TypeError("candidate must be an Artifact")
        problems = self.admission_problems(application)
        if problems:
            raise ValueError(problems[0])
        return FidelityVerdict(requested=False, passed=None,
                               reason="no fidelity threshold requested; fidelity was not assessed")
