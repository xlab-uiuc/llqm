"""The fidelity checker and its verdicts for job completion.

Quality is assessed only against an independent reference carried by the
application, never inferred. Two reference-based metrics are supported:

- ``reference_agreement`` for ``expectation_values`` candidates: for each
  observable with reference r and estimate v, the score
  ``max(0, 1 - |v - r| / |r|)``. This is the mirror-circuit proxy of the
  QEM and LLQM papers when r comes from a mirrored program; with several
  observables the job's score is the lowest. It is an experiment proxy,
  not a quantum-state fidelity. Raw estimates, signed errors, and
  uncertainties are kept even when the score is clipped at 0.
- ``ideal_bitstring_probability`` for ``sampling_counts`` candidates: the
  sampled frequency of the known ideal output, with its binomial standard
  error.

A job without a fidelity target completes with a verdict stating that no
threshold was requested, never one implying that fidelity was measured. A
target that cannot be assessed (no reference, or a zero reference that a
relative score cannot use) is rejected at admission.
"""

from dataclasses import dataclass, field
from math import sqrt

from llqm.common.types import JSONObject
from llqm.common.validation import validate_json_object, validate_nonempty_string
from llqm.core.application import Application
from llqm.core.artifact import Artifact

__all__ = ["FidelityChecker", "FidelityVerdict", "reference_agreement"]


@dataclass(frozen=True, slots=True, kw_only=True)
class FidelityVerdict:
    """The checker's decision for one candidate artifact.

    ``requested`` states whether the application set a fidelity target.
    ``passed`` is the verdict for a requested target, or None when nothing
    was requested and nothing was assessed; it maps directly onto
    ``JobContext.finalize(fidelity_passed=...)``. ``assessment`` is JSON
    evidence: metric, reference source, value, uncertainty, and the raw
    quantities it was computed from.
    """

    requested: bool
    passed: bool | None
    reason: str
    assessment: JSONObject | None = field(default=None)

    def __post_init__(self) -> None:
        validate_nonempty_string(self.reason, "reason")
        if not self.requested and self.passed is not None:
            raise ValueError("an unrequested check has no pass/fail verdict")
        if self.requested and not isinstance(self.passed, bool):
            raise ValueError("a requested check needs a pass/fail verdict")
        if self.assessment is not None:
            validate_json_object(self.assessment, "assessment")


def reference_agreement(values, std_errors, references) -> JSONObject:
    """Return the bounded relative agreement of estimates with nonzero references."""
    per = []
    for value, error, ref in zip(values, std_errors, references, strict=False):
        raw = 1 - abs(value - ref) / abs(ref)
        per.append({"value": value, "reference": ref, "error": value - ref, "unbounded_score": raw,
                    "score": max(0.0, raw),
                    "score_std_error": None if error is None else error / abs(ref)})
    worst = min(per, key=lambda item: item["score"])
    return {"metric": "reference_agreement", "score": worst["score"],
            "score_std_error": worst["score_std_error"], "per_observable": per}


class FidelityChecker:
    """Assess candidate results against the application's fidelity target."""

    def admission_problems(self, application: Application) -> tuple[str, ...]:
        """Return reasons a requested fidelity target cannot be checked."""
        target = application.constraints.fidelity_target
        if target is None:
            return ()
        if application.observables:
            refs = application.ideal_expectation_values
            if not refs or any(r is None for r in refs):
                return (f"fidelity_target={target} cannot be assessed: the application has no independent "
                        "reference expectation value for every observable",)
            if any(r == 0 for r in refs):
                return (f"fidelity_target={target} cannot be assessed: a reference expectation value is 0, "
                        "so the relative agreement score is undefined",)
            return ()
        if application.ideal_bitstring is None:
            return (f"fidelity_target={target} cannot be assessed: the sampling application has no "
                    "ideal bitstring reference",)
        return ()

    @staticmethod
    def _source(application: Application) -> str:
        reference = application.metadata.get("reference")
        if isinstance(reference, dict) and isinstance(reference.get("source"), str):
            return reference["source"]
        return "user_supplied"

    def assess(self, application: Application, candidate: Artifact) -> FidelityVerdict:
        """Return the verdict for ``candidate``.

        Raise ValueError for a requested target that admission would reject
        or a candidate kind the checker cannot score.
        """
        if not isinstance(candidate, Artifact):
            raise TypeError("candidate must be an Artifact")
        target = application.constraints.fidelity_target
        if target is None:
            return FidelityVerdict(requested=False, passed=None,
                                   reason="no fidelity threshold requested; fidelity was not assessed")
        problems = self.admission_problems(application)
        if problems:
            raise ValueError(problems[0])
        if candidate.kind == "expectation_values":
            data = candidate.data
            assessment = reference_agreement(data["values"], data["std_errors"],
                                             application.ideal_expectation_values)
        elif candidate.kind == "sampling_counts":
            counts = candidate.data
            shots = sum(counts.values())
            p = counts.get(application.ideal_bitstring, 0) / shots
            assessment = {"metric": "ideal_bitstring_probability", "score": p,
                          "score_std_error": sqrt(p * (1 - p) / shots), "shots": shots,
                          "ideal_bitstring": application.ideal_bitstring}
        else:
            raise ValueError(f"no fidelity metric for candidate kind {candidate.kind!r}")
        assessment = {**assessment, "target": target, "reference_source": self._source(application),
                      "artifact_id": candidate.artifact_id}
        passed = assessment["score"] >= target
        reason = (f"{assessment['metric']} {assessment['score']:.4f} "
                  f"{'meets' if passed else 'is below'} fidelity_target={target} "
                  f"(reference: {assessment['reference_source']})")
        return FidelityVerdict(requested=True, passed=passed, reason=reason, assessment=assessment)
