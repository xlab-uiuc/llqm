"""Resource usage and budget assessments used by JobContext.

Observed usage, estimates, missing evidence, and reservations remain
separate when checking budgets. JobContext validates and deduplicates
reports and manages reservations. This module aggregates their usage while
the caller holds the job lock.
"""

from dataclasses import dataclass
from enum import StrEnum

from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.core.application import Constraints
from llqm.core.result import ResourceUsage


class BudgetState(StrEnum):
    """The available evidence for compliance with one resource budget.

    ``WITHIN`` means the evidence establishes compliance. ``EXCEEDED`` means
    observed usage alone exceeds the limit. ``UNCERTAIN`` means estimates,
    missing evidence, or nonzero outstanding reservations prevent a
    definitive result.
    """

    WITHIN = "within"
    EXCEEDED = "exceeded"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class BudgetAssessment:
    """Usage and supporting evidence for one configured resource limit.

    ``limit``, ``observed``, ``estimated``, and ``reserved`` use the same
    unit: seconds, shots, or bytes. ``missing`` counts gaps in applicable
    evidence. ``estimated_count`` records that estimates were used, even if
    their values were zero. ``pending_count`` counts outstanding
    reservations that supplied a value; they keep the assessment uncertain
    even when they add nothing to the projected total, such as an
    allocation below the historical memory peak.

    Time and shots are summed. For memory, ``observed`` is a lower bound on
    the peak. ``estimated`` is the amount by which an estimated peak exceeds
    that bound, and ``reserved`` is any further amount needed for pending
    allocations.
    """

    limit: int | float
    observed: int | float
    estimated: int | float
    missing: int
    reserved: int | float = 0
    estimated_count: int = 0
    pending_count: int = 0

    @property
    def state(self) -> BudgetState:
        """Return the budget state, prioritizing observed excess."""
        if self.observed > self.limit:
            return BudgetState.EXCEEDED
        if self.missing or self.estimated_count or self.reserved or self.pending_count:
            return BudgetState.UNCERTAIN
        return BudgetState.WITHIN

    @property
    def projected_exceeded(self) -> bool:
        """Return whether recorded usage and reservations project an overrun.

        Estimates can prevent admission without establishing observed
        excess. JobContext checks missing evidence separately.
        """
        return self.observed + self.estimated + self.reserved > self.limit


@dataclass(frozen=True, slots=True)
class UsageEntry:
    """Reported or reserved resource usage for one attempt.

    ``attempt_id`` identifies the originating attempt. ``quantum``, ``gpu``,
    and ``cpu`` indicate whether missing measurements for those resources
    count as missing evidence; ``cpu`` covers CPU time and host memory.
    Explicit numeric values are counted even when the corresponding flag is
    false.
    """

    attempt_id: int
    usage: ResourceUsage
    quantum: bool
    gpu: bool
    cpu: bool


class UsageLedger:
    """The job's resource usage and reservations across all attempts.

    ``entries`` stores contributions from terminal reports. ``reservations``
    stores expected usage for admitted work awaiting a report. JobContext
    manages both under its lock and does not reset them between attempts.

    ``memory_peak`` holds external telemetry for the job.
    ``memory_revision`` is the number of memory-relevant report entries that
    telemetry covers; later such reports make coverage incomplete. Reports
    from work that uses no host or device memory (QPU tasks) need no
    telemetry.
    ``memory_observed_lower_bound`` preserves the largest observed peak even
    when a later sample is lower.
    """

    def __init__(self) -> None:
        """Create an empty ledger with no reported usage or memory evidence."""
        self.entries: dict[str, UsageEntry] = {}
        self.reservations: dict[str, UsageEntry] = {}
        self.memory_peak: Measurement = Measurement()
        self.memory_observed_lower_bound = 0
        self.memory_revision = -1

    def record(self, identifier: str, entry: UsageEntry) -> None:
        """Store a usage entry under its report identifier.

        JobContext checks duplicate and conflicting reports before calling
        this method. Task result and continuation run keys use separate
        prefixes.
        """
        self.entries[identifier] = entry

    @staticmethod
    def uses_memory(entry: UsageEntry) -> bool:
        """Return whether an entry's memory needs covering by job telemetry."""
        usage = entry.usage
        return (entry.cpu or entry.gpu or usage.peak_memory_bytes.value is not None
                or usage.peak_gpu_memory_bytes.value is not None)

    def memory_entry_count(self) -> int:
        """Return the number of recorded entries whose memory telemetry must cover."""
        return sum(1 for entry in self.entries.values() if self.uses_memory(entry))

    def assess(self, constraints: Constraints, *, attempt_id: int | None = None,
               additional: UsageEntry | None = None) -> dict[str, BudgetAssessment]:
        """Return an assessment for each configured resource budget.

        Results are keyed by Constraints field name; unspecified limits are
        omitted. ``attempt_id=None`` includes all attempts. A supplied ID
        filters reports and reservations to that attempt. ``additional`` is
        a proposed reservation included only in this calculation, allowing
        an admission check before it is stored.

        Time and shots are summed. Individual memory peaks provide lower
        bounds, while external telemetry describes the job's concurrent
        peak. Job telemetry cannot establish an individual attempt's peak.
        Pending memory allocations are summed and compared with the
        historical peak, since those allocations need not overlap with past
        execution.
        """
        entries = [e for e in self.entries.values() if attempt_id is None or e.attempt_id == attempt_id]
        pending = [e for e in self.reservations.values() if attempt_id is None or e.attempt_id == attempt_id]
        if additional is not None:
            pending.append(additional)
        assessments = {}
        for name, fields in (
            ("quantum_time_budget_s", ("quantum_time_s",)),
            ("classical_time_budget_s", ("cpu_time_s", "gpu_time_s")),
            ("shot_budget", ("shots",)),
        ):
            limit = getattr(constraints, name)
            if limit is None:
                continue
            observed = estimated = reserved = 0
            missing = 0
            estimated_count = pending_count = 0
            # Keep counts of missing applicable metrics; never sum None as zero.
            for is_pending, group in ((False, entries), (True, pending)):
                for entry in group:
                    for field in fields:
                        metric = getattr(entry.usage, field)
                        applicable = (entry.quantum if field in ("shots", "quantum_time_s")
                                      else entry.gpu if field == "gpu_time_s" else entry.cpu)
                        if metric.value is None:
                            missing += int(applicable)
                        elif is_pending:
                            reserved += metric.value
                            pending_count += 1
                        elif metric.status is MeasurementStatus.OBSERVED:
                            observed += metric.value
                        else:
                            estimated += metric.value
                            estimated_count += 1
            assessments[name] = BudgetAssessment(limit, observed, estimated, missing, reserved,
                                                 estimated_count, pending_count)

        if constraints.memory_budget_bytes is not None:
            # Individual peaks provide lower bounds, not an observed concurrent peak.
            lower = max((m.value for e in entries
                         for m in (e.usage.peak_memory_bytes, e.usage.peak_gpu_memory_bytes)
                         if m.status is MeasurementStatus.OBSERVED), default=0)
            measured = self.memory_peak if attempt_id is None else Measurement()
            complete = self.memory_revision == self.memory_entry_count() and measured.value is not None
            observed = max(lower, self.memory_observed_lower_bound if attempt_id is None else 0,
                           measured.value if measured.status is MeasurementStatus.OBSERVED else 0)
            estimated = max(0, measured.value - observed) if measured.status is MeasurementStatus.ESTIMATED else 0
            missing = int(any(self.uses_memory(e) for e in entries) and not complete)
            estimated_count = int(measured.status is MeasurementStatus.ESTIMATED)
            allocation = pending_count = 0
            for entry in pending:
                for field, applicable in (("peak_memory_bytes", entry.cpu), ("peak_gpu_memory_bytes", entry.gpu)):
                    metric = getattr(entry.usage, field)
                    if metric.value is None:
                        missing += int(applicable)
                    else:
                        allocation += metric.value
                        pending_count += 1
            # Historical peaks and future allocations need not overlap.
            reserved = max(0, allocation - observed - estimated)
            assessments["memory_budget_bytes"] = BudgetAssessment(
                constraints.memory_budget_bytes, observed, estimated, missing, reserved,
                estimated_count, pending_count,
            )
        return assessments
