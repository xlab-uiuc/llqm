"""Internal evidence ledger for JobContext; all calls hold the job lock."""

from dataclasses import dataclass
from enum import StrEnum

from llqm.common.measurement import Measurement, MeasurementStatus
from llqm.core.application import Constraints
from llqm.core.result import ResourceUsage


class BudgetState(StrEnum):
    WITHIN = "within"
    EXCEEDED = "exceeded"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class BudgetAssessment:
    limit: int | float
    observed: int | float
    estimated: int | float
    missing: int
    reserved: int | float = 0
    estimated_count: int = 0

    @property
    def state(self) -> BudgetState:
        if self.observed > self.limit:
            return BudgetState.EXCEEDED
        if self.missing or self.estimated_count or self.reserved:
            return BudgetState.UNCERTAIN
        return BudgetState.WITHIN

    @property
    def projected_exceeded(self) -> bool:
        return self.observed + self.estimated + self.reserved > self.limit


@dataclass(frozen=True, slots=True)
class UsageEntry:
    """An accepted contribution with applicability retained separately from values."""

    attempt_id: int
    usage: ResourceUsage
    quantum: bool
    gpu: bool


class UsageLedger:
    def __init__(self) -> None:
        self.entries: dict[str, UsageEntry] = {}
        self.reservations: dict[str, UsageEntry] = {}
        self.memory_peak: Measurement = Measurement()
        self.memory_observed_lower_bound = 0
        self.memory_revision = -1

    def record(self, identifier: str, entry: UsageEntry) -> None:
        self.entries[identifier] = entry

    def assess(self, constraints: Constraints, *, attempt_id: int | None = None,
               additional: UsageEntry | None = None) -> dict[str, BudgetAssessment]:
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
            estimated_count = 0
            # Keep counts of missing applicable metrics; never sum None as zero.
            for is_pending, group in ((False, entries), (True, pending)):
                for entry in group:
                    for field in fields:
                        metric = getattr(entry.usage, field)
                        applicable = (entry.quantum if field in ("shots", "quantum_time_s")
                                      else entry.gpu if field == "gpu_time_s" else True)
                        if metric.value is None:
                            missing += int(applicable)
                        elif is_pending:
                            reserved += metric.value
                        elif metric.status is MeasurementStatus.OBSERVED:
                            observed += metric.value
                        else:
                            estimated += metric.value
                            estimated_count += 1
            assessments[name] = BudgetAssessment(limit, observed, estimated, missing, reserved, estimated_count)

        if constraints.memory_budget_bytes is not None:
            # Individual peaks provide lower bounds, not an observed concurrent peak.
            lower = max((m.value for e in entries
                         for m in (e.usage.peak_memory_bytes, e.usage.peak_gpu_memory_bytes)
                         if m.status is MeasurementStatus.OBSERVED), default=0)
            measured = self.memory_peak if attempt_id is None else Measurement()
            complete = self.memory_revision == len(self.entries) and measured.value is not None
            observed = max(lower, self.memory_observed_lower_bound if attempt_id is None else 0,
                           measured.value if measured.status is MeasurementStatus.OBSERVED else 0)
            estimated = max(0, measured.value - observed) if measured.status is MeasurementStatus.ESTIMATED else 0
            missing = int(bool(entries) and not complete)
            estimated_count = int(measured.status is MeasurementStatus.ESTIMATED)
            allocation = 0
            for entry in pending:
                for field, applicable in (("peak_memory_bytes", True), ("peak_gpu_memory_bytes", entry.gpu)):
                    metric = getattr(entry.usage, field)
                    if metric.value is None:
                        missing += int(applicable)
                    else:
                        allocation += metric.value
            # Historical peaks and future allocations need not overlap.
            reserved = max(0, allocation - observed - estimated)
            assessments["memory_budget_bytes"] = BudgetAssessment(
                constraints.memory_budget_bytes, observed, estimated, missing, reserved, estimated_count,
            )
        return assessments
