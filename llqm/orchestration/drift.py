"""The Drift Gate: calibration freshness checks before QPU dispatch.

The Planner asks the gate before dispatching each QPU task. The gate reads
the bound backend's current calibration snapshot and applies its policies
to the snapshots the task was planned against (``Task.calibration_snapshot_ids``
for that backend):

- ``newer_calibration``: the backend now reports a different calibration
  than the one planned against (it was recalibrated);
- ``validity``: the planned snapshot's ``valid_until`` has passed;
- ``max_age_s``: the planned snapshot was captured longer ago than the
  configured age (off by default; fake devices carry old dates).

A failing check registers the current snapshot with the job and calls
``JobContext.expire_snapshot`` on the stale one. JobContext then invalidates
the queued work planned on it, with its common-snapshot groups, and blocks
the affected continuations; the Preprocessor and technique decide the
refresh. Work that already executed keeps its results. A disagreement the
gate cannot see (a recalibration while a task waits at the provider) is
caught after execution by JobContext's common-snapshot check. When the
stale snapshot is still the backend's latest (validity or age exceeded
with no recalibration), no fresher plan is possible and the job ends as
infeasible.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
import logging

from llqm.backends.adapter import BackendAdapter
from llqm.common.types import ResourceType
from llqm.core.job import JobContext, JobStatus
from llqm.core.task import Task

__all__ = ["DriftGate", "DRIFT_REASON"]

logger = logging.getLogger(__name__)
DRIFT_REASON = "calibration expired"
POLICIES = ("newer_calibration", "validity", "max_age_s")


class DriftGate:
    """Check planned calibration evidence against the backend before dispatch.

    ``policies`` lists the active checks (default: newer calibration and
    validity bounds). ``max_age_s`` enables the age check. ``now`` supplies
    UTC time for validity and age checks.
    """

    def __init__(self, *, policies: Sequence[str] = ("newer_calibration", "validity"), max_age_s: float | None = None,
                 now=lambda: datetime.now(UTC)) -> None:
        """Create a gate with the given policies."""
        unknown = set(policies) - set(POLICIES)
        if unknown:
            raise ValueError(f"unknown drift policies: {sorted(unknown)}")
        self._policies = tuple(policies) + (("max_age_s",) if max_age_s is not None else ())
        self._max_age = max_age_s
        self._now = now
        self.expirations: list[dict[str, str]] = []

    def admit(self, job: JobContext, task: Task, adapter: BackendAdapter) -> bool:
        """Return whether ``task`` may be dispatched; expire stale evidence otherwise."""
        if task.task_type.resource is not ResourceType.QPU:
            return True
        snapshots = job.snapshots
        planned = [snapshots[s] for s in task.calibration_snapshot_ids
                   if s in snapshots and snapshots[s].backend_id == adapter.backend_id]
        if not planned:
            return True
        current = adapter.calibration_snapshot()
        stale = []
        now = self._now()
        for snapshot in planned:
            if "newer_calibration" in self._policies and current is not None and current.snapshot_id != snapshot.snapshot_id:
                stale.append((snapshot, f"{DRIFT_REASON}: backend {adapter.backend_id} recalibrated "
                                        f"({snapshot.snapshot_id} superseded by {current.snapshot_id})"))
            elif "validity" in self._policies and snapshot.valid_until is not None and snapshot.valid_until <= now:
                stale.append((snapshot, f"{DRIFT_REASON}: snapshot {snapshot.snapshot_id} validity ended"))
            elif ("max_age_s" in self._policies and snapshot.captured_at is not None
                  and (now - snapshot.captured_at).total_seconds() > self._max_age):
                stale.append((snapshot, f"{DRIFT_REASON}: snapshot {snapshot.snapshot_id} is older than "
                                        f"{self._max_age} s"))
        if not stale:
            return True
        if current is None or any(snapshot.snapshot_id == current.snapshot_id for snapshot, _ in stale):
            # No newer calibration exists to replan against.
            reason = f"{stale[0][1]}, and backend {adapter.backend_id} reports no newer calibration"
            self.expirations.append({"job_id": job.job_id, "task_id": task.task_id,
                                     "snapshot_id": stale[0][0].snapshot_id, "reason": reason})
            try:
                job.terminate(JobStatus.INFEASIBLE, reason=reason)
            except ValueError:
                pass
            return False
        job.register_snapshot(current)
        for snapshot, reason in stale:
            logger.info("Job %s: %s", job.job_id, reason)
            self.expirations.append({"job_id": job.job_id, "task_id": task.task_id, "snapshot_id": snapshot.snapshot_id,
                                     "reason": reason})
            try:
                job.expire_snapshot(snapshot.snapshot_id, reason=reason)
            except ValueError:
                pass  # The job ended concurrently.
        return False
