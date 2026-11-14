# JobContext design

This document describes the implemented JobContext contracts and how the runtime uses them. The core implementation is in [job.py](../llqm/core/job.py), with resource accounting in [_job_accounting.py](../llqm/core/_job_accounting.py). See the [architecture](architecture.md) for the wider framework and [Running LLQM](running-llqm.md) for supported execution paths.

Each submitted application has **one mutable JobContext**, holding its records and the state that connects them. It enforces ownership, readiness, accounting, and lifecycle rules. State transitions are protected by a job lock; callbacks execute outside that lock. Registry properties return read-only copies of mappings, but retain references to records and payloads rather than deeply freezing arbitrary SDK objects.

The Post-Processor executes callbacks, and the Drift Gate assesses freshness. JobContext supplies the authoritative state and applies their decisions consistently.

JobContext stores state in memory. It does not persist execution state or recover running jobs after a process restart.

## Responsibility split

| Component                          | Responsibility                                                                                                                                                         |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **JobContext**               | Own records and execution state; validate associations; determine readiness; claim continuations; apply invalidation/supersession; account for usage; record outcomes. |
| **Post-Processor**           | Consume results, construct task-output artifacts, invoke claimed handlers, measure invocation work, and report `ContinuationRun` records and profiling observations. |
| **Drift Gate**               | Evaluate calibration freshness and compatibility, identify invalid evidence, and request invalidation/refresh.                                                         |
| **Preprocessor / technique** | Choose replacement work, construct tasks and continuations, and decide how to retry or replan.                                                                         |
| **Planner / Executor**       | Select and dispatch ready work, report execution transitions, and carry out cancellation requests.                                                                     |
| **Fidelity Checker**         | Assess output quality and return a verdict associated with the candidate output and attempt.                                                                           |
| **LLQM Master**              | Route job events, coordinate recovery and cancellation, poll recovery deadlines, and notify callers when a job ends. |
| **TaskQueues**               | Expose ready work across jobs, record queue timing, and wake the Planner; task ownership and readiness remain in JobContext. |

## What JobContext stores

- **Identity and submission:** `job_id`, application, creation time, metadata. Constraints come from `application.constraints`, avoiding a second independently editable copy. `set_classification` can attach classification before any task or continuation is registered, replacing the application with a classified copy that keeps its identity and constraints. This hook does not imply that automatic classification is implemented by the runtime.
- **Attempts and plans:** attempt history, current attempt, active plan version, and mappings from tasks/continuations to their originating attempts.
- **Records:** tasks, continuations, task results, continuation runs, and published artifacts indexed by their IDs, plus diagnostic artifacts from discarded or rejected handler stages.
- **Snapshot references:** access to the backend-scoped snapshot records needed for validation; backend adapters and live backend objects remain elsewhere.
- **Execution state:** task progress, artifact validity/publication state, continuation progress, and supersession links.
- **Associations:** published artifacts by producer, terminal reports by task or continuation, the active continuation receiving each task's result, and the continuation responsible for creating each reserved task ID. Artifact records carry output names and dependency references used during validation and invalidation.
- **Accounting:** accepted usage contributions, outstanding reservations, budget assessments, and which reports have already been counted.
- **Coordination:** typed task queues, active continuation claims, staged handler outputs, recovery deadlines, and events for the runtime to drain.
- **Outcome:** submitted candidate IDs and the final outcome, including the selected candidate, fidelity verdict and assessment, status, reason, and completion timestamp.

Execution progress and validity are separate. A task can have **succeeded while its output is now invalid**; its successful execution and cost remain in history.

## Registration and readiness

JobContext validates:

- Job/application ownership and the originating plan.
- Unique IDs and correct task-to-continuation associations.
- Existing, usable input artifacts for each newly registered task.
- Output declarations and producer associations when artifacts are published.
- Valid supersession links without cycles or ambiguous successors.

A continuation may name **preallocated task IDs whose tasks have not been created yet**, using `TaskReservation` records. This supports streaming pipelines: the estimation continuation declares its full required set while individual QPU tasks are created as their circuit artifacts arrive. Each reservation identifies the continuation responsible for creating it; only that creator's accepted handler stage can register the reserved task. This makes abandoned creation obligations detectable. Initial work can be registered directly by the Preprocessor or technique.

A creator may still register a reserved task while its consumer is blocked awaiting recovery; the task is queued but not dispatched, so a replacement can carry it. If a supersession drops a reservation without carrying it, the task the creator later stages for it is discarded without failing the creator. Reserved IDs alone do not represent queued or runnable tasks. These creation reservations are separate from resource-usage reservations used for budget accounting.

Registration exposes only fully validated work. A batch operation can register mutually associated ready tasks and continuations atomically.

`register` places validated tasks in JobContext's queues, keyed by `TaskType` (resource and interface). `ready_tasks` filters out work that is no longer dispatchable. The runtime's `TaskQueues` reads those queues across jobs and is notified after work is committed; it does not keep a separate store of tasks. Work staged during a handler enters the queues only after `finish_continuation` accepts that handler's successful completion. The Planner calls `dispatch` to reserve usage and remove a selected task from its queue before execution.

## Result processing and continuation invocation

The result path has two distinct steps:

1. **Record the execution report.** Validate correlation against the original task, deduplicate it, account for its usage, and determine whether its outputs are eligible for publication.
2. **Publish validated artifacts.** The Post-Processor constructs them; JobContext validates their names, kinds, provenance, dependencies, and completeness before making them available.

A malformed output set must not erase genuine execution cost. Reports for unknown tasks or another job must not enter this job’s accounting.

A report that ran on invalidated evidence invalidates its task whatever the state of its continuation. A valid success that arrives while its continuation is blocked is still published, so a replacement that carries the task can use it; queued members of a blocked continuation are not dispatched.

Deduplication uses `result_id`, **plus a terminal-report association per task**. A second terminal report with a different result ID is rejected rather than counted twice. Repeated IDs must agree on the checked correlation, status, timing, usage, output names, backend, and snapshot fields; arbitrary SDK output payloads are not compared, and the first payload is retained. Equivalent terminal-run checks apply to `ContinuationRun`. The Post-Processor logs rejected uncorrelated or conflicting task reports.

Once all required successful outputs are published and usable, JobContext atomically **claims** a continuation. The Post-Processor then:

- Invokes its handler outside JobContext’s state lock.
- Records wall time and LLQM wait separately from resource usage. The current implementation leaves handler CPU usage unavailable and records calling-thread CPU time only as a lower bound in metadata.
- Records success or failure as a `ContinuationRun`.
- Reports the observation to the Profiler.

The claim prevents concurrent consumers from invoking the same continuation twice within the running process. A failed invocation is recorded; retrying requires explicit replacement work. This is not a guarantee of exactly-once external side effects across process crashes.

If a required member fails or is cancelled, JobContext marks the dependent continuation **blocked** and emits a `continuation_blocked` event. Blocking also propagates through task-creation obligations when a creator can no longer deliver a reserved task or finishes without creating it. LLQM Master routes the event to the Preprocessor, which asks the technique to recover, performs a supported bounded drift refresh, or ends the job. An explicit job cancellation retains the `cancelled` outcome.

Unresolved blocks have recovery deadlines, with a default window of 60 seconds. LLQM Master periodically calls `check_recovery_timeouts`; JobContext has no independent timer thread. If a replacement carries already-published inputs, the runtime requests continuation advancement without waiting for another result. A job that exhausts its work without submitting a candidate is failed by the runtime's stalled-job check.

Artifacts and new work produced during a handler are **staged until its successful completion is accepted**. Otherwise, a handler could publish an artifact, raise an exception, and leave downstream work consuming an output from a failed run. Discarded or rejected stages retain their artifacts in `diagnostic_artifacts`, outside the usable artifact store. Staging does not roll back arbitrary external side effects performed by a handler.

## Supersession, invalidation, and late results

The Drift Gate decides that evidence is invalid. JobContext applies that invalidation through artifact dependencies and continuation groups. The Preprocessor/technique constructs the replacement work.

JobContext distinguishes two snapshot operations; the caller supplies the reason rather than JobContext inferring freshness from timestamps:

- **Expired** (`expire_snapshot`): evidence is no longer current for new work, but was valid while current. Queued tasks planned against the snapshot are invalidated, together with the rest of their common-snapshot groups, including completed peers in those affected groups. New tasks whose planning basis includes that snapshot are rejected. For QPU tasks, "planned against" includes snapshots of their backend inherited through input artifacts, such as the noise model a sampling circuit was built on. Completed work outside affected groups remains valid; a group that completed on one snapshot can still be combined, and classical tasks can post-process its results. Dispatched work that has not otherwise been invalidated is judged by its execution snapshot when it reports.
- **Invalidated** (`invalidate_snapshot`): the evidence itself was wrong. Everything that used it, including completed work and derived results, becomes invalid.

`supersede` replaces a continuation within the current attempt, using the newest plan version, which must be newer than its predecessor's. Supersession is coordinated outside a running handler's staged batch. For a superseding continuation:

- If either the predecessor or replacement has `requires_common_snapshot=True`, use entirely new required task IDs.
- Otherwise, explicitly retain eligible members from the predecessor, including completed or still-running tasks.
- Preserve their original task IDs, plan versions, results, and cost records.
- Reject new reservations that name the superseded continuation as creator; only its replacement (or another active continuation) can create new work. Only a reservation's creator can register the reserved task.
- Carry a pending reservation owned by another continuation only while that creator is waiting or claimed. Obligations owned by the predecessor can instead transfer to its successor.
- Transfer the predecessor's unfulfilled creation obligations (reserved task IDs it promised to create) to the successor, so their consumers are blocked if the successor finishes without creating them.
- Route retained tasks’ later results to the active successor.
- Discard obsolete outputs from downstream use while retaining their execution cost and profiling observations.

An older `plan_version` cannot be the sole rejection criterion. JobContext checks **current membership and validity**.

Supersession and publication must coordinate: if a handler is already running when its inputs become invalid, its eventual run still counts toward usage, but its staged outputs/work must not become active.

## Common-snapshot handling

For continuations with `requires_common_snapshot=True`, JobContext compares QPU members by backend. Classical members have no execution calibration to compare, but their artifact dependencies remain subject to validity checks.

- For a continuation requiring a common snapshot, known execution snapshots must agree with the other members' execution snapshots **and with the planned calibration basis for the same backend** (`Task.calibration_snapshot_ids`, including relevant evidence from input-artifact dependencies): each known execution snapshot must be one of that member's planned or input snapshots for its backend, when the member has any for that backend (with none, there is nothing to contradict). A backend can carry several kinds of evidence at once, such as provider properties and a measured readout calibration, so planned snapshots are not compared with each other. Snapshots from unrelated backends are not compared as though they described the same device.
- Agreement among execution snapshots alone is insufficient: tasks planned against S1 but all executed on S2 are a known disagreement and require refresh.
- Missing execution snapshots (`None`) generate a warning and a `snapshot_assumed` event and do not themselves block the group. A supplied snapshot ID that is unregistered or belongs to another backend is rejected during result acceptance; it is not treated as missing evidence.
- If every member’s execution snapshot is unknown, allow the group under that policy and record that compatibility was assumed, provided none of the planned/input evidence has been invalidated.
- Keep unknown IDs as `None`; never copy a known member’s ID into another member’s result.
- Known disagreement still blocks invocation and requests refresh.

This allowance concerns common-snapshot checks. It does not override a separate Drift Gate finding that an input artifact or its underlying noise model is invalid.

## Budget accounting and attempts

JobContext maintains one cumulative ledger across attempts, with per-attempt views. Retries, superseded tasks, failures, cancellations, and inline continuation work all contribute reported usage to the original job's budget. Missing applicable measurements remain missing rather than being treated as zero.

Retain observed totals, estimated contributions, and missing applicable evidence, rather than only a single aggregated number. This supports assessments such as:

- **Exceeded:** observed consumption already exceeds the limit.
- **Within:** sufficiently complete evidence establishes compliance.
- **Uncertain:** estimates, missing evidence, or outstanding usage reservations prevent a definitive conclusion, even when a supplied estimate or reservation is zero.

A projected overrun can prevent admission without being misrepresented as an observed overrun. Structurally inapplicable usage—such as QPU shots for a `ContinuationRun`—is excluded rather than treated as missing applicable evidence.

`dispatch` and `claim_continuation` check proposed usage reservations under the job lock. Admission allows estimates that fit the projected budget; missing applicable evidence requires `allow_uncertain=True`. A correlated terminal report replaces its reservation with reported usage, even if the outputs are later rejected or discarded.

The current Planner reserves requested QPU shots but does not predict quantum execution time. Under a quantum-time budget, it admits one QPU task per job at a time with missing time evidence explicitly allowed. This checks the budget at task boundaries; the last admitted task can overrun it. JobContext's reservation mechanism alone does not provide a hard execution-time cutoff.

Individual task memory peaks provide lower bounds, not the observed concurrent job peak. `record_memory_peak` accepts externally supplied job-level evidence covering reports accepted so far; later memory-relevant reports make that coverage incomplete. Outstanding allocations are considered conservatively, and a later lower sample cannot erase an observed peak. Run-level process telemetry must not automatically be treated as exact per-job or per-task consumption.

The core supports classical-time and memory accounting, but the current Preprocessor rejects applications requesting either budget: complete classical-time attribution and job-level memory telemetry are not available through the runtime. These accounting APIs do not imply that every constraint is supported end to end.

At completion, `finalize` rejects uncertain budget compliance by default. The current Post-Processor explicitly passes `allow_uncertain_budget=True` and includes the uncertain budgets in the outcome reason. This runtime policy is not currently exposed as a submission option. Observed budget excess still causes failure; `completed` does not necessarily establish observed compliance with every budget.

An **attempt** is distinct from a **plan revision**. `advance_plan` adds a version within the current attempt without invalidating work by itself. `end_attempt` invalidates existing work while retaining accounting, and `start_attempt` creates a new attempt and plan version. Plan versions remain unique across the job; a terminal job cannot be restarted.

The current Preprocessor's fallback drift refresh ends the attempt and starts another, bounded by `max_refreshes`. Technique-specific recovery can instead replace work within an attempt. Independent experiment repetitions are separate jobs, and automatic retries to improve a failed fidelity verdict are not currently scheduled.

## Final outcomes

A terminal handler stages a candidate artifact; that alone does not complete the job. Once its run is accepted, JobContext emits `candidate_submitted`. LLQM Master routes this to the Post-Processor, which obtains the Fidelity Checker's verdict and calls `finalize`.

- `completed`: accepted final output, no pending usable work or recovery, and fidelity and budget checks satisfied under the selected completion policy.
- `failed`: execution or orchestration failed without an approved recovery, or the candidate fails the fidelity requirement while automatic additional runs are deferred.
- `cancelled`: cancellation was requested and applied.
- `infeasible`: admission or planning cannot provide an acceptable execution under the current capabilities, constraints, and selection policy. This is not a proof that no possible plan exists; a failed fidelity verdict alone does not establish infeasibility.

An unsuccessful fidelity verdict ends the attempt and job as `failed`, retaining the verdict, assessment, and candidate so the user can inspect what was achieved. With no requested fidelity threshold, `fidelity_passed=None` is allowed; completion then does not certify a fidelity target. `finalize` requires a usable candidate from the current attempt. Explicit failure, cancellation, and infeasibility can instead be recorded with `terminate` without a candidate.

Late reports may still update accounting after termination, but cannot restart callbacks or change the selected outcome. Termination cancels queued tasks and emits cancellation requests for dispatched tasks without waiting for backends. Existing successful artifacts, including a retained candidate, remain usable unless separately invalidated. Outstanding reservations for invalidated work remain until reports settle them; under the runtime's permissive completion policy, a job may finish while that cost is still uncertain.

## Implementation references

- [JobContext and supporting records](../llqm/core/job.py)
- [Usage ledger and budget assessments](../llqm/core/_job_accounting.py)
- [Post-Processor](../llqm/orchestration/postprocessor.py), [Preprocessor](../llqm/orchestration/preprocessor.py), and [Planner](../llqm/orchestration/planner.py)
- [Task queue views](../llqm/orchestration/task_queue.py) and [LLQM Master](../llqm/master.py)
- [Core JobContext tests](../tests/core/test_job.py)
