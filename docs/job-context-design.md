# JobContext design

This document captures the proposed shape of JobContext for review before implementation.

Use **one mutable JobContext per submitted application**, holding the immutable records already defined and the state that connects them. It enforces ownership, readiness, accounting, and lifecycle rules.

The Post-Processor executes callbacks, and the Drift Gate assesses freshness. JobContext supplies the authoritative state and applies their decisions consistently.

## Responsibility split

| Component                          | Responsibility                                                                                                                                                         |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **JobContext**               | Own records and execution state; validate associations; determine readiness; claim continuations; apply invalidation/supersession; account for usage; record outcomes. |
| **Post-Processor**           | Consume results, construct task-output artifacts, invoke claimed handlers, measure invocation work, and report `ContinuationRun` records and profiling observations. |
| **Drift Gate**               | Evaluate calibration freshness and compatibility, identify invalid evidence, and request invalidation/refresh.                                                         |
| **Preprocessor / technique** | Choose replacement work, construct tasks and continuations, and decide how to retry or replan.                                                                         |
| **Planner / Executor**       | Select and dispatch ready work, report execution transitions, and carry out cancellation requests.                                                                     |
| **Fidelity Checker**         | Assess output quality and return a verdict associated with the candidate output and attempt.                                                                           |

## What JobContext stores

- **Identity and submission:** `job_id`, application, creation time, metadata. Constraints come from `application.constraints`, avoiding a second independently editable copy. JobContext exists before classification, so the Classifier's output is attached before any work is registered (it may be replaced until then), by replacing the application with its classified copy (same ID and constraints).
- **Attempts and plans:** attempt history, current attempt, active plan version, and mappings from tasks/continuations to their originating attempts.
- **Records:** tasks, continuations, task results, continuation runs, and artifacts indexed by their IDs.
- **Snapshot references:** access to the backend-scoped snapshot records needed for validation; backend adapters and live backend objects remain elsewhere.
- **Execution state:** task progress, artifact validity/publication state, continuation progress, and supersession links.
- **Indexes:** artifacts by producer/output name, consumers of each artifact, the active continuation receiving each task’s result, and the continuation responsible for creating each reserved task ID.
- **Accounting:** accepted usage contributions, outstanding reservations, budget assessments, and which reports have already been counted.
- **Outcome:** candidate final artifact, fidelity verdict, terminal status, reason, and relevant timestamps.

Execution progress and validity are separate. A task can have **succeeded while its output is now invalid**; its successful execution and cost remain in history.

## Registration and readiness

JobContext validates:

- Job/application ownership and the originating plan.
- Unique IDs and correct task-to-continuation associations.
- Existing, usable input artifacts for each newly registered task.
- Output declarations and producer associations when artifacts are published.
- Valid supersession links without cycles or ambiguous successors.

A continuation may name **preallocated task IDs whose tasks have not been created yet**. This supports the streaming PEC example: the estimation continuation declares the full set while individual QPU tasks are created as their circuit artifacts arrive. Each reservation identifies the continuation responsible for creating it (only continuation handlers create work, and only the creator can register the reserved task), so an abandoned creation obligation can be detected. A creator may still register a reserved task while its consumer is blocked awaiting recovery; the task is queued but not dispatched, so a replacement can carry it. If a supersession drops a reservation without carrying it, the task the creator later stages for it is discarded without failing the creator. Those reserved IDs do not represent queued or runnable tasks.

Registration exposes only fully validated work. A batch operation can register mutually associated ready tasks and continuations atomically.

The shared submission operation associated with JobContext places committed, ready tasks into the typed CPU/GPU/QPU queues using their resource/interface requirements. Work staged during a handler is enqueued only after that handler's successful completion is accepted.

## Result processing and continuation invocation

The result path has two distinct steps:

1. **Record the execution report.** Validate correlation against the original task, deduplicate it, account for its usage, and determine whether its outputs are eligible for publication.
2. **Publish validated artifacts.** The Post-Processor constructs them; JobContext validates their names, kinds, provenance, dependencies, and completeness before making them available.

A malformed output set must not erase genuine execution cost. Reports for unknown tasks or another job must not enter this job’s accounting.

A report that ran on invalidated evidence invalidates its task whatever the state of its continuation. A valid success that arrives while its continuation is blocked is still published, so a replacement that carries the task can use it; queued members of a blocked continuation are not dispatched.

Deduplication uses `result_id`, **plus a terminal-report association per task**. Otherwise, a second report with a different result ID could count the same execution twice. Conflicting reports are surfaced rather than silently accepted. Equivalent rules apply to `ContinuationRun`.

Once all required successful outputs are published and usable, JobContext atomically **claims** a continuation. The Post-Processor then:

- Invokes its handler outside JobContext’s state lock.
- Measures timing and usage.
- Records success or failure as a `ContinuationRun`.
- Reports the observation to the Profiler.

The claim prevents concurrent consumers from invoking the same continuation twice. A failed invocation is recorded; retrying requires an explicit replacement continuation.

If a required member fails or is cancelled, JobContext marks the dependent continuation **blocked** and reports it to the Preprocessor/technique. The same applies when a reservation's responsible task/continuation fails, is cancelled, or completes its creation obligation without registering the promised task. They must explicitly supersede the blocked continuation with replacement work or end the attempt; recovery decisions must be bounded, with failure of the attempt/job as the fallback when no recovery is selected. An explicit job cancellation retains the `cancelled` outcome. Blocking propagates through creation obligations so downstream continuations cannot wait forever on work that will never exist.

Artifacts and new work produced during a handler are **staged until its successful completion is accepted**. Otherwise, a handler could publish an artifact, raise an exception, and leave downstream work consuming an output from a failed run.

## Supersession, invalidation, and late results

The Drift Gate decides that evidence is invalid. JobContext applies that invalidation through artifact dependencies and continuation groups. The Preprocessor/technique constructs the replacement work.

The Drift Gate reports one of two events, and JobContext treats them differently:

- **Expired** (`expire_snapshot`): the backend has been recalibrated, but the recorded state was correct while it was current. Queued tasks planned against the snapshot are invalidated, together with the rest of their common-snapshot groups, and new work cannot be planned against it. For QPU tasks, "planned against" includes snapshots of their backend inherited through input artifacts, such as the noise model a PEC sampling circuit was built on; classical tasks can still post-process results recorded under an expired snapshot. Work that already ran, and its artifacts, stay valid, so a group that completed on one snapshot can still be combined. Dispatched work is judged by its execution snapshot when it reports.
- **Invalidated** (`invalidate_snapshot`): the evidence itself was wrong. Everything that used it, including completed work and derived results, becomes invalid.

For a superseding continuation:

- With `requires_common_snapshot=True`, replace the entire required task set.
- Otherwise, explicitly retain eligible members from the predecessor, including completed or still-running tasks.
- Preserve their original task IDs, plan versions, results, and cost records.
- Reject new reservations that name the superseded continuation as creator; only its replacement (or another active continuation) can create new work. Only a reservation's creator can register the reserved task.
- Carry a pending reservation only while its creator can still create it (waiting or claimed); a reservation whose creator has finished is abandoned and must be replaced by new work.
- Transfer the predecessor's unfulfilled creation obligations (reserved task IDs it promised to create) to the successor, so their consumers are blocked if the successor finishes without creating them.
- Route retained tasks’ later results to the active successor.
- Discard obsolete outputs from downstream use while retaining their execution cost and profiling observations.

An older `plan_version` cannot be the sole rejection criterion. JobContext checks **current membership and validity**.

Supersession and publication must coordinate: if a handler is already running when its inputs become invalid, its eventual run still counts toward usage, but its staged outputs/work must not become active.

## Common-snapshot handling

The requested behavior is:

- For a continuation requiring a common snapshot, known execution snapshots must agree with the other members' execution snapshots **and with the planned calibration basis for the same backend** (`Task.calibration_snapshot_ids`, including relevant evidence from input-artifact dependencies): each known execution snapshot must be one of that member's planned or input snapshots for its backend, when the member has any for that backend (with none, there is nothing to contradict). A backend can carry several kinds of evidence at once, such as provider properties and a measured readout calibration, so planned snapshots are not compared with each other. Snapshots from unrelated backends are not compared as though they described the same device.
- Agreement among execution snapshots alone is insufficient: tasks planned against S1 but all executed on S2 are a known disagreement and require refresh.
- Unknown member snapshots generate a warning and do not block the group.
- If every member’s execution snapshot is unknown, allow the group under that policy and record that compatibility was assumed, provided none of the planned/input evidence has been invalidated.
- Keep unknown IDs as `None`; never copy a known member’s ID into another member’s result.
- Known disagreement still blocks invocation and requests refresh.

This allowance concerns common-snapshot checks. It does not override a separate Drift Gate finding that an input artifact or its underlying noise model is invalid.

## Budget accounting and attempts

Use one cumulative job ledger across attempts, with per-attempt views. Retries, superseded tasks, failures, cancellations, and inline continuation work all consume the original job’s budget.

Retain observed totals, estimated contributions, and missing applicable evidence, rather than only a single aggregated number. This supports assessments such as:

- **Exceeded:** observed consumption already exceeds the limit.
- **Within:** sufficiently complete evidence establishes compliance.
- **Uncertain:** estimates or missing evidence prevent a definitive conclusion.

A projected overrun can prevent admission without being misrepresented as an observed overrun. Structurally inapplicable usage—such as QPU shots for a `ContinuationRun`—is excluded rather than treated as missing applicable evidence.

Outstanding work needs reservations checked at dispatch so concurrent tasks cannot each spend the same remaining budget. Peak memory requires concurrent telemetry or conservative allocation checks; task peaks alone cannot establish the observed job peak.

An **attempt** is distinct from a **plan revision**: an attempt pursues an application outcome; drift refreshes can revise its plan. A new attempt is an explicit retry following an unsuccessful candidate or execution attempt. Plan versions remain unique across the job.

## Final outcomes

A terminal handler submits a candidate result; that alone does not complete the job. JobContext records the Fidelity Checker’s verdict for that candidate and applies the configured budget/completion rules.

- `completed`: accepted final output and required checks satisfied.
- `failed`: execution or orchestration failed without an approved recovery, or the candidate fails the fidelity requirement while automatic additional runs are deferred.
- `cancelled`: cancellation was requested and applied.
- `infeasible`: admission or planning determines that no plan can meet the requested constraints within the allowed work/budget; a failed fidelity verdict alone does not establish this.

While step 10 (additional runs) is deferred, an unsuccessful fidelity verdict ends the attempt and job as `failed`, retaining both the verdict and candidate result so the user can inspect what was achieved. The attempt model supports future retry policy in the Preprocessor/technique without requiring it now. Late reports may still update accounting after termination, but must never restart callbacks or change the selected final output. Termination stops only pending tasks (queued ones are cancelled, dispatched ones get cancellation requests); completed work and its artifacts, including the retained candidate, stay usable.

## Proposed implementation increments

1. Ownership and registration.
2. Result and artifact acceptance.
3. Continuation and supersession lifecycle.
4. Accounting, attempts, and finalization.

These responsibilities fit inside JobContext with small supporting state records; they do not require a new orchestration layer.
