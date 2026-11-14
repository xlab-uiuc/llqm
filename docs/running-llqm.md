# Running LLQM end to end

This milestone runs one OpenQASM circuit, unmitigated, on a local noiseless Qiskit Aer simulator through the full LLQM task, result, and continuation path. It needs no IBM credentials and no network services.

## Quick start

From the repository root, with the dependencies in `requirements.txt` installed (Qiskit 2.3 and Qiskit Aer 0.17 are the ones used):

```sh
python -m llqm run qem_profiler/experiments/vqe_n4.qasm --shots 4096 --seed 1234
```

After `pip install -e .` the same command is available as `llqm run ...`.

The command prints a JSON job summary and exits with status 0 when the job is `completed`, and 1 otherwise. Add `--output summary.json` to also write the summary to a file.

| Option | Meaning |
| --- | --- |
| `--shots N` | Shots for the single sampling task (default 1024). |
| `--seed S` | Seed for both transpilation and simulator sampling. Same seed, same counts. |
| `--optimization-level L` | Transpiler level 0 to 3 for the preparation task (default 0: basis translation only). |
| `--technique NAME` | Technique registry key (default `unmitigated`, the only one). |
| `--backend ID` | Quantum backend ID (default `aer`, the only one). |
| `--shot-budget N` | Maximum total shots for the job. Enforced. |
| `--fidelity-target F`, `--quantum-time-budget S`, `--classical-time-budget S`, `--memory-budget B` | Accepted on the command line but rejected at admission; see [Constraints](#constraints). |
| `--timeout S` | End the job as `cancelled` if it has not ended after S seconds. This bounds the outcome, not the command's run time: see [Failures and shutdown](#failures-and-shutdown). |
| `--log-level LEVEL` | Python logging level (default `WARNING`). |

From Python:

```python
from llqm.interface import describe_job, run_openqasm

job = run_openqasm("qem_profiler/experiments/vqe_n4.qasm", shots=4096, seed=1234)
counts = job.artifacts[job.outcome.candidate_artifact_id].data
```

For more control, use `llqm.master.LLQMMaster` directly (`submit`, `wait`, `shutdown`, or as a context manager).

## What the summary contains

- `status` and `reason`: the terminal `JobOutcome`. A successful run reads `completed` with the reason `no fidelity threshold requested; fidelity was not assessed`.
- `fidelity`: `assessed` is `false` and `passed` is `null` for this milestone. A completed job never implies that fidelity was measured.
- `final_artifact`: the candidate artifact (`kind: sampling_counts`). `data` maps bitstrings to counts. Keys have one character per program qubit, and the rightmost character is logical qubit 0 (Qiskit order). Counts sum to the shot count.
- `provenance`: the final artifact and its dependencies, newest first: the counts produced by the Aer task, then the sampling circuit produced by the local CPU task. Each entry names its producing task (with the `result_id`) or continuation (with the `run_id`).
- `tasks` and `continuation_runs`: every task with its type, bound backend, state, layout, configuration and result, and every handler invocation, each with timing and usage labelled `observed`, `estimated` or `unavailable`.
- `budgets`: the job ledger's assessment for each supplied budget.

## Execution path

```
OpenQASM file
  -> OpenQASMFrontend            Application (program kept unchanged)
  -> LLQMMaster.submit           JobContext
  -> Preprocessor                explicit selection, admission, technique start
  -> UnmitigatedSampling.start   CPU task "prepare_sampling_circuit" + its continuation
  -> Planner -> Executor -> LocalAdapter -> Results Queue -> Post-processor
  -> preparation continuation    stages the QPU task "sample" (bound to aer) + terminal continuation
  -> Planner -> Executor -> AerAdapter (one SamplerV2 job, one PUB) -> Results Queue -> Post-processor
  -> terminal continuation       checks counts, stages the final artifact as the candidate
  -> candidate_submitted event   FidelityChecker verdict -> JobContext.finalize -> JobOutcome
```

Responsibilities follow `docs/architectural_plan.md` and `docs/job-context-design.md`:

- **Preprocessor** (`orchestration/preprocessor.py`): classification is disabled, so the technique and quantum backend are the first entries of the application's `hints`. Admission collects every problem and ends the job as `infeasible` with all reasons.
- **Technique** (`techniques/unmitigated.py`): phases construct tasks and continuations. The preparation copies the program, binds parameters, transpiles it for the backend's target, and measures each logical qubit into a new `meas` register using the final layout. If the program already has a register named `meas`, the first free name of `meas_1`, `meas_2`, ... is used instead; the task's `layout` records the name. The QPU task is created by the preparation continuation, not up front.
- **Task queues** (`orchestration/task_queue.py`): a view over each JobContext's ready queues, with no second readiness state. They record when work became ready (for the observed LLQM queue wait) and wake the Planner.
- **Planner** (`orchestration/planner.py`): first in, first out across jobs, bounded by each adapter's concurrency. QPU tasks run only on their bound backend. Each dispatch reserves expected usage through `JobContext.dispatch`.
- **Executor** (`orchestration/executor.py`): one submission per task through the adapter. Adapters wait on their own threads, so a slow backend blocks neither dispatch nor post-processing. Completion, failure and cancellation all become a `TaskResult`.
- **Post-processor** (`orchestration/postprocessor.py`): records results, wraps declared outputs in artifacts, publishes them, claims and invokes continuations outside the job lock, and reports a `ContinuationRun` for each invocation. Handler outputs and new work stay staged until that run is accepted. When a technique recovers a blocked continuation, the master queues an advance request behind the results, so a replacement whose inputs are already published is still invoked on the Post-processor's thread.
- **LLQMMaster** (`master.py`): owns the services, runs the Planner and Post-processor listeners, and routes job events: blocked continuations to the Preprocessor, candidates to completion, cancellation requests to the Executor. If handling one event raises, the job ends as `failed` with that error and the remaining events are still routed. A job left with nothing to run, no pending recovery and no submitted candidate is ended as `failed` rather than left waiting forever. `wait()` also checks the job's status, so it returns as soon as the job has ended.

## Supported inputs

- **Formats:** OpenQASM 2 (with `qelib1.inc`) and OpenQASM 3. For an OpenQASM 2 file, includes are found in the working directory and then next to the file, as with `qiskit.qasm2.load`. OpenQASM 3 needs the optional `qiskit-qasm3-import` package; without it the frontend reports that clearly.
- **Programs:** unitary circuits without classical bits, measurements, resets or control flow. LLQM adds the computational-basis measurements itself, on a copy. Circuits that already measure are rejected for now.
- **Parameters:** free parameters must all be bound by name through `Application.parameters` (Python API only).
- **Workload:** sampling only. Applications with observables are rejected.
- **Selection:** technique `unmitigated` and backend `aer` (noiseless, `method="automatic"`), selected explicitly.

## Constraints

| Constraint | Behavior |
| --- | --- |
| `shot_budget` | Supported. Admission rejects a plan whose requested shots exceed it, and the Planner's dispatch reservation is checked against the job ledger, so a QPU task that would overrun is never submitted. Consumed shots are recorded as observed. |
| `fidelity_target` | Rejected as `infeasible`: no fidelity estimator exists yet, so the target could not be checked. |
| `quantum_time_budget_s` | Rejected on Aer: a simulator reports no physical QPU time. A backend advertising `usage.quantum_time` would pass this check. |
| `classical_time_budget_s` | Rejected: CPU time of local tasks, handlers and simulation is not attributed yet. |
| `memory_budget_bytes` | Rejected: no job memory telemetry is collected. |

No supplied budget is silently ignored: each one is either enforced or rejected at admission.

## Usage and timing labels

| Record | Observed | Unavailable |
| --- | --- | --- |
| Aer sampling task | consumed shots, execution wall time, LLQM and backend queue waits | quantum time (a simulator uses no QPU), CPU time (simulator threads are not attributable), memory |
| Local preparation task | execution wall time, LLQM and backend queue waits | CPU time, memory |
| Continuation runs | wall time, wait from input readiness to invocation | CPU time, memory |

Simulator wall time is reported only as execution time, never as quantum time. Where the calling thread's CPU time was measured, it appears in `metadata` as a labelled lower bound and is not counted as usage. No calibration snapshot is recorded for the noiseless simulator.

## Failures and shutdown

A technique that finishes all of its work without ever submitting a candidate ends the job as `failed` with the reason `technique finished all its work without submitting a candidate result`.


A failed preparation, a failed submission, a failed Aer execution, a rejected result, or a handler that raises blocks the affected continuation. Automatic retries are deferred, so the Preprocessor ends the job as `failed` with the original cause in the reason, for example:

```
sample blocked with no recovery (automatic retries are deferred): sample task <id> failed on aer: RuntimeError: ...
```

`LLQMMaster.shutdown()` cancels unfinished jobs (`cancelled`, reason `runtime shutdown`), stops dispatch, cancels queued backend work, lets running submissions finish, drains the Results Queue so their usage is still recorded, and joins the listener threads.

A timeout behaves the same way. When `--timeout` (or `timeout=` in `run_openqasm`) expires, the job ends as `cancelled` with the reason `not finished within S s`, and queued work is cancelled. A submission already running on a backend cannot be interrupted: an Aer simulation in progress runs to completion, and the command returns only after it finishes, with its usage recorded. On a long simulation the command can therefore take noticeably longer than S seconds.

## Changes to existing core contracts

These are small and backward compatible; the existing core tests pass unchanged.

1. **`JobContext.stage_continuation(..., candidate_artifact_id=)`**: a terminal handler names one of its staged artifacts as the job's candidate. It is announced with a `candidate_submitted` event only when the run is accepted, so a failed or superseded handler can never submit one. This implements "a terminal handler submits a candidate result; that alone does not complete the job" without the Post-processor interpreting technique phases.
2. **`JobContext.staged_artifact_ids(claim)`**: a read-only accessor so the Post-processor can list a handler's staged artifacts in its `ContinuationRun`, which `finish_continuation` requires to match exactly.
3. **`JobContext.finalize(fidelity_passed=None)`**: records that no fidelity threshold was requested and nothing was assessed. It is allowed only when the application has no `fidelity_target`, and `JobOutcome.fidelity_passed` stays `None`. Previously only a boolean was accepted, which would have forced a fabricated "passed" verdict.
4. **`BudgetAdmissionError(ValueError)`**: raised by `dispatch` and `claim_continuation` when budgets refuse a reservation, naming the budget. The Planner uses it to end a job as `infeasible` instead of mistaking a budget refusal for a task that stopped being dispatchable.

5. **`JobContext.is_stalled()`**: true when an active job has no usable queued or dispatched task, no waiting or claimed continuation, no pending recovery and no submitted candidate. It is evaluated under the job lock, so the runtime can end such a job without racing the handling of a just-submitted candidate.

## Deferred

Error mitigation (ZNE, PEC, PNA, TREX), optimization loops such as VQE, classification and automatic technique or backend ranking, layout selection as a separate decision task, real IBM hardware, noisy simulation, GPU execution, observable estimation, programs with their own measurements, fidelity estimation, adaptive profiling and the Profiler, drift detection and recovery, automatic retries, and CPU-time or memory accounting.

## Tests

```sh
python -m pytest            # whole suite
python -m pytest -m aer     # only the end-to-end Aer runs
```

`tests/integration/test_aer_pipeline.py` runs the real circuit on Aer: success with provenance and usage labels, agreement with the exact output distribution, the continuation-created QPU task (stepping the components by hand), preparation, submission, execution and handler failures, a technique that never submits a candidate, a failure while routing an event, a program that already uses the `meas` register name, shot-budget admission and dispatch refusal, rejection of unsupported requirements, shutdown, and the documented command.
