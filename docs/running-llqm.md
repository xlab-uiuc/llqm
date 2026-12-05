# Running LLQM

LLQM runs a quantum program through its task, result, and continuation path: a frontend builds an Application, the Preprocessor admits it and makes decisions, a technique creates CPU and QPU tasks, the Planner and Executor dispatch them to backend adapters, and the Post-processor publishes artifacts, invokes continuations, records profiling observations, and finalizes the job with the Fidelity Checker's verdict. Local runs need no IBM credentials and no network.

Install from the repository root with `python -m pip install -e .` for local Qiskit/Aer execution, or `python -m pip install -e '.[all]'` for the integrations used throughout this guide. Dependencies and individual extras are declared in `pyproject.toml`; `requirements.txt` retains the legacy environment snapshot. See [installation](../README.md#installation). The commands below also work as `python -m llqm ...`.

For a small example independent of legacy fixtures, start with [the Bell quickstart](../examples/README.md). Larger examples below use research fixtures from the checkout. See [current limitations](#limitations) before relying on experiment configuration or strict budget guarantees.

## Quick start

```sh
# One program, one technique, simulated on the fake snapshot of ibm_fez (no credentials needed).
llqm run qem_profiler/experiments/vqe_n4.qasm --technique zne --backend-name ibm_fez

# Every program listed in a path file with three techniques on two backends, three times each, profiled.
llqm batch --path-file qem_profiler/experiments/programs.txt --technique unmitigated zne pna \
    --backend-name ibm_fez ibm_marrakesh --repetitions 3 --profile

# IBM Runtime mitigation on the real QPU, with a named key from the key file.
llqm run qem_profiler/experiments/vqe_n4.qasm --technique zne-ibm --backend-name ibm_fez --real --api-key lab
```

From Python:

```python
from llqm.applications.workloads import mirror_application, qasm_benchmark
from llqm.backends.ibm.aer import AerAdapter
from llqm.backends.local import LocalAdapter
from llqm.core import Hints
from llqm.master import LLQMMaster

app = mirror_application(qasm_benchmark("qem_profiler/experiments/vqe_n4.qasm",
                                        hints=Hints(techniques=("pna",), backends=("dev",))))
with LLQMMaster(backends=[LocalAdapter(), AerAdapter(backend_id="dev", device="fake_fez")]) as master:
    job = master.run(app, technique_options={"shots": 4096, "num_terms_to_measure": 500}, timeout=600)
estimate = job.artifacts[job.outcome.candidate_artifact_id].data   # values, std_errors, raw_values, ...
```

`llqm.core.job.describe_job(job)` returns the JSON summary written for each run: outcome, fidelity assessment, final artifact, provenance, every task and handler run with labelled timing and usage, and budget assessments.

## Commands

The command line mirrors `qem_profiler/scripts/experiments/motivational_exp.py`. `llqm run SOURCE` runs one program with one technique on one backend; `llqm batch` runs every program with every technique on every backend. Both always mirror the program (U then U⁻¹, average-Z observable, reference 1.0), use 4096 shots, and write an experiment directory (see [Experiments](#experiments)) under a timestamped directory in `--output-dir`. They print a status count and exit 0 when every job completed, 1 otherwise, and 2 on invalid arguments.

| Option | Meaning |
| --- | --- |
| `--technique NAME` | one for `run`, one or more for `batch`; each name is a fixed configuration (table below) |
| `--backend-name NAME` | IBM backend; one (required) for `run`, one or more for `batch` (default `ibm_kingston ibm_fez ibm_marrakesh`) |
| `--real` | run on the QPU; otherwise on an Aer simulator with the backend's fake snapshot (`ibm_fez` → `fake_fez`), not its live noise. A named backend with no snapshot in the installed qiskit-ibm-runtime is rejected; a default one (currently `ibm_kingston`) is skipped with a warning |
| `--api-file FILE`, `--api-key NAME` | key file for `--real` (default `apikey.json` at the repository root) and the key's name under `_all_keys` (default: its top-level `apikey`) |
| `--optimization` | transpile at optimization level 3 instead of 0; rejected with `zne` and `zne-optimized` |
| `--profile` | sample psutil and `perf` telemetry over the whole run; does not change any configuration |
| `--output-dir DIR` | default `~/data/motivational_experiments` |
| `--verbose` | log at INFO instead of WARNING |
| `batch`: `SOURCE...`, `--qasm-path DIR`, `--path-file FILE` | programs: files, a directory searched recursively, and a list of paths relative to the list's directory; programs must have distinct file names |
| `batch`: `--repetitions N` | repeat every combination N times (default 1) |

| Name | Runs |
| --- | --- |
| `unmitigated` | `unmitigated` |
| `measurement-mitigated` | `ibm_estimator`, TREX (`--real` only) |
| `zne`, `zne-optimized` | `zne`, scales 1, 3, 5, 7, four extrapolators; global and random folding in barrier mode, or global folding pipelined |
| `zne-ibm` | `ibm_estimator` ZNE, noise factors 1, 3, 5, 7 (`--real` only) |
| `pec`, `pec-optimized` | `pec`, local-depolarizing model, exactly 100 or 32 samples, barrier mode, sampling in 32 worker processes |
| `pec-ibm` | `ibm_estimator` PEC, maximum overhead 100 (`--real` only) |
| `pna`, `pna-optimized`, `pna-post` | `pna` with 10,000 error and observable terms; 500 measured terms, plus tiered shots and 16 propagation processes for `-optimized`; the `post` variant |
| `sqd` | `sqd` |

The presets are in `TECHNIQUE_PRESETS` in `llqm/interface.py`. `llqm.experiments.runner.run_experiment(spec)` runs any other specification from Python.

## Inputs

- **Frontends:** OpenQASM 2 and 3 (`frontends/openqasm.py`) and Qiskit circuits (`frontends/qiskit.py`); `FrontendRegistry` picks one by input type. The program is copied and never modified.
- **Observables:** `SparsePauliOp`, `Pauli`, label strings, or `{label: coefficient}` mappings, with real coefficients, on the program's qubits (rightmost character is qubit 0).
- **References:** `ideal_expectation_values` and `ideal_bitstring` are supplied by the caller or by `applications/workloads.py` (`mirror_application`, `with_exact_references`), which records the reference source in `metadata["reference"]`.
- **Workloads:** `qasm_benchmark(path)` (average-Z observable, never mirrored implicitly), `trotter_circuit` and `trotter_application` (the legacy kicked-Ising circuit), `mirror_application`.

## Techniques

All circuit techniques accept `shots` (per measured circuit), `seed`, `optimization_level`, `initial_layout`, `process_isolation` (run CPU tasks in isolated processes), and, where stated, `twirling` (`{"num_twirls", "strategy", "seed"}`, shots split exactly across randomizations).

| Technique         | What it does                                                                                                                                                                                              | Main options                                                                                                                                                    |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `unmitigated`   | sampling, or sampling-based estimation with one QPU task per measurement basis                                                                                                                            | `twirling`                                                                                                                                                    |
| `zne`           | Mitiq folding (global, random with trials) at level-0 compilation, extrapolation (linear, polynomial, exponential, Richardson); the first method and extrapolator give the value, all others are recorded | `scale_factors`, `folding_methods`, `num_trials`, `extrapolators`, `polynomial_order`, `mode` (`pipelined`/`barrier`)                           |
| `pec`           | Mitiq PEC on a calibration Pauli-Lindblad or local-depolarizing model; streaming sampling tasks whose QPU tasks are reserved by the estimation fan-in                                                     | `noise_model`, `precision`, `max_num_samples`, `max_log10_gamma`, `samples_per_task`, `mode`                                                        |
| `pna`           | qiskit-addon-pna: `pre` (propagate, truncate, tier, measure) or `post` (measure the observable's bases, propagate concurrently, contract)                                                             | `variant`, `num_terms_to_measure`, `precision_tier_fractions`, `num_processes`, `batch_size`, `measured_qubits`, `measurement_plan`, `twirling` |
| `sqd`           | sample, project the Hamiltonian (the single observable) onto the sampled bitstrings, diagonalize                                                                                                          | `num_eigenvalues`, `return_eigenvectors`                                                                                                                    |
| `ibm_estimator` | provider-managed mitigation in one Runtime Estimator job (IBM hardware only)                                                                                                                              | `mitigation` (`none`, `trex`, `zne`, `pec`), `zne`, `pec`, `measure_mitigation`                                                                 |

Every estimate artifact (`kind: expectation_values`) holds `values`, `std_errors`, `raw_values` (the unmitigated baseline from the same job, whose executions are counted), and technique evidence (extrapolation curves; gamma and sample counts; propagated-term counts, truncated and uncovered 1-norms, tiers).

Process isolation and PNA propagation with `num_processes > 1` spawn worker processes, so scripts that use them need an `if __name__ == "__main__":` guard.

## Backends

| Kind        | Adapter            | Notes                                                                                                                                                                                     |
| ----------- | ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `local`   | `LocalAdapter`   | in-process CPU tasks; CPU time is a lower bound kept in metadata                                                                                                                          |
| `process` | `ProcessAdapter` | spawned workers, one task at a time: CPU time observed, peak memory observed unless the task spawned children                                                                             |
| `aer`     | `AerAdapter`     | noiseless; `device="fake_fez"` for a fake device's target, noise, and calibration snapshot; `noise_model=` for an explicit model; `recalibrate(error_scale=)` for drift experiments |
| `ibm`     | `IBMAdapter`     | Runtime sampler, estimator, and noise-learner jobs; provider cancellation; usage and calibration evidence (see below)                                                                     |

Aer reports no QPU time. IBM quantum time is observed only from the settled usage ledger; a pending ledger yields `bss.seconds` labelled estimated; otherwise unavailable. The IBM execution snapshot comes from a properties history query at the job's start time and is unknown if that fails. A simulator is never substituted for a requested hardware backend.

## Configuration

```toml
poll_interval_s = 0.05
observations_path = "observations.jsonl"
[[backends]]
id = "local"
kind = "local"
[[backends]]
id = "fez"
kind = "ibm"
backend_name = "ibm_fez"
token_env = "IBM_APIKEY"      # or token_file = "apikey.json", token_name = "..."
```

`LLQMMaster.from_config(load_config(path))` builds the runtime. Tokens are read when the backend is built and never stored in the configuration or job records.

## Constraints

| Constraint                                           | Behavior                                                                                                                                                                                                                                                                                                                                                     |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `fidelity_target`                                  | Assessed against the application's reference: `reference_agreement` (mirror score `max(0, 1 - \|v - r\| / \|r\|)`, lowest over observables) for estimates, `ideal_bitstring_probability` for sampling. Rejected without a reference, with a zero reference, and for SQD. The verdict, metric, reference source, value, and uncertainty are on the outcome. |
| `shot_budget`                                      | Admission compares the technique's planned (or upper-bound) shots; each QPU dispatch reserves its shots. Rejected for PNA `pre` (shots depend on the propagated observable) and provider-managed mitigation (provider-added shots are unreported).                                                                                                         |
| `quantum_time_budget_s`                            | Needs a backend reporting QPU time (IBM). QPU tasks of such a job run one at a time and each is admitted only while observed usage is within the limit, so the last admitted task can overrun it; an observed overrun fails the job.                                                                                                                         |
| `classical_time_budget_s`, `memory_budget_bytes` | Rejected: continuation handlers run in-process, so their CPU time is only a lower bound, and no job-level concurrent memory telemetry exists.                                                                                                                                                                                                                |

## Decisions and drift

- **Layout and placement:** every admitted quantum backend among the job's viable backends gets a `layout_selection` CPU task running the master's layout policy (`LLQMMaster(layout_policy=...)`, `policy/layout.py`). Their results fan in to one `placement_selection` CPU task running the placement policy (`placement_policy=...`, `policy/placement.py`), which chooses the backend and layout; its continuation starts the technique there. Policies take their settings in their constructor and decide for themselves whether to consult the application's hints. Built-ins: `TranspilerLayout` (the default; imposes no layout, so the transpiler chooses), `EspLayout(strategy, ...)` (scores candidate placements by routed log ESP from the backend's calibration, `techniques/layout.py`, optionally capped by the noise model's overhead with `max_log10_gamma`; backends without calibration are not admitted), and `BestPlacement` (the default; the highest log ESP, then backend hint order). `run_program(layout=..., layout_options=...)` and an experiment run's `layout`/`layout_options` build an `EspLayout`. No acceptable layout makes the job infeasible.
- **Configuration:** `master.run(app, configuration_model=model)` selects technique options from a `ConfigurationModel` (`profiler/models.py`) only when its basis (circuit fingerprint, backend, technique, layout, calibration) matches; otherwise the job is infeasible.
- **Drift Gate:** before dispatching a QPU task, the gate compares its planned calibration with the backend's current snapshot (and `valid_until`, and optionally age) and expires stale evidence through JobContext. A disagreement found after execution blocks the common-snapshot group. Either case refreshes the attempt (at most `max_refreshes`, default 1): the attempt ends, a new one re-runs layout and placement selection and the technique against the current calibration, and the discarded work's cost stays in the ledger.

## Profiling and telemetry

The Profiler (`profiler/profile.py`) records one JSON observation per task result, handler run, and job outcome: application, stage, technique and implementation, configuration, backend, layout, planned and execution snapshots, circuit features, status and disposition, timing (LLQM queue wait, backend queue wait, execution) and usage, each labelled observed, estimated, or unavailable. Failed and discarded reports are observed too; duplicates are not. `RunTelemetry` (`telemetry.py`) samples a whole run from a separate process: psutil process-tree and system metrics, `perf stat` counters, and `nvidia-smi` device metrics, each tagged with its scope; unavailable collectors are reported with their reason. Telemetry describes the run and is never charged to individual tasks.

## Experiments

`run_experiment(spec)`, which `llqm run` and `llqm batch` build a specification for, runs a specification (see `llqm/experiments/runner.py` and `examples/experiments/`): workloads (QASM files or Trotter circuits, explicit mirroring, references, targets) times runs (technique, backend, options, `grid` sweeps, `layout`, `model` building, `drift` injection, `max_refreshes`), each repeated as independent jobs with derived seeds. Outputs: per-run JSON summaries, `summary.csv`/`summary.json` (values, references, scores, shots, QPU tasks, quantum and classical time, per-stage execution time), `observations.jsonl`, configuration models, and telemetry. A run entry that raises (for example an unreadable program) becomes a row with status `error` and the exception as its reason, and the remaining entries still run; the summary is written even when the experiment is interrupted. The [migration guide](../qem_profiler/docs/migration-guide.md) maps the legacy experiment scripts to specifications.

## Tests

```sh
python -m pytest            # whole suite (offline: local CPU, Aer, fake devices, mocked IBM Runtime)
python -m pytest -m aer     # only the end-to-end Aer runs
```

No test submits hardware jobs or needs credentials. Live IBM hardware validation is pending (see [capability and validation report](../qem_profiler/docs/parity-progress.md)).

## Changes to core contracts

Earlier milestone changes (candidate submission, staged artifact IDs, `finalize(fidelity_passed=None)`, `BudgetAdmissionError`, `is_stalled`) remain. This work added:

1. `JobOutcome.fidelity_assessment` and `JobContext.finalize(assessment=)`: the checker's JSON evidence is kept on the outcome.
2. Common-snapshot checks compare QPU members only; classical members have no execution calibration.
3. `ExecutionReport.execution_calibration_snapshot`: the Executor registers a reported execution snapshot with the job before the result is accepted.
4. `BackendAdapter.calibration_snapshot()` and `BackendAdapter.cancel(task_id)`, with `ExecutionCancelled` reported as a cancelled result; `PooledAdapter` keeps a provider-measured queue wait.
5. `TechniqueContext.calibration_snapshot_id` and `initial_layout`; `Technique.planned_shots(application)`.
6. An observed budget overrun found at dispatch or claim time fails the job; a projected one is infeasible.

## Limitations

- Experiment workloads currently forward only `fidelity_target` and `shot_budget` into application constraints; supplied time and memory limits are silently omitted by the experiment runner.
- Experiment configuration models currently record `layout=None`. Combining `model` with explicit layout selection, as in `end_to_end.toml`, can fail with `configuration model basis does not match this job: layout`. The runner also ignores a supplied `model.tolerance` and selection uses the default 0.01.
- The drift-injection timer is not cancelled when a job finishes. A long delay can recalibrate the backend after completion, so `drift_applied_at` alone does not show that the job experienced drift.
- Completion currently permits uncertain budget evidence and states the uncertainty in the outcome reason. An observed overrun still fails the job; see [JobContext's accounting policy](job-context-design.md#budget-accounting-and-attempts).
- PEC and PNA use calibration-derived noise models; the IBM adapter offers a noise-learner task, but scheduling it inside PEC/PNA (learned models) is not implemented and is rejected at admission.
- Drift recovery refreshes the whole attempt; all of a job's work is planned against the calibration, so no part of it is reused after a refresh.
- Each QPU task is one provider job with one circuit, so multi-basis techniques submit more jobs than the legacy single-job PNA (post) variant.
- Classical time and memory budgets are rejected (see [Constraints](#constraints)).
- The OpenQASM 2 legacy gate interpretation is unchanged (accepted limitation).
