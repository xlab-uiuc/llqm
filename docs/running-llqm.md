# Running LLQM

LLQM runs a quantum program through its task, result, and continuation path: a frontend builds an Application, the Preprocessor admits it and makes decisions, a technique creates CPU and QPU tasks, the Planner and Executor dispatch them to backend adapters, and the Post-processor publishes artifacts, invokes continuations, records profiling observations, and finalizes the job with the Fidelity Checker's verdict. Local runs need no IBM credentials and no network.

Install from the repository root with `python -m pip install -e .` for local Qiskit/Aer execution, or `python -m pip install -e '.[all]'` for the integrations used throughout this guide. Dependencies and individual extras are declared in `pyproject.toml`; `requirements.txt` retains the legacy environment snapshot. See [installation](../README.md#installation). The commands below also work as `python -m llqm ...`.

For a small example independent of legacy fixtures, start with [the Bell quickstart](../examples/README.md). Larger examples below use research fixtures from the checkout. See [current limitations](#limitations) before relying on experiment configuration or strict budget guarantees.

## Quick start

```sh
# Unmitigated sampling on the noiseless simulator (the original path).
llqm run qem_profiler/experiments/vqe_n4.qasm --shots 4096 --seed 1234

# Mirror the program explicitly and estimate the average-Z observable with ZNE on a fake device,
# asking for the mirror score to reach 0.5.
llqm run qem_profiler/experiments/vqe_n4.qasm --mirror --technique zne --device fake_fez \
    --shots 4000 --seed 1 --fidelity-target 0.5 --observations observations.jsonl

# Estimate explicit Pauli observables with exact references.
llqm run qem_profiler/experiments/vqe_n4.qasm --observable ZZII --observable XXXX --reference statevector

# Run an experiment specification (sweeps, repetitions, models, telemetry).
llqm experiment examples/experiments/offline_suite.toml --output-dir out/suite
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

`llqm.interface.describe_job(job)` returns the JSON summary the command prints: outcome, fidelity assessment, final artifact, provenance, every task and handler run with labelled timing and usage, and budget assessments.

## Commands

`llqm run SOURCE` options:

| Option                                                    | Meaning                                                                                                                  |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `--technique`                                           | `unmitigated` (default), `zne`, `pec`, `pna`, `sqd`, `ibm_estimator`                                         |
| `--technique-options JSON`                              | technique options (see [Techniques](#techniques)); `--shots`, `--seed`, `--optimization-level` fill the common ones |
| `--backend ID`                                          | quantum backend (default `aer`, or `device` with `--device`)                                                       |
| `--device NAME`                                         | add a fake IBM device simulator named `device` (for example `fake_fez`); unknown names are rejected                  |
| `--config FILE`                                         | runtime configuration (JSON or TOML, see [Configuration](#configuration)) instead of the default backends                 |
| `--observable LABEL`                                    | Pauli label to estimate (repeatable) or `average_z`; omit for sampling                                                 |
| `--mirror`                                              | run U then U⁻¹ with the average-Z observable and its exact reference 1.0                                               |
| `--reference statevector`                               | attach exact noiseless references (small programs)                                                                       |
| `--layout STRATEGY`, `--layout-options JSON`          | layout decision task: `esp_best`, `esp_worst`, `transpiler`                                                        |
| `--fidelity-target F`                                   | minimum reference agreement; requires a reference                                                                        |
| `--shot-budget N`, `--quantum-time-budget S`          | enforced budgets (see [Constraints](#constraints))                                                                        |
| `--observations FILE`                                   | write profiler observations (JSON lines)                                                                                 |
| `--timeout S`, `--output FILE`, `--log-level LEVEL` | as before                                                                                                                |

Other commands: `llqm experiment SPEC [--output-dir DIR] [--timeout S]`, `llqm telemetry-stats CSV`, and, with credentials, `llqm ibm-stats BACKEND... --token-env VAR` and `llqm ibm-usage --token-file FILE [--token-name NAME]`.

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

- **Layout:** a layout hint adds a `layout_selection` CPU task that scores candidate placements by routed log ESP from the backend's calibration (`techniques/layout.py`), optionally capped by the noise model's overhead (`max_log10_gamma`). Its continuation starts the technique on the selected layout. No acceptable layout makes the job infeasible.
- **Configuration:** `master.run(app, configuration_model=model)` selects technique options from a `ConfigurationModel` (`profiler/models.py`) only when its basis (circuit fingerprint, backend, technique, layout, calibration) matches; otherwise the job is infeasible.
- **Drift Gate:** before dispatching a QPU task, the gate compares its planned calibration with the backend's current snapshot (and `valid_until`, and optionally age) and expires stale evidence through JobContext. A disagreement found after execution blocks the common-snapshot group. Either case refreshes the attempt (at most `max_refreshes`, default 1): the attempt ends, a new one re-runs the layout decision and technique against the current calibration, and the discarded work's cost stays in the ledger.

## Profiling and telemetry

The Profiler (`profiler/profile.py`) records one JSON observation per task result, handler run, and job outcome: application, stage, technique and implementation, configuration, backend, layout, planned and execution snapshots, circuit features, status and disposition, timing (LLQM queue wait, backend queue wait, execution) and usage, each labelled observed, estimated, or unavailable. Failed and discarded reports are observed too; duplicates are not. `RunTelemetry` (`telemetry.py`) samples a whole run from a separate process: psutil process-tree and system metrics, `perf stat` counters, and `nvidia-smi` device metrics, each tagged with its scope; unavailable collectors are reported with their reason. Telemetry describes the run and is never charged to individual tasks.

## Experiments

`llqm experiment SPEC` runs a specification (see `llqm/experiments/runner.py` and `examples/experiments/`): workloads (QASM files or Trotter circuits, explicit mirroring, references, targets) times runs (technique, backend, options, `grid` sweeps, `layout`, `model` building, `drift` injection, `max_refreshes`), each repeated as independent jobs with derived seeds. Outputs: per-run JSON summaries, `summary.csv`/`summary.json` (values, references, scores, shots, QPU tasks, quantum and classical time, per-stage execution time), `observations.jsonl`, configuration models, and telemetry. The [migration guide](../qem_profiler/docs/migration-guide.md) maps the legacy experiment scripts to specifications.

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
