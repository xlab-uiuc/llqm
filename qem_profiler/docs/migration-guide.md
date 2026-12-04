# Migrating qem_profiler workflows to LLQM

This guide maps each legacy experiment workflow to an LLQM command or experiment specification. LLQM runs every execution as a task of a job, so results, usage, and provenance come from the job records and profiler observations rather than from per-script JSON files. Runtime code under `llqm` does not import `qem_profiler`.

Commands and code paths below assume the repository root as the working directory. See the [running guide](../../docs/running-llqm.md) and [current limitations](../../docs/running-llqm.md#limitations) for supported behavior; these workflow mappings do not establish that every full experiment has been validated.

## Concepts

| Legacy | LLQM |
| --- | --- |
| `ProblemConfig`, `QASMBenchmark`, `TrotterGenerator` | `applications/workloads.py`: `qasm_benchmark`, `trotter_application`, `mirror_application` (mirroring is explicit) |
| `BackendConfig(REAL_IBM / FAKE_IBM / AER_FROM_NOISE / IDEAL)` | runtime configuration backends: `ibm`, `aer` with `device=`, `aer` with `noise_model=`, `aer` |
| `TechniqueConfig(...)` + technique class `.run(problem)` | `Hints(techniques=(name,), backends=(id,))` + `technique_options` |
| `MitigatedResult.mitigated_value` / `raw_value` / `std_error` | final artifact `values`, `raw_values`, `std_errors` |
| `mitigated_fidelity` | `job.outcome.fidelity_assessment["score"]` (requires a reference and a `fidelity_target`; use `0.0` to assess without constraining) |
| `execution_time_milestones` | task and continuation timings by `stage` (observations, or `summary.csv` `stage_times`) |
| `quantum_usage_data` | `TaskResult.usage` per QPU task, with evidence labels |
| `ResourceProfiler` CSV | `RunTelemetry` (`telemetry.enabled` in a specification) |
| result JSON per technique | `runs/<workload>/<run>/*.json` and `summary.csv` |
| `--api-key`/`--api-file` | `token_env`, or `token_file` with `token_name`, in an `ibm` backend |

## Technique and option mapping

| Legacy class | LLQM technique and options |
| --- | --- |
| `NoMitigation` | `unmitigated` |
| `NoMitigation` + `REMConfig(QISKIT)` (TREX) | `ibm_estimator` with `mitigation = "trex"` (IBM hardware) |
| `ZNE_IBM` | `ibm_estimator` with `mitigation = "zne"`, `zne = {noise_factors, extrapolator}` |
| `PEC_IBM` | `ibm_estimator` with `mitigation = "pec"`, `pec = {max_overhead}` |
| `ZNE_Mitiq` | `zne` with `folding_methods = ["global", "random"]`, `extrapolators = [...]`, `mode = "barrier"` |
| `ZNE_MitiqOptimized` | `zne` with `folding_methods = ["global"]`, `mode = "pipelined"` (or `"barrier"` for profiled runs) |
| `PEC_Mitiq` | `pec` with `noise_model`, `max_num_samples`, `precision`, `mode = "barrier"` |
| `PEC_MitiqOptimized` | `pec` with `mode = "pipelined"`, `process_isolation = true`, `samples_per_task` |
| `PNA_Open` | `pna` with `variant = "pre"`, `num_terms_to_measure` |
| `PNA_OpenOptimized` | `pna` with `precision_tier_fractions = [0.7, 0.2, 0.07]`, `num_processes`, `batch_size` (batch above 1 is recorded as approximate) |
| `PNA_Open_Post` | `pna` with `variant = "post"`, `measured_qubits`, `measurement_plan`, `num_random_bases` |
| `SQD_IBM` | `sqd` with the Hamiltonian as the single observable |
| `Twirling_Samplomatic` | `twirling = {num_twirls, strategy, seed}` on `unmitigated` and `pna` |

## Workflows

### `motivational_exp.py`

`llqm run` and `llqm batch` take this script's arguments (see [Commands](../../docs/running-llqm.md#commands)):

```sh
llqm batch --path-file qem_profiler/experiments/programs.txt --technique zne pec pna --profile
```

- The provider and profiler flags combine into technique names: `--zne-runs --mitiq-runs` is `--technique zne`, `--zne-optimized-runs` is `zne-optimized`, `--zne-runs --ibm-runs` is `zne-ibm`, `--pna-post-runs` is `pna-post`, `--measurement-mitigated` is `measurement-mitigated`, and so on. Each name runs the legacy unprofiled configuration.
- `--profiler-runs` becomes `--profile`, which records telemetry (psutil and `perf`, not PCM) for the whole batch and no longer switches the optimized runs to their barrier configurations.
- Without `--real`, backends are simulated from fake snapshots (`ibm_fez` → `fake_fez`), not the live device's noise, and need no API key.
- `zne-ibm`, `pec-ibm`, and `measurement-mitigated` are rejected without `--real` instead of skipped; `--optimization` is rejected with `zne` and `zne-optimized`, which compile folds at level 0.
- Shots stay 4096. PEC draws exactly its legacy sample count, in worker processes.
- `--enable-pinning` (a no-op in the legacy script) is dropped. Results are LLQM job summaries and `summary.csv` rather than the legacy per-technique JSON files, and no stdout log file is written.

`examples/experiments/offline_suite.toml` is a hand-written specification of the simulation branches for `run_experiment`.

### `configuration_exp.py`

The good/bad layout by term budget by shots matrix is `examples/experiments/configuration_matrix.toml`: `layout = "esp_best"` and `"esp_worst"` with `max_log10_gamma`, and a `grid` over `num_terms_to_measure` and `shots`. Per-group shots replace total-budget allocation (`shots` is the per-basis count; tiers set per-tier counts). Calibration replay (`--calibration-from`) corresponds to an `aer` backend whose device is the replayed calibration; replay of arbitrary stored properties is not ported.

### `end_to_end_exp.py`

`examples/experiments/end_to_end.toml` covers baseline, basic (optimized PNA), basic plus layout, basic plus layout plus configuration (a `model` run: the grid is measured with the experiment's repetitions, a configuration model is built with its basis, and the selected configuration is run), and the freshness run (`drift = {after_s, error_scale}` recalibrates the simulated device while the job runs; the Drift Gate refreshes the attempt and counts the discarded preparation).

Differences: the model's basis must match the job (the legacy stale-model reuse after a layout change is refused), and a stale run cannot complete on stale evidence; it refreshes, or fails when `max_refreshes = 0`.

Current runner limitations: the generated model records no concrete layout, so the selected-layout/model combination fails its compatibility check. The drift timer may also fire after job completion. These issues must be resolved before the supplied end-to-end specification can serve as a validated comparison of all stages.

### Profiling utilities

| Legacy | LLQM |
| --- | --- |
| `plot_profiles.py` statistics | `llqm.telemetry.telemetry_stats(samples)` (missing counters stay null) |
| `join_pyspy.py` | not ported (py-spy is not installed; the join relies on a start-time heuristic) |
| `collect_ibm_qpu_stats.py` | `llqm.experiments.ibm_stats.backend_error_stats(service, backends)` and `write_rows` |
| `generate_plots.py` | not ported; `backend_error_stats` columns follow the legacy names |
| `check_quantum_usage.py` | `llqm.experiments.ibm_stats.instance_usage(service)` |

## Behavior changes

The [implementation plan](../../docs/archive/implementation-plan.md#review-findings-and-corrections) lists every legacy behavior LLQM deliberately does not reproduce. The ones that change numbers when comparing with legacy results:

- ZNE reports the primary extrapolation, not the one closest to the ideal value.
- Unmitigated baseline executions are counted in shots and time.
- PEC draws `ceil((gamma/precision)^2)` samples capped at `max_num_samples` (scripts passed a fixed 100 regardless of gamma).
- Twirling splits a fixed shot total across randomizations.
- SQD reports the lowest eigenvalue (`eigsh` with `which="SA"`).
- Mirror scores are assessed only against recorded references; a missing reference is never scored as 0.
