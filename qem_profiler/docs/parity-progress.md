# qem_profiler parity: progress record

This file records what has been completed, what remains, and the validation results for each increment of the [implementation plan](../../docs/archive/implementation-plan.md). Row numbers refer to the plan's [capability checklist](../../docs/archive/implementation-plan.md#capability-checklist).

The increment labels below record implementation progress, not full parity or hardware certification. The remaining gaps at the end of this file still apply. See [current runtime limitations](../../docs/running-llqm.md#limitations) for later review findings and the [issue tracker](https://github.com/xlab-uiuc/llqm/issues) for follow-up work.

## Increment status

| Increment | Status | Validation |
| --- | --- | --- |
| 0. Plan review and capability checklist | done | reviewed against code, scripts, papers, slides |
| 1. Configuration, input, workload preparation | done | `tests/frontends`, `tests/applications`, `tests/test_config.py` |
| 2. Observable estimation and noisy local execution | done | `tests/techniques/test_estimation.py`, `tests/integration/test_estimation_pipeline.py` |
| 3. Profiling, telemetry, quality assessment | done | `tests/integration/test_profiling.py`, `tests/backends/test_process.py`, `tests/test_telemetry.py`, fidelity tests in the estimation pipeline |
| 4. ZNE | done | `tests/techniques/test_zne.py` |
| 5. Noise artifacts, twirling, PEC | done | `tests/techniques/test_noise.py`, `test_pec.py`, `test_twirling.py` |
| 6. PNA variants | done | `tests/techniques/test_pna.py` (exact density-matrix reference) |
| 7. IBM hardware and provider-managed techniques | done offline; hardware pending | `tests/backends/test_ibm.py` (mocked Runtime primitives) |
| 8. SQD | done | `tests/techniques/test_sqd.py` (direct subspace diagonalization) |
| 9. Layout/configuration decisions and drift recovery | done | `tests/techniques/test_layout.py`, `tests/integration/test_decisions_and_drift.py` |
| 10. Experiment and reporting parity | done (live hardware pending) | `tests/experiments/test_runner.py`, offline suite run |

## Log

- 2026-11-14: baseline suite 413 passed, 1 skipped. Plan reviewed; corrections and checklist added.
- 2026-11-14: increments 1 to 10 implemented.
- 2026-11-14: independent review found 7 defects, all fixed with regression tests: IBM snapshots now carry the refreshed calibration's own target (and history targets for execution snapshots); validity/age drift with no newer calibration ends the job as infeasible; a crashed process worker no longer breaks later tasks; IBM cancellation requested during submission is applied; PNA tiers keep at least one shot per randomization; uncertain (not exceeded) budget evidence completes the job with the uncertainty stated; identity-only observables are rejected at admission.
- 2026-11-14: full suite 496 passed, 1 skipped (OpenQASM 3 import test: `qiskit-qasm3-import` is not installed). No hardware jobs, no credentials.
- 2026-11-14: representative offline suite (`examples/experiments/offline_suite.toml`, mirrored vqe_n4 on fake_manila): 7 jobs completed. Mirror values: unmitigated 0.714; ZNE linear 0.763 (pipelined) and 0.775 (barrier) from raw 0.716/0.725; PEC local depolarizing 1.056 (score 0.944, 101 QPU tasks, 413,696 shots); PNA pre 0.932 (335,872 shots), PNA pre optimized 0.928 (16,760 shots), PNA post 0.922 (4,096 shots). 367 observations and 293 psutil telemetry samples exported. perf was not requested in that run.

## Capability status

Status: **validated** (implemented, tested offline), **pending hardware** (implemented, tested with mocked or recorded Runtime responses, never run on hardware), **replaced** (deliberately different, see the plan's corrections), **gap** (not implemented), **not required** (legacy stub or broken). Commands assume the repository root.

| # | Capability | Status | Command or example | Validation |
| --- | --- | --- | --- | --- |
| 1 | QASM benchmark input | validated | `llqm run qem_profiler/experiments/vqe_n4.qasm --observable average_z` | `tests/applications/test_workloads.py` |
| 2 | Qiskit input, registry | validated | `QiskitFrontend().convert(circuit, observables=["ZZ"])` | `tests/frontends/test_qiskit.py` |
| 3 | Mirror transformation | replaced (explicit) | `--mirror`; `mirror_application(app)` | `test_workloads.py` |
| 4 | Trotter generator | validated | `trotter_application(4, steps=10)`; workload `{trotter = {num_qubits = 4}}` | `test_workloads.py` |
| 5 | Runtime configuration, key files | validated | `llqm run ... --config runtime.toml` | `tests/test_config.py` |
| 6 | Ideal Aer | validated | `llqm run ... --backend aer` | `tests/integration/test_aer_pipeline.py` |
| 7 | Fake-device noisy simulation | validated | `--device fake_fez`; `AerAdapter(device="fake_fez")` | `tests/integration/test_estimation_pipeline.py` |
| 8 | Explicit noise models | validated | `AerAdapter(noise_model=model.to_aer_noise_model())` | `tests/techniques/test_pec.py` |
| 9 | Explicit layouts | validated | `--technique-options '{"initial_layout": [4, 2, 3]}'` | `test_estimation_pipeline.py` |
| 10 | Calibration records | validated | `job.snapshots`, `TaskResult.execution_calibration_snapshot_id` | `test_estimation_pipeline.py`, `tests/backends/test_ibm.py` |
| 11 | Observable estimation | validated | `--observable ZZII --reference statevector` | `tests/techniques/test_estimation.py` (exact references, permuted layout) |
| 12 | Unmitigated baseline | validated | `--technique unmitigated` | estimation pipeline tests |
| 13 | CWA/ESP layout metrics | validated | `layout_error_metrics(target, compiled)` | `tests/techniques/test_layout.py` (hand computation) |
| 14 | Phase timings | validated | observations by `stage`; `summary.csv` `stage_times` | `tests/integration/test_profiling.py` |
| 15 | psutil collector | validated | `[telemetry] enabled = true` | `tests/test_telemetry.py` |
| 16 | perf counters | validated where permitted | `[telemetry] perf = true` | `tests/test_telemetry.py` (skips when perf is unavailable) |
| 17 | nvidia-smi GPU collector | implemented, platform check pending | `NvidiaSmiCollector()` in `RunTelemetry` | unavailability path tested; device sampling not tested |
| 18 | PCM, uProf, Grace SCF, Nsight | not ported | none | tools absent here; Nsight traced `sleep` in legacy |
| 19 | Per-task CPU time and memory | validated | `process_isolation = true` with a `process` backend | `tests/backends/test_process.py` |
| 20 | Mirror fidelity score | replaced (no fabricated 0) | `--mirror --fidelity-target 0.5` | `test_estimation_pipeline.py` |
| 21 | ZNE (Mitiq) | replaced (no oracle selection) | `--technique zne --technique-options '{"folding_methods": ["global", "random"]}'` | `tests/techniques/test_zne.py` |
| 22 | ZNE pipelined/barrier | validated | `{"mode": "pipelined"}` / `{"mode": "barrier"}` | `test_zne.py` (stepped dispatch) |
| 23 | Pauli-Lindblad model | validated | `build_pauli_lindblad_model(target, compiled)` | `tests/techniques/test_noise.py` |
| 24 | Local-depolarizing representations | validated | `{"noise_model": "local_depolarizing"}` | `test_noise.py` |
| 25 | PEC (Mitiq) | validated | `--technique pec --technique-options '{"max_num_samples": 300}'` | `test_pec.py` (unbiased on ground-truth noise) |
| 26 | PEC streaming, process sampling | validated | `{"mode": "pipelined", "process_isolation": true}` | `test_pec.py` (stepped streaming) |
| 27 | Pauli twirling | validated | `{"twirling": {"num_twirls": 4}}` | `tests/techniques/test_twirling.py`, shot conservation test |
| 28 | PNA pre | validated | `--technique pna --technique-options '{"num_terms_to_measure": 500}'` | `tests/techniques/test_pna.py` (exact density-matrix reference) |
| 29 | PNA optimized | validated | `{"precision_tier_fractions": [0.7, 0.2, 0.07], "num_processes": 4, "batch_size": 4}` | `test_pna.py` (tier rule) |
| 30 | PNA post | validated | `{"variant": "post"}` | `test_pna.py` |
| 31 | IBM hardware execution | pending hardware | `kind = "ibm"` backend with `token_env` | `tests/backends/test_ibm.py` (mocked success, failures, cancellation, late usage) |
| 32 | IBM ZNE/PEC/TREX | pending hardware | `--technique ibm_estimator --technique-options '{"mitigation": "trex"}'` | `test_ibm.py` (option mapping, result conversion) |
| 33 | Learned noise model | gap for PEC/PNA; adapter interface pending hardware | `qiskit.noise_learner` task type | interface implemented in `IBMAdapter`; PEC/PNA scheduling not implemented and rejected at admission |
| 34 | QPU usage evidence | replaced (no relabelled fallback) | `TaskResult.usage.quantum_time_s` | `test_ibm.py` (settled, pending, missing) |
| 35 | SQD | replaced (computed energies) | `--technique sqd --observable ...` | `tests/techniques/test_sqd.py` |
| 36 | Patch growth, routed scoring | validated | `select_layout(program, target=..., strategy="esp_best")` | `test_layout.py` |
| 37 | Layout decision with overhead cap | validated | `--layout esp_best --layout-options '{"max_log10_gamma": 4}'` | `tests/integration/test_decisions_and_drift.py` |
| 38 | Cost-quality model and selection | API tested; experiment model-layout and tolerance gaps | `model = {...}` run, `master.run(app, configuration_model=model)` | `test_decisions_and_drift.py`, `tests/experiments/test_runner.py`; see current limitations |
| 39 | Configuration matrix | small checks passed; full matrix pending; calibration replay not ported | `llqm experiment examples/experiments/configuration_matrix.toml` | four reduced good/bad-layout runs completed; original 10-qubit workload exceeded the bounded check |
| 40 | Freshness experiment | recovery tested; injection timing gap | `drift = {after_s = 100, error_scale = 1.3}` | `test_decisions_and_drift.py`; small injected-drift run refreshed, but the timer can fire after job completion |
| 41 | End-to-end comparison | partial; model-selected stage fails layout compatibility | `llqm experiment examples/experiments/end_to_end.toml` | six of seven reduced runs completed; full experiment not validated |
| 42 | Sequential vs pipelined | validated | `grid = {mode = ["pipelined", "barrier"]}` | `test_runner.py` |
| 43 | Technique sweeps | validated | `llqm experiment examples/experiments/offline_suite.toml` | `test_runner.py`, offline suite run |
| 44 | Independent repetitions | validated | `repetitions = 3` | `test_runner.py` (distinct jobs and seeds) |
| 45 | Profile statistics | validated | `llqm telemetry-stats telemetry.csv` | `test_telemetry.py` |
| 46 | py-spy join | not ported | none | py-spy not installed |
| 47 | Backend stats, usage check | pending live run | `llqm ibm-stats ibm_fez --token-env IBM_APIKEY`; `llqm ibm-usage` | `tests/experiments/test_runner.py` (recorded properties) |
| 48 | Backend stats plots | not required | none | exploratory, no paper linkage |

## Remaining gaps

- The experiment runner drops workload time/memory constraints, ignores `model.tolerance`, records no concrete layout on generated models, and can inject drift after job completion. See [current limitations](../../docs/running-llqm.md#limitations).
- The latest bounded offline-suite check timed out during PEC. A reduced suite completed the other six jobs; this does not replace the earlier run record or establish a new full-suite pass.
- Learned (NoiseLearner) noise models are not scheduled by PEC or PNA (row 33).
- Live IBM hardware validation of rows 31, 32, 34, 47 has not been performed.
- Calibration replay from stored properties (configuration experiment) is not ported.
- GPU telemetry was not exercised on a device; PCM, uProf, Grace SCF, Nsight, and py-spy integrations are not ported.
