# LLQM implementation plan: qem_profiler parity

**Archived implementation plan.** This preserves the migration plan and its original starting point; it is not a description of the current implementation. Use the [running guide](../running-llqm.md) for current behavior.

Status: reviewed on 2026-11-14 against the LLQM code, `qem_profiler/src`, and the legacy experiment scripts. Corrections are listed under [Review findings and corrections](#review-findings-and-corrections), and progress is tracked in [parity-progress.md](../../qem_profiler/docs/parity-progress.md). This plan defines implementation increments; it does not change the agreed architecture or authorize hardware experiments.

## Objective and references

Make LLQM capable of running the implemented workloads, mitigation workflows, profiling, and experiments currently provided by `qem_profiler`, through LLQM's existing task, artifact, continuation, and JobContext interfaces.

The main references are:

- [Architecture](../architecture.md): modules, ownership, and control flow.
- [JobContext design](../job-context-design.md): lifecycle, fan-in, supersession, accounting, and recovery.
- LLQM paper (`papers/llqm-prep/sections/4-design.tex`) and slides (`papers/llqm_project_slides_files.pdf`): profiling-driven decisions and typed tasks.
- QEM paper (`papers/qem-prep/sections/design.tex`) and methodology (`papers/qem-prep/sections/methodology.tex`): characterization workflows and evaluation context.
- [Current running guide](../running-llqm.md): the implemented baseline and its limitations.
- `qem_profiler/src` and `qem_profiler/scripts`: reusable algorithms, collectors, and experiment behavior. These are references to inspect, not correctness specifications.

The `papers/` paths above are repository-root development references that may require local paper checkouts; they are not public documentation links or prerequisites for running LLQM.

Parity means supported behavior and comparable scientific results. It does not require preserving legacy class names, orchestration, file formats, or known inaccuracies. Runtime code under `llqm` should not import `qem_profiler`.

## Starting point

The core records and JobContext are implemented. A working path converts OpenQASM into an Application, runs a CPU preparation task, creates a bound Aer sampling task through a continuation, publishes artifacts, and returns a terminal outcome. Queues, dispatch, result processing, recovery-triggered continuation advancement, and explicit technique/backend selection exist.

The present path supports noiseless sampling and a shot budget. Observable estimation, noise, live hardware, profiling services, general fidelity assessment, and automatic selection remain to be implemented. The existing OpenQASM legacy gate interpretation is an accepted limitation for this work; changing it is outside this plan.

## Implementation rules

- Keep JobContext authoritative for registration, readiness, claims, validity, attempts, and accounting. Extend core contracts only when a concrete capability requires it, with a focused test and documentation update.
- Technique phases create tasks and continuations. Orchestration treats phase labels as opaque. Post-processing continues to own result collection and callback invocation.
- Tasks are created once their inputs exist. A continuation declares its complete fan-in set; reservations support members created later. Independent branches can advance independently.
- Each QPU task remains one provider submission. Provider-internal circuit expansion or mitigation must be identified as such; do not invent separate LLQM task observations for work the provider does not expose.
- Preserve observed, estimated, and unavailable evidence. Queue wait, execution duration, CPU/GPU consumption, and physical QPU usage remain distinct. A supplied constraint is enforced or explicitly rejected.
- Keep SDK payloads in operations/artifacts and descriptive information in JSON metadata. Secrets belong in runtime credential configuration and must not enter persisted job records.
- Reuse algorithmic routines after checking their assumptions. Scheduling belongs to LLQM; migrate legacy worker pools deliberately rather than nesting them invisibly inside technique pipelines.
- Update `pyproject.toml` and dependency declarations as each integration lands. Optional providers and platform-specific profilers should not prevent the basic local path from importing or running.

## Capability map

The following identifies source implementations to migrate and validate. A source file's presence does not establish that every mode works today.

| Capability | Legacy reference | LLQM destination | Increment |
| --- | --- | --- | --- |
| QASM benchmarks, Trotter programs, explicit mirror experiments | `workloads/benchmarks/qasm_bench.py`, `workloads/applications/trotter.py`, `workloads/applications/helpers.py` | `frontends`, `applications`, experiment utilities | 1, 10 |
| Sampling and observable results | `backends/base.py`, `backends/ibm.py`, `utils/helpers.py` | backend interfaces, unmitigated technique, artifacts | 2 |
| Ideal, fake-device, and device-derived noisy simulation | `backends/ibm.py` | `backends/ibm/aer.py` and backend configuration | 2 |
| CPU/GPU profiling and hardware counters | `profiler/*` | `telemetry.py`, `profiler`, local execution integration | 3, 10 |
| Quality/reference calculations | `workloads/applications/helpers.py`, `utils/helpers.py`, experiment scripts | `fidelity/checker.py`, explicit experiment references | 3 |
| Mitiq ZNE and optimized execution | `techniques/zne/mitiq.py`, `optimized_zne.py` | `techniques/zne` | 4 |
| PEC and noise representations | `techniques/pec/mitiq.py`, `optimized_mitiq.py`, `utils/noise/*` | `techniques/pec`, shared noise utilities | 5 |
| Pauli twirling | `techniques/twirling/samplomatic.py` | shared technique preparation utilities | 5 |
| PNA pre, optimized pre, and post variants | `techniques/pna/*` | `techniques/pna` | 6 |
| IBM execution, built-in ZNE/PEC, TREX/readout mitigation, learned noise | `backends/ibm.py`, provider technique implementations, noise utilities | IBM adapter and provider-specific technique paths | 7 |
| SQD sampling and subspace solve | `techniques/sqd/ibm.py` | `techniques/sqd`, classical solver tasks | 8 |
| Layout scoring and configuration models | `scripts/qubit_selection.py`, `scripts/experiments/configuration_exp.py`, `end_to_end_exp.py` | Preprocessor policies, Profiler, decision tasks | 9 |
| Freshness experiment and refresh | `scripts/experiments/end_to_end_exp.py` | Drift Gate, backend snapshots, technique recovery | 9 |
| Sweeps, comparisons, exports, plotting inputs | `scripts/experiments/*`, `scripts/collecting_stats/*` | LLQM experiment tooling and reporting | 10 |

Legacy VQE, QAOA, and SQD application generator files are currently TODOs. Executing supplied circuits from those families is in scope; implementing full application optimization loops is a separate extension. Enum entries for providers without an implementation do not count as parity requirements.

## Review findings and corrections

The capability map above was checked against the legacy implementations and the runnable experiment scripts (`motivational_exp.py`, `end_to_end_exp.py`, `configuration_exp.py`, `qubit_selection.py`, the profiler collectors, and the stats utilities). The following omissions and inconsistencies change what parity requires.

**Omissions in the capability map**

- Calibration-aware layout candidates and routed scoring live in `scripts/qubit_selection.py` (device error extraction, greedy patch growth, spanning-tree and sorted placements, routed CWA/ESP), not only in the experiment scripts. They are a reusable library and belong in increment 9.
- The configuration experiment's calibration replay (`--calibration-from`), preflight measurement plans, budget-equivalent term detection, and tiered shot allocation (`allocate_tier_shots`) are working capabilities missing from the map (increment 9/10).
- The end-to-end experiment's freshness study (wait, refetch calibration, refresh layout/noise model/observable, count discarded preparation) is the only drift experiment; the map lists it, but its configuration refresh is a no-op in legacy (see corrections).
- Backend statistics collection (`collect_ibm_qpu_stats.py`), usage checking (`check_quantum_usage.py`), and the profile post-processing tools (`plot_profiles.py`, `join_pyspy.py`) are runnable utilities (increment 10).
- The legacy unmitigated and TREX baselines measure observables through the provider Estimator; the sampling path alone does not cover provider-managed resilience options. A provider Estimator interface is needed for IBM-managed TREX, ZNE, and PEC only (increment 7).

**Not parity requirements** (stubs or broken in legacy): VQE/QAOA/SQD workload generators (empty files), Mitiq and CUDA-Q readout mitigation (raise), `--enable-pinning` and `CorePinner` (never used), `qem.slurm` and `docker/cl_entry.sh` (run a missing script), the missing program lists referenced by `full_experiments.sh`, the Nsight collector's CUDA traces (it traces `sleep`, not the workload), and the AMD uProf and Grace SCF collectors (never enabled). Twirling exists but no script enables it; it is ported as a working preparation option because PNA consumes it.

**Behavior corrections (legacy behavior that must not become a requirement)**

| Legacy behavior | LLQM requirement |
| --- | --- |
| ZNE (Mitiq) reports the extrapolation closest to the known ideal value 1.0 (best-of-N with the answer key). | The configured primary extrapolator gives the mitigated value; every other extrapolation is recorded. The ideal value never selects a result. |
| Unmitigated "raw" executions run by ZNE, PEC, and PNA are dropped from job IDs, shots, and QPU time. | Every execution is a task whose usage enters the job ledger, including baselines. |
| `QASMBenchmark` always mirrors; the config flag is ignored. | Mirroring is an explicit preparation (`mirror_application`) with recorded provenance. |
| An unknown fake backend silently falls back to FakeFez; `AER_FROM_NOISE` silently uses a fake device without credentials. | Unknown devices are rejected; the noise source is explicit configuration. |
| Pending IBM usage is replaced by `bss.seconds` or wall time and stored as billed `quantum_seconds`. | Provider-settled usage is observed; a fallback is labelled estimated; otherwise unavailable. |
| PEC (IBM) reports `max_overhead * shots` as executed circuits and shots; unmitigated reports Pauli-term counts as circuits. | Only provider-reported or counted executions are reported; provider-internal work stays unavailable unless reported. |
| SQD reports a placeholder value 0, fidelity 0, and `num_circuits_executed = shots`; its sparse solve uses `eigsh`'s default `which="LM"`, the largest-magnitude eigenvalue rather than the ground energy. | SQD returns the computed lowest eigenvalues (`which="SA"`), eigenvectors when requested, and solver diagnostics. |
| `fidelity_calculation` returns 0 when no reference exists. | No reference means no assessment; a requested target without a reference is rejected at admission. |
| PNA's overflow guard uses `exp(2 sum lambda)` (limit about 354); the addon's factor is `prod (1+e^{2 lambda})/2`, which overflows near `sum log(...) = 709.8`. | Check the addon's exact factor; report the PEC-style `gamma = exp(2 sum lambda)` separately as overhead evidence. |
| Optimized PNA's propagation batch size 4 changes the mitigating observable. | Batch size above 1 is recorded as an approximate configuration; equivalence with the reference variant is only claimed at batch 1. |
| PNA (pre) measures each randomization at the full shot budget, while PNA (post) splits it; legacy twirling is inconsistent. | Twirling splits a stated shot total exactly across randomizations. |
| Estimator `precision` sets shots implicitly (`1/precision^2`). | Precision tiers are converted to explicit per-basis shots, `ceil(1/precision^2)`, recorded on each QPU task. |
| The end-to-end freshness run reuses the stale configuration model even when the layout changes (`require_model_layout=False`), so the configuration refresh never changes anything. | A model whose layout or calibration basis differs from the current one cannot drive selection; the refresh rebuilds or explicitly falls back with the reason recorded. |
| Transpilation in `motivational_exp` is unseeded; folding re-transpiles each folded circuit at the requested optimization level, which can cancel folds at level 3. | Seeds are recorded per task; folded circuits are compiled at level 0 against a shared initial layout. |
| The PNA (post) variant submits every basis circuit in one Sampler job. | Each QPU task is one submission of one circuit (agreed architecture); the job count is higher and is reported as such. |
| Profiler collectors attribute process-tree and system-wide samples to whichever phase is open; perf's binary path is hard-coded; failed collectors silently emit empty columns. | Run-level telemetry is reported once with its scope (process tree, system, device) and evidence label; per-task CPU time is reported only for process-isolated tasks; unavailable collectors are reported as unavailable. |

**Decisions recorded by this review**

- Estimation path: sampling-based estimation with explicit bases and shots is the LLQM default for every LLQM-decomposed technique. The provider Estimator interface (`qiskit.estimator`) exists only for provider-managed IBM techniques; its shots are the provider's per-basis default shots, and consumed shots are reported only when the provider reports them. A shot budget cannot be enforced for provider-managed mitigation and is rejected for it.
- Layout metrics follow the legacy code and the QEM paper: CWA is the mean calibrated error over gate and measurement operations of the compiled circuit, and ESP is the product of their success probabilities. The LLQM paper's per-qubit/coupler formula is the same quantity grouped differently.
- The mirror score is `max(0, 1 - |M - M_ideal| / |M_ideal|)` with the raw estimate, its uncertainty, and the unbounded error retained. It is an experiment proxy, assessable only when the application carries an independent reference.
- Classical time and memory budgets stay rejected at admission: continuation handlers run in-process and their CPU time is only a lower bound, and no concurrent job memory telemetry exists. Per-task CPU time and peak memory are observed for process-isolated tasks.
- Drift policies are pluggable: a newer calibration snapshot (expiry), a `valid_until` bound, and a calibration-delta policy on the circuit's log-ESP and CWA. Recovery effort is bounded per job.
- Independent repetitions are separate jobs with derived seeds; aggregation happens in experiment tooling.

## Capability checklist

Status values: **implemented** (code and acceptance test pass), **pending hardware** (implemented, mock-tested, live run not performed), **replaced** (behavior deliberately changed, see corrections), **not required** (legacy stub/broken), **todo**. The current status of each row is kept in [parity-progress.md](../../qem_profiler/docs/parity-progress.md).

| # | Legacy capability (source) | Legacy state | LLQM destination | Acceptance check |
| --- | --- | --- | --- | --- |
| 1 | OpenQASM QASMBench input (`qasm_bench.py`) | working (always mirrors) | `frontends/openqasm.py`, `applications/workloads.qasm_benchmark` | file loads unchanged; average-Z observable attached; no implicit mirror |
| 2 | Qiskit circuit input | not in legacy runtime | `frontends/qiskit.py`, `frontends/registry.py` | same circuit via Qiskit and OpenQASM reaches sampling and estimation; input unchanged |
| 3 | Mirror transformation (`helpers.make_mirror_circuit`) | working | `applications/workloads.mirror_application` | U·U⁻¹ statevector is \|0…0⟩; reference source recorded |
| 4 | Kicked-Ising Trotter generator (`trotter.py`) | working, unused | `applications/workloads.trotter_circuit` | gate structure matches legacy; mirror reference exact |
| 5 | Runtime configuration, API key files (`config.py`, `load_api_key`) | working | `config.py` | JSON/TOML config builds backends; credentials never persisted |
| 6 | Ideal Aer backend | working | `backends/ibm/aer.py` | noiseless sampling path unchanged |
| 7 | Fake-device noisy simulation (`FAKE_IBM`, `AER_FROM_NOISE`) | working (silent fallback) | `backends/ibm/aer.py` (`device=`) | device target, noise and calibration snapshot from the fake device; unknown device rejected |
| 8 | Explicit noise models (PL model to Aer) | working | `backends/ibm/aer.py` (`noise_model=`) | reproducible under fixed seeds |
| 9 | Explicit layouts (`initial_layout`) | TODO in legacy transpiler; used by experiment scripts | technique option `initial_layout` | compiled circuit uses requested physical qubits |
| 10 | Calibration records (properties per job) | working | `CalibrationSnapshot` from adapters; execution snapshot registration | planned and execution snapshot IDs recorded; no fabricated snapshots |
| 11 | Observable estimation (Estimator) | working | `techniques/estimation.py`, unmitigated technique | X/Y/Z and multi-term observables match exact values within statistical tolerance on a nontrivial layout |
| 12 | Unmitigated baseline (`NoMitigation`) | working | `techniques/unmitigated.py` | counts and estimates; every basis circuit's shots counted |
| 13 | Layout error metrics CWA/ESP (`compute_layout_error_metrics`) | working | `techniques/layout.py` | matches hand computation on a fake device |
| 14 | Phase timing milestones | working | task and continuation timing, Profiler observations | every phase is a task or run with observed wall time |
| 15 | psutil process-tree collector | working | `telemetry.py` run-level sampler | samples labelled with scope; unavailable when psutil missing |
| 16 | perf stat counters | broken path in legacy | `telemetry.py` perf collector | runs when `perf` is permitted; otherwise unavailable |
| 17 | nvidia-smi GPU collector | working, never enabled | `telemetry.py` GPU collector | device-scope samples or unavailable |
| 18 | Intel PCM, AMD uProf, Grace SCF, Nsight | system-wide, never enabled or broken | not ported (platform tools absent; Nsight cannot attach) | listed as unavailable platform checks |
| 19 | Per-phase CPU time (`PhaseMeter`) | working, shared-process | process-isolated CPU tasks (`backends/process.py`) | per-task CPU time observed only for isolated tasks |
| 20 | Mirror fidelity score (`fidelity_calculation`) | working (fabricates 0) | `fidelity/checker.py` | pass/fail on known reference; rejection without reference |
| 21 | ZNE (Mitiq) folding, extrapolators, random folding with trials | working (oracle selection) | `techniques/zne.py` | folding gate scaling, extrapolation weights, end-to-end improvement on noisy Aer; failure, cancellation, budget |
| 22 | ZNE optimized (pipelined/barrier) | working | `techniques/zne.py` (`mode`) | executions start before all folds finish in pipelined mode |
| 23 | PL noise model, calibration source (`pauli_lindblad.py`) | working | `techniques/noise.py` | depolarizing rate round trip; quasi-probabilities sum to 1 |
| 24 | Local-depolarizing PEC representations | working | `techniques/noise.py` | matches Mitiq closed form |
| 25 | PEC (Mitiq) sample count rule, sampling, estimation | working (fixed 100 samples in scripts) | `techniques/pec.py` | unbiased on a PL-noise Aer ground truth; infeasible overhead rejected before sampling |
| 26 | PEC optimized (streaming, process sampling) | working | `techniques/pec.py` (`mode`, process backend) | reserved QPU tasks created as samples arrive; process sampling |
| 27 | Pauli twirling (samplomatic) | working, never enabled | `techniques/twirling.py` | randomizations equivalent on \|0…0⟩; shots conserved |
| 28 | PNA pre (`open.py`) | working | `techniques/pna.py` (`variant="pre"`) | agrees with exact noisy-circuit reference; coverage and truncation recorded |
| 29 | PNA optimized (processes, batch, tiers) | working | `techniques/pna.py` (`variant="pre"`, tier options) | tier precisions match legacy formula; batch>1 marked approximate |
| 30 | PNA post (`open_post.py`) | working | `techniques/pna.py` (`variant="post"`) | contraction from counts; uncovered 1-norm reported |
| 31 | IBM hardware execution (`REAL_IBM`) | working | `backends/ibm/ibm.py` | mocked success, failure, cancellation, late results; pending hardware |
| 32 | IBM ZNE / PEC / TREX (provider-managed) | working on hardware only | `techniques/provider.py` | option mapping and result conversion mocked; pending hardware |
| 33 | Learned noise model (NoiseLearner) | working on hardware only | `backends/ibm/ibm.py` noise-learner interface | mocked; offline requests rejected; pending hardware |
| 34 | QPU usage polling and estimation back-fill | working (mislabels fallback) | `backends/ibm/ibm.py` usage evidence | settled usage observed; fallback estimated |
| 35 | SQD (`sqd/ibm.py`) | placeholder result | `techniques/sqd.py` | eigenvalue equals direct diagonalization of the sampled subspace |
| 36 | Device error extraction, patch growth, routed placement scoring (`qubit_selection.py`) | working | `techniques/layout.py`, layout decision task | best/worst/default placements reproduced on a fake device |
| 37 | Layout selection with PNA overhead cap | working | Preprocessor layout decision task | selected layout recorded with candidates and scores |
| 38 | PNA cost-quality model and configuration selection | working | `profiler/models.py`, configuration decision | model basis checked; selection reproducible |
| 39 | Configuration matrix, preflight plans, tier allocation, calibration replay (`configuration_exp.py`) | working | `experiments` tooling | plans and summary rows exported |
| 40 | Freshness experiment (wait, refresh) (`end_to_end_exp.py` F11) | working (config refresh no-op) | Drift Gate, technique recovery, experiment tooling | refresh before dispatch; discarded work counted |
| 41 | End-to-end comparison (baseline/basic/+layout/+config) | working | `experiments` tooling | runs and exports comparable records |
| 42 | Sequential vs pipelined comparisons | working | technique `mode`, experiment sweep | both modes exported with task timings |
| 43 | Technique/configuration sweeps (`motivational_exp.py`) | working | `llqm experiment` command | per-run JSON and summary CSV |
| 44 | Independent repetitions | partial (model repetitions) | experiment tooling, separate jobs | per-repetition seeds and aggregate |
| 45 | Profile plotting stats (`plot_profiles.py`) | working | `llqm telemetry-stats` export | stats from exported telemetry |
| 46 | py-spy join (`join_pyspy.py`) | working, heuristics | not ported; py-spy not installed | listed as unavailable platform check |
| 47 | Backend statistics and usage check (`collect_ibm_qpu_stats.py`, `check_quantum_usage.py`) | working | `experiments/ibm_stats.py` | mocked responses; pending live run |
| 48 | Backend stats plots (`generate_plots.py`) | working, exploratory | not ported; CSV output is compatible | listed as not required |

## Increments

### 1. Configuration, input, and workload preparation

**Work:** implement `config.py`, the Qiskit frontend and frontend registry, and the application helpers needed by existing experiments. Separate runtime settings (adapters, worker limits, logging) from application constraints and technique options. Connect configuration through `master.py` and `interface.py`.

Keep application-specific knowledge in `applications`; the Application record stays generic. Classification remains optional and disabled by default. Port the existing Trotter generator and QASM benchmark preparation, including explicitly requested mirror transformations and reference observables. Never mirror an ordinary submission implicitly.

**Acceptance:** the same small circuit submitted through Qiskit or OpenQASM reaches the existing sampling pipeline; input circuits remain unchanged. An explicitly mirrored benchmark has a traceable preparation description and the expected ideal reference. Unsupported options produce clear errors.

### 2. Observable estimation and noisy local execution

**Work:** extend backend contracts, Aer configuration, and the unmitigated technique for observable outputs, uncertainty, logical-to-physical observable mapping, and multiple measurement bases. Add explicit noise models and fake-device/device-derived simulation with backend-scoped calibration records.

First support a sampling-based estimation path with explicit circuits and shot allocations. Decide whether a provider Estimator path is also needed for parity; document its precision-to-shots semantics before adding it. The existing `QPUOperation.shots` contract must not silently change meaning or be overridden by provider precision options.

**Acceptance:** small X/Y/Z and multi-term observables agree with exact references within defined tolerances, including a nontrivial qubit layout. Noise is reproducible under a fixed model and seeds. Fan-out measurement tasks aggregate correctly, and total shot accounting includes every measurement circuit. The noiseless sampling command still works.

**Depends on:** 1.

### 3. Profiling records, resource telemetry, and quality assessment

**Work:** connect `profiler/profile.py` and `telemetry.py` to task results, continuation runs, decisions, and final outcomes. Persist observations with application, stage, technique/implementation, configuration, backend, layout, and calibration provenance. Separate raw observations from fitted models.

Start with portable process/child-process collection, using the legacy collectors where suitable. Attribute usage to a job/task only when the execution arrangement supports that attribution; shared-process totals must not be charged independently to every concurrent task. Add isolated process execution for CPU-heavy work as needed, with an explicit operation/payload transfer contract compatible with the existing in-process callable interface.

Extend the Fidelity Checker for supported reference-based metrics. Record the metric, reference source, uncertainty, and verdict. The paper's mirror-observable score is an experiment-specific proxy, not a general quantum-state fidelity measurement. Preserve raw mitigated estimates even when a displayed score is bounded.

**Acceptance:** a profiled unmitigated run exports correlated task and callback observations; failures and late results remain represented without double counting. Unsupported counters remain unavailable. A known-reference workload can pass or fail its selected quality criterion; an arbitrary workload without an assessable target is rejected when it requests that target. CPU/memory limits become admissible only when evidence and reservations can support the checks.

**Depends on:** 1 to 2. Add platform-specific collectors incrementally through 10.

### 4. ZNE through the task pipeline

**Work:** port folding and extrapolation from Mitiq ZNE, beginning with one explicit configuration and then covering the implemented folding methods, scales, trials, and extrapolators. Folding creates artifacts; each required execution is a bound QPU task; the final continuation aggregates the complete group.

Preserve both sequential and pipelined experiment modes as scheduling/decomposition choices. Apply common-snapshot requirements to compatible groups and keep the unmitigated baseline available for comparison.

**Acceptance:** a small noisy circuit produces baseline and extrapolated estimates with full scale/trial provenance. Verify folding semantics and extrapolation independently, plus end-to-end statistical comparisons. Out-of-order results, one failed member, cancellation, and budget refusal cannot produce partial extrapolation or an indefinitely waiting job. Do not require ZNE to improve every circuit.

**Depends on:** 2 to 3.

### 5. Noise artifacts, twirling, and PEC

**Work:** port local-depolarizing and calibration-derived Pauli-Lindblad representations, then Mitiq PEC sampling, weights, overhead checks, and estimation. Noise models and sampled circuits become artifacts carrying layout, configuration, and calibration dependencies. Add twirling as an explicit preparation option with recorded seeds and shot allocation.

Implement the streaming path: noise model → independent circuit construction tasks → individual QPU tasks as each circuit arrives → estimation fan-in. Preserve reference and optimized execution modes, including process-based sampling where needed. Bound concurrency and memory through execution configuration rather than hidden unbounded pools. Learned hardware models are added in 7.

**Acceptance:** deterministic model/weight checks and statistically justified small-circuit comparisons; every promised task is created or its consumer is blocked. Execution starts before all independent construction finishes in pipelined mode. Infeasible overhead is rejected before expensive work, and twirling conserves the intended total shot allocation.

**Depends on:** 3 to 4 for the tested execution pattern; noise/twirling utilities also serve 6.

### 6. PNA variants

**Work:** port pre-execution propagation, optimized propagation/measurement allocation, and post-execution reconstruction. Reuse the noise artifacts from 5. Keep truncation, term budgets, process/batch settings, precision tiers, and measurement coverage explicit in configuration and provenance.

Pre-PNA prepares the mitigating observable before measurement work. Post-PNA collects its declared measurement data before contracting the propagated observable against it. Preserve the legacy variants' distinct assumptions; unsupported terms or insufficient basis coverage must be visible.

**Acceptance:** small-system propagation agrees with an independent reference. Pre and post variants produce correctly traced outputs under their supported measurement plans. Test shot allocation, coverage reporting, and failure paths. Performance modes are compared with the reference configuration for both resource cost and numerical change; speed alone does not establish equivalence.

**Depends on:** 2 to 3 and 5.

### 7. IBM hardware and provider-managed techniques

**Work:** implement the IBM adapter's authentication/configuration, capabilities, submission, cancellation/status, result conversion, and execution evidence. Add provider-managed ZNE/PEC, supported readout mitigation, and learned noise-model tasks. Keep provider-managed implementations distinct from LLQM-decomposed ones in technique identity and profiling.

Treat physical execution snapshots as unknown unless supported by provider evidence. A calibration fetch after completion does not establish the snapshot used at execution. Report total consumed shots and QPU usage when available, including provider-added work; otherwise retain uncertainty and reject constraints that cannot be upheld.

**Acceptance:** recorded/mock provider responses exercise success, submission failure, execution failure, cancellation, and late results without credentials. Separately run explicitly requested small hardware checks; report hardware validation as pending until those have occurred. No credentials enter logs or saved configuration.

**Depends on:** 2 to 3; provider technique parity follows the corresponding algorithm increments. Adapter work may proceed earlier once its contracts are settled.

### 8. SQD

**Work:** express sampling, sampled-subspace preparation, Hamiltonian projection, and diagonalization as tasks/continuations. Reuse the solver routines and small-subspace fallback while retaining actual eigenvalues, eigenvectors where requested, and solver diagnostics.

Do not transfer legacy placeholder scalar results or mislabel shots as circuit counts. This increment implements the existing SQD workflow, not a new chemistry application generator.

**Acceptance:** small Hamiltonians agree with direct diagonalization of the sampled subspace, including degenerate/small-subspace cases. Sampling and solver failures propagate correctly, and the final artifact contains the computed energy rather than a placeholder.

**Depends on:** 2 to 3; 7 for hardware validation. Can be implemented independently of PNA.

### 9. Layout/configuration decisions and drift recovery

**Work:** migrate layout candidate generation/scoring and the existing PNA cost-quality experiment into Preprocessor decision tasks and Profiler models. Store the circuit, layout, calibration, implementation, and configuration basis of every model. Start with explicit selections and measured configuration tables; add ranking policies within the available evidence.

Wire the Drift Gate into the dispatch path. It requests freshness checks and recovery; JobContext applies invalidation/supersession, and techniques create replacement work. Refresh only validly reusable portions, replace full common-snapshot groups when required, and bound recovery effort/time. Continue the agreed unknown-snapshot policy without inventing IDs.

**Acceptance:** reproduce the default/optimized/layout-selected/configuration-selected PNA comparisons with reproducible records. A model built for another layout or calibration cannot silently drive selection. Controlled calibration changes demonstrate refresh before dispatch, disagreement discovered after execution, preserved independent work, and cost accounting for obsolete results. Decision and model-building costs are reported separately and included in job budgets when performed for that job.

**Depends on:** 3, 5 to 6; 7 for live calibration. Local snapshot fixtures permit offline development.

### 10. Experiment and reporting parity

**Work:** migrate the runnable experiment workflows: technique/configuration sweeps, independent repetitions, sequential versus pipelined comparisons, layout/configuration/freshness studies, backend statistics, profile exports, and plot inputs. Add remaining useful optional collectors for perf, vendor CPU counters, GPU counters, and Nsight, with explicit platform requirements.

Independent experiment repetitions are separate jobs with their own seeds and results; aggregate them in experiment tooling. Automatic additional attempts within one job remain a separate policy, consistent with the architectural plan's deferral of step 10. Keep experimental resource cost distinct from any deployment cost model and document the accounting boundary.

**Acceptance:** a documented small offline experiment suite runs entirely through LLQM and exports enough information to reproduce comparisons and plots. Each legacy capability in the map is marked implemented/validated, hardware- or platform-validation pending, deliberately replaced, or explicitly deferred. An omitted working capability prevents claiming full parity.

**Depends on:** reporting grows from 3 onward; final parity review follows the relevant increments.

## Validation and completion criteria

For each increment, add focused tests for its contracts and failure modes, at least one small end-to-end example, and a running-guide update. Keep the existing sampling path and core tests passing. Use fixed seeds for reproducibility and analytical/exact references where feasible; use statistically justified tolerances for sampling and mitigation. Compare legacy and LLQM behavior only after accounting for differences in mirroring, layout, noise, shot allocation, and numerical approximation.

Exercise concurrency with independent branches and multiple jobs, especially process execution, cancellation, shutdown, and late accounting. Hardware tests and specialist profiling tools must be separately selectable; ordinary tests must not submit remote jobs.

At parity completion:

- The implemented legacy workflows run through LLQM without runtime imports from `qem_profiler`.
- Results, quality metrics, usage evidence, and provenance are inspectable and exportable.
- Unsupported requirements fail explicitly; declared constraints are never silently ignored.
- No technique owns a second competing task scheduler or bypasses JobContext accounting.
- Model selection and drift experiments have reproducible offline checks, with live-hardware limitations documented.

Learned application classification, general fidelity prediction for unknown-reference programs, arbitrary mitigation composition, general GPU execution, distributed scheduling, and automatic additional job attempts remain later LLQM extensions. Required internal GPU kernels or existing telemetry can still be integrated where a parity workflow uses them.

## Recommended first implementation slice

Begin with the configuration/input subset of 1 and the local execution subset of 2: submit a Qiskit circuit with a specified observable, noise model, shots, and seed; execute explicit measurement tasks on Aer; return an expectation-value artifact, uncertainty, and honest shot accounting. Keep the first slice to one observable before extending grouping and multiple observables.

Review that path before starting ZNE. This establishes the shared execution semantics that PEC, PNA, quality assessment, and configuration experiments will depend on.
