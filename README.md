# LLQM — Low-Level Quantum Machine

A profiling framework for quantum-classical pipelines. LLQM measures how quantum
error mitigation (QEM) techniques, their configuration parameters, the target
workload, and the noise state of the QPU jointly determine execution fidelity,
classical resource consumption, and quantum (QPU) time.

This repository accompanies the paper **"Towards Continuous Profiling and
Optimization of Quantum-Classical Pipelines."** It contains the measurement
harness and profiling substrate that produced the paper's empirical results.

> **Overview** The paper describes LLQM as a five-stage, closed-loop
> meta-framework. What is released here is the **profiling substrate and the
> experiment harness** — the part that measures pipelines — not the closed-loop
> optimizer, which the paper presents as design. The
> [Paper ↔ code map](#paper--code-map) below states, component by component,
> what exists and what does not. Nothing in the optimizer is hidden elsewhere in
> the tree; if the table says "not implemented," it is not implemented.

- **Package:** `qem_profiler` (Python ≥ 3.12)
- **Main experiment driver:** [scripts/experiments/motivational_exp.py](scripts/experiments/motivational_exp.py)
- **License:** Apache 2.0
- **Authors:** Ayush Bansal, Owen Cochell

---

## Table of contents

1. [What LLQM measures](#what-llqm-measures)
2. [Paper ↔ code map](#paper--code-map)
3. [Capability matrix](#capability-matrix)
4. [Repository layout](#repository-layout)
5. [Installation](#installation)
6. [Credentials](#credentials)
7. [Running experiments](#running-experiments)
8. [Output format](#output-format)
9. [Reproducing the paper](#reproducing-the-paper)
10. [Programmatic usage](#programmatic-usage)
11. [Extending the framework](#extending-the-framework)
12. [Benchmarks and methodology](#benchmarks-and-methodology)
13. [Known limitations](#known-limitations)
14. [Citation](#citation)

---

## What LLQM measures

A quantum application does not run as a single quantum job. It runs as a
pipeline: circuit generation, transpilation, layout mapping, quantum execution,
error mitigation, and classical post-processing. These stages have radically
different resource profiles, and the pipeline's overall fidelity and cost fall
out of how they interact.

LLQM instruments that pipeline end to end. For a single run of one circuit under
one mitigation technique, it records:

- **Fidelity** — mitigated expectation value against the mirror-circuit ideal
  (see [Benchmarks and methodology](#benchmarks-and-methodology)).
- **Quantum time** — the provider-reported billed duration for which the QPU was
  locked, plus IBM's own pre-run estimate, so the two can be compared.
- **Classical time, phase by phase** — folding, representation generation,
  circuit sampling, execution, extrapolation, and estimation are timestamped
  individually rather than lumped into one "post-processing" number.
- **Classical resource behavior** — CPU utilization, resident memory, and
  hardware counters (IPC, cache and branch miss rates, DRAM bandwidth) sampled
  at a fixed interval for the duration of the mitigation work.
- **Hardware state at execution time** — the full backend calibration snapshot
  and a layout-quality score (circuit-weighted average error and Expected
  Success Probability) computed against the physical qubits the circuit actually
  landed on.

The last two are what distinguish this from a conventional QEM benchmark. Because
the noise state of a superconducting QPU drifts on the timescale of a single job,
a fidelity number without the calibration snapshot that produced it is not
interpretable — and, as the paper's PEC analysis shows, drift during a
hours-long classical sampling phase is itself a failure mode you can only see if
you recorded both.

---

## Paper ↔ code map

| Paper | Component | Code | Status |
|---|---|---|---|
| §4.1 | Profiling substrate (CPU, memory, counters, per-phase timing) | [qem_profiler/profiler/](qem_profiler/profiler/) | **Implemented** |
| §3, stage 4 | Backend abstraction — uniform result record regardless of where a task ran | [qem_profiler/backends/](qem_profiler/backends/) | **Partial** — IBM only (real hardware, Aer-from-noise, fake backends, ideal). No LCCFQ, QFw, or CUDA-Q backends. |
| §3, stage 5 | Post-processing, estimator application, fidelity computation | [techniques/](qem_profiler/techniques/), [utils/helpers.py](qem_profiler/utils/helpers.py) | **Implemented** |
| §5 | Measurement methodology (mirror circuits, fidelity metric, benchmark suite) | [workloads/](qem_profiler/workloads/) | **Implemented** |
| §4.2 | Layout selection via Expected Success Probability | [utils/helpers.py:78](qem_profiler/utils/helpers.py#L78) `compute_layout_error_metrics` | **Partial** — ESP and circuit-weighted error are *computed and recorded* for every run, but nothing selects a layout from them. Qubit selection is left to Qiskit's default transpiler layout. |
| §3, stage 1 | Workload classifier — admits circuit, ranks candidate techniques by workload family | — | **Not implemented.** Technique and workload family are specified by the caller. |
| §4.3 | QEM selection — choose technique, parameters, and shot count from a profile | — | **Not implemented.** Every technique is configured explicitly at the call site; the harness sweeps them rather than choosing among them. |
| §3, stage 2 | Job generator — decompose a configuration into a typed task DAG | — | **Not implemented.** Runs are sequential loops over (backend × program × technique). |
| §3, stage 3 | Cross-job scheduler, heterogeneous queues, drift staleness gate | — | **Not implemented.** |
| §4.4 | Resource provisioning policy | — | **Not implemented.** All classical mitigation work runs single-threaded on one core, deliberately (see [Benchmarks and methodology](#benchmarks-and-methodology)). |
| §3 | Closed-loop feedback (intra-job resubmission, inter-job cost-model calibration) | — | **Not implemented.** Fidelity is computed and recorded, but no edge feeds it back into a decision. |

The short version: this repository is the **instrument**, and the paper's
empirical claims rest on it. The optimizer that the instrument is meant to feed
is future work.

---

## Capability matrix

**Techniques** ([qem_profiler/techniques/](qem_profiler/techniques/))

| Technique | Provider | Module | Notes |
|---|---|---|---|
| None (baseline) | in-house | [techniques/base.py](qem_profiler/techniques/base.py) `NoMitigation` | Unmitigated reference run. |
| ZNE | Mitiq | [techniques/zne/mitiq.py](qem_profiler/techniques/zne/mitiq.py) | Works on all backends. Per-phase timing for folding, execution, extrapolation. |
| ZNE | Qiskit / IBM Runtime | [techniques/zne/ibm.py](qem_profiler/techniques/zne/ibm.py) | **Real hardware only.** Closed-source server-side implementation; no phase breakdown available. |
| PEC | Mitiq | [techniques/pec/mitiq.py](qem_profiler/techniques/pec/mitiq.py) | Works on all backends. Per-phase timing for representation generation, sampling, execution, estimation. |
| PEC | Qiskit / IBM Runtime | [techniques/pec/ibm.py](qem_profiler/techniques/pec/ibm.py) | **Real hardware only.** |
| REM (TREX) | Qiskit / IBM Runtime | [techniques/rem/ibm.py](qem_profiler/techniques/rem/ibm.py) | Composable with any technique via `REMConfig`. |
| SQD | Qiskit / IBM addon | [techniques/sqd/ibm.py](qem_profiler/techniques/sqd/ibm.py) | Raises on circuits too wide for subspace diagonalization; the driver skips those programs. |
| REM | Mitiq, CUDA-Q | — | Enum values exist; both raise `ValueError`. |
| PNA | Qiskit addon | [techniques/pna/](qem_profiler/techniques/pna/) | Empty package. Not implemented. |

**Backends** ([qem_profiler/backends/ibm.py](qem_profiler/backends/ibm.py))

| `BackendType.IBM` | Meaning | Needs IBM account |
|---|---|---|
| `REAL_IBM` | Live IBM Quantum hardware. Named device, or least-busy operational device. | Yes |
| `AER_FROM_NOISE` | Local `AerSimulator` seeded with a **real** device's current noise model. | Yes — the noise model is fetched from the live service. Falls back to a `FakeBackend` noise source if no token is present. |
| `FAKE_IBM` | `qiskit-ibm-runtime` snapshot fake backend, local noisy simulation. | No |
| `IDEAL` | Noiseless `AerSimulator`. | No |

**Profiler collectors** ([qem_profiler/profiler/](qem_profiler/profiler/)) — all optional, selected by
`load_defaults()` and gated on CPU vendor detection:

| Collector | Module | Provides | Requires |
|---|---|---|---|
| psutil | [psutil.py](qem_profiler/profiler/psutil.py) | Per-process (and children) CPU %, RSS, per-core utilization, swap. Always loaded. | — |
| perf | [perf.py](qem_profiler/profiler/perf.py) | Instructions, cycles, IPC, cache/branch miss rates, per-level cache counters (vendor-specific event sets for Intel, AMD, EPYC, ARM). | `perf`, `perf_event_paranoid ≤ 1` |
| Intel PCM | [intel.py](qem_profiler/profiler/intel.py) | Uncore metrics: DRAM/PCIe bandwidth, L3, memory read/write. | `pcm`, Intel CPU, privileged |
| AMD uProf | [amd.py](qem_profiler/profiler/amd.py) | Memory bandwidth. | `AMDuProfPcm`, AMD CPU |
| Grace SCF | [arm.py](qem_profiler/profiler/arm.py) | Memory bandwidth on NVIDIA Grace. | ARM, SCF PMU |
| NVIDIA SMI | [gpu.py](qem_profiler/profiler/gpu.py) | GPU utilization, memory, power, temperature, PCIe RX/TX. | `nvidia-smi` |
| Nsight Systems | [nsight.py](qem_profiler/profiler/nsight.py) | CUDA trace, post-run summary. | `nsys` |

---

## Repository layout

```
qem_profiler/              The framework
  backends/                Backend providers; uniform ExecutionResult record
    base.py                BackendProvider ABC, BackendInfo, ExecutionResult
    ibm.py                 IBM real / Aer-from-noise / fake / ideal
  techniques/              QEM technique implementations
    base.py                QEMTechniqueBase & REMTechniqueBase ABCs, MitigatedResult, NoMitigation
    zne/ pec/ rem/ sqd/    Per-technique Mitiq and IBM implementations
    pna/                   (empty — not implemented)
  workloads/               Circuit / problem generators
    base.py                ProblemGenerator ABC, GeneratedProblem
    benchmarks/qasm_bench.py   QASMBench loader + mirror-circuit transform
    applications/          VQE, QAOA, Trotter, SQD generators; make_mirror_circuit
  profiler/                Resource profiling substrate
    base.py                BaseProfiler ABC (start / stop / get)
    profile.py             ResourceProfiler — fuses collectors, writes time-series CSV
    perf.py intel.py amd.py arm.py gpu.py nsight.py psutil.py   Collectors
    pinning.py             CPU core pinning helpers
  utils/
    config.py              Every configuration dataclass and enum
    helpers.py             ESP / layout error metrics, fidelity, result consolidation

scripts/
  experiments/
    motivational_exp.py    ** Main experiment driver **
    plot_profiles.py       Plot resource-profiler CSVs as time series
    join_pyspy.py          Join py-spy speedscope traces to profiler CSVs
  sc_paper/                Figure generation for the paper (canonical)
    plot_motivational_experiments.py
    compare_vqe_n4_fez_vs_marrakesh.py
  collecting_stats/
    collect_ibm_qpu_stats.py   Poll IBM QPU queue depths and error rates (cron-friendly)
    generate_plots.py          Plot the collected QPU statistics

experiments/               Benchmark circuits (OpenQASM) + programs.txt manifest
notebooks/qem/             Per-technique demo notebooks
notebooks/collecting_stats/    IBM job-history and usage-estimation notebooks
docker/                    Container image, dependency install, entrypoint
PROGRAM.md                 Experiment design notes: program selection, metrics, run matrix
```

---

## Installation

### Local

Python 3.12 or newer.

```bash
git clone <repository-url> llqm
cd llqm
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

### Optional system dependencies for profiling

The framework runs without any of these — the profiler simply collects fewer
columns. On Debian/Ubuntu:

```bash
sudo apt-get install linux-tools-generic pcm   # perf + Intel PCM
```

`perf` needs relaxed kernel restrictions:

```bash
echo 1 | sudo tee /proc/sys/kernel/perf_event_paranoid
```

Intel PCM additionally needs privileged access to uncore counters, which is why
the provided container runs privileged.

### Docker

```bash
docker compose up --build
```

The image ([docker/Dockerfile](docker/Dockerfile)) installs `perf` and `pcm`, installs the package, and invokes the main entrypoint [docker/entry.sh](docker/entry.sh). The container mounts the repository at `/app`, so results land in `out/` on the host. Edit `entry.sh` to change which runs execute. By default, we run all QEM methods and programs, which is most likely not what you want.

---

## Credentials

Runs against IBM hardware (and against the noise-model simulator, which fetches
its noise model from the live service) need an IBM Quantum Platform API token.

Create `apikey.json` in the repository root:

```json
{ "apikey": "<your-ibm-quantum-token>" }
```

**The driver reads this file unconditionally at startup**, before it inspects
  any other flag. Even a simulator-only run will fail without it.

The token can also be supplied through the `IBM_APIKEY` environment variable
when using the library directly; `BackendConfig.apikey` takes precedence.

To run with **no IBM account at all**, use the library directly with
`BackendType.IBM.FAKE_IBM` or `IDEAL` (see [Programmatic usage](#programmatic-usage)).
The `motivational_exp.py` driver does not expose those backend types.

---

## Running experiments

Everything in the paper's measurement campaign runs through one script:

```bash
python scripts/experiments/motivational_exp.py [flags]
```

### Flags

| Flag | Default | Effect |
|---|---|---|
| `--api-file PATH` | `apikey.json` | JSON file containing `{"apikey": ...}`. Always read. |
| `--output-dir PATH` | `out` | Root for results. A timestamped subdirectory is created per invocation. |
| `--path-file PATH` | `experiments/programs.txt` | Manifest of QASM files, one per line, resolved **relative to the manifest's own directory**. |
| `--qasm-path DIR` | — | Additionally walk `DIR` recursively and add every `.qasm` found. |
| `--backend-name NAME` | — | Run against one backend. Without it, the script iterates `ibm_kingston`, `ibm_fez`, `ibm_marrakesh`. |
| `--real` | off | Execute on live QPUs (`REAL_IBM`). Off means `AER_FROM_NOISE`: a local Aer simulator carrying the named device's current noise model. |
| `--verbose` | off | `INFO` logging instead of `WARNING`. |
| **Technique selection** | | |
| `--unmitigated` | off | Baseline run, no mitigation. |
| `--measurement-mitigated` | off | Readout error mitigation (TREX, IBM). |
| `--zne-runs` | off | Enable ZNE. Must be paired with a provider flag. |
| `--pec-runs` | off | Enable PEC. Must be paired with a provider flag. |
| `--sqd-runs` | off | Enable SQD. Requires `--ibm-runs`. |
| **Provider selection** | | |
| `--ibm-runs` | off | Use IBM's closed-source implementations. Silently skipped without `--real`. |
| `--mitiq-runs` | off | Use Mitiq implementations, **without** the resource profiler. |
| `--profiler-runs` | off | Use Mitiq implementations, **with** the resource profiler attached. |

Technique and provider flags combine as a cross product: `--zne-runs
--mitiq-runs` runs Mitiq ZNE, `--zne-runs --pec-runs --profiler-runs` runs both
techniques under the profiler, and so on.

> **Do not pass `--mitiq-runs` and `--profiler-runs` together** unless you mean
> to. Both write to the same result filename (`zne_mitiq_result.json`,
> `pec_mitiq_result.json`), so the profiled run silently overwrites the
> unprofiled one. They exist as separate flags precisely so profiling overhead
> does not perturb the reported timings — the paper collects counters in a
> separate run for this reason.

Profiling parameters (1 s sampling interval, `perf` and PCM enabled) are
module-level constants at the top of the script rather than CLI flags.

### Recipes

**Smoke test, simulator, one circuit.** Confirms the install works without
spending QPU time. There is no single-file flag, so narrow the manifest — entries
resolve relative to the manifest's own directory:

```bash
printf 'vqe_n4.qasm\n' > experiments/smoke.txt
python scripts/experiments/motivational_exp.py \
    --backend-name ibm_marrakesh \
    --path-file experiments/smoke.txt \
    --unmitigated
```

**Mitiq ZNE with full resource profiling, simulated noise:**

```bash
python scripts/experiments/motivational_exp.py \
    --backend-name ibm_marrakesh \
    --zne-runs --profiler-runs --verbose
```

**One technique on real hardware:**

```bash
python scripts/experiments/motivational_exp.py \
    --real --backend-name ibm_marrakesh \
    --unmitigated --zne-runs --mitiq-runs
```

**The full sweep** (as in `docker/entry.sh`) — all three devices, all ten
programs, every technique and provider. This consumes substantial QPU time and
runs for many hours; PEC alone reaches ~1.3 × 10⁴ s of classical sampling on the
largest circuits:

```bash
python scripts/experiments/motivational_exp.py \
    --real --unmitigated --measurement-mitigated \
    --zne-runs --pec-runs --sqd-runs \
    --ibm-runs --mitiq-runs --profiler-runs
```

---

## Output format

```
out/<YYYYmmdd_HHMMSS>/
    motivational_experiments.log
    <backend_name>/
        <program_name>/
            unmitigated_result.json
            readout_error_mitigated_result.json
            zne_ibm_result.json
            zne_mitiq_result.json
            pec_ibm_result.json
            pec_mitiq_result.json
            sqd_mitigated_result.json
            motivational_exp_zne.csv        # profiler time series, ZNE phase
            motivational_exp_pec.csv        # profiler time series, PEC phase
            pna_exp_sqd.csv                 # profiler time series, SQD phase
```

Only the files corresponding to the flags you passed are written.

### Result JSON

Every technique writes the same envelope:

| Field | Meaning |
|---|---|
| `raw_value` | Unmitigated expectation value, where the technique exposes one. |
| `mitigated_value` | Mitigated expectation value. |
| `mitigated_fidelity` | Fidelity against the mirror-circuit ideal, clipped at 0. |
| `job_id` | IBM job ID (a list, for techniques that submit many circuits). Retained so usage figures can be back-filled later. |
| `quantum_usage_data` | `estimation` (IBM's pre-run estimate), `actual` (billed QPU seconds), `num_shots`, and raw metrics. |
| `backend_data` | Backend name, the **full calibration snapshot** at execution time, and `layout_metrics` — circuit-weighted average error and ESP for the physical qubits used. |
| `metadata` | Technique-specific: extrapolator used, scale factors, sample counts, per-circuit results. |
| `execution_time_milestones` | Wall-clock offsets, in seconds from run start, for each classical phase. |

The milestone keys differ by technique, and they are the basis for the paper's
quantum/classical time decomposition:

- **ZNE (Mitiq):** `start_folding`, `end_folding`, `start_executions`,
  `end_executions`, `start_extrapolation`, `end_extrapolation`
- **PEC (Mitiq):** `start_transpilation_representations`,
  `end_transpilation_representations`, `start_circuit_sampling`,
  `end_circuit_sampling`, `start_executions`, `end_executions`,
  `start_estimation`, `end_estimation`
- **IBM server-side techniques:** `start` / `end` / `total` only — the phase
  structure is not observable from the client.

`quantum_usage_data.estimation` is frequently `null` immediately after a job
completes, because IBM populates that field asynchronously. Because `job_id` is
always saved,
[`patch_estimation_in_result_file()`](qem_profiler/utils/helpers.py#L285)
back-fills it later, idempotently.

### Profiler CSV

One row per sampling interval (default 1 s), with columns contributed by
whichever collectors were active:

| Prefix | Source | Examples |
|---|---|---|
| — | psutil | `cpu_util_pct`, `ram_used_gb`, `ram_util_pct`, `cpu<N>_util_pct`, `cpu_freq_mhz`, `swap_used_gb` |
| `perf_` | perf | `perf_instructions`, `perf_cycles`, `perf_ipc`, `perf_cache_miss_pct`, `perf_l1d_miss_pct`, `perf_llc_load_misses` |
| `pcm_` | Intel PCM | DRAM and PCIe bandwidth, L3, memory read/write |
| `gpu0_` | nvidia-smi | `gpu0_util_pct`, `gpu0_mem_used_mib`, `gpu0_power_w`, `gpu0_pcie_rx_mbs` |

Plot any of these with:

```bash
python scripts/experiments/plot_profiles.py out/<ts>/<backend>/<program>/motivational_exp_pec.csv
```

The profiler samples from a **forked child process**, not a thread. Qiskit and
Aer hold the CPython GIL across long native calls, which would starve a
same-process sampler and yield a single row for an hour-long run.

---

## Reproducing the paper

**The raw experimental data is not released with this repository.** The result
JSONs and profiler CSVs behind the paper's figures are not included, and the
plotting scripts will find nothing to plot until you generate your own.

Reproducing the measurements requires:

- An IBM Quantum Platform account with access to 156-qubit Heron r2 processors
  (`ibm_kingston`, `ibm_fez`, `ibm_marrakesh`), and substantial allocated QPU
  time.
- Many hours of classical compute — PEC on the larger circuits runs for hours of
  single-threaded sampling per circuit.

**Your numbers will not match the paper's exactly.** 
Superconducting QPU noise drifts on the timescale of a single
job. The paper's central claim is that pipeline decisions cannot be fixed
statically *because* fidelity and cost depend on the device state at the moment
of execution — so a run on a differently calibrated device is expected to land
elsewhere.

### Figure generation

[scripts/sc_paper/](scripts/sc_paper/) holds the canonical plotting scripts.
Both expect data under `data/relevant_exp/` and write PNGs to
`sc_paper_outputs/plots/`:

```bash
python scripts/sc_paper/plot_motivational_experiments.py
python scripts/sc_paper/compare_vqe_n4_fez_vs_marrakesh.py
```

The expected input layout mirrors the driver's own output, one directory per
experimental campaign:

```
data/relevant_exp/
    <campaign_name>/<backend>/<program>/*.json   and   *.csv
```

`plot_motivational_experiments.py` globs all JSON under `DATA_ROOT` recursively,
so any arrangement of campaign directories works. `compare_vqe_n4_fez_vs_marrakesh.py`
is stricter: it hardcodes the three campaign paths named at the top of the file.
Both have `DATA_ROOT` / directory constants near the top — adjust them to point
at your own `out/<timestamp>/` tree.

### Hardware state collection

The QPU calibration and queue statistics used for the drift analysis are
collected independently, on a schedule:

```bash
python scripts/collecting_stats/collect_ibm_qpu_stats.py --output <dir> --apikey apikey.json
python scripts/collecting_stats/generate_plots.py
```

This records pending job counts and the distribution (median, mean, std, p25–p99)
of two-qubit, readout, and identity error across every IBM QPU. It is designed
to run from cron — the paper's drift observations come from a long-running
collection.

---

## Programmatic usage

The driver script is a thin loop over the library. Direct use is four objects:
a **problem**, a **backend**, a **technique config**, and optionally a
**profiler**.

```python
from qem_profiler.backends.ibm import IBMBackendProvider
from qem_profiler.techniques.zne.mitiq import ZNE_Mitiq
from qem_profiler.workloads.benchmarks.qasm_bench import QASMBenchmark
from qem_profiler.utils.config import (
    BackendConfig, BackendType, ProblemConfig, WorkloadType,
    TechniqueConfig, QEMTechnique, QEMProvider, ZNEConfig, REMConfig,
)

# 1. Build the problem. generate() applies the mirror transform: the circuit
#    becomes U·U†, the observable becomes (1/n)ΣZ_i, and the ideal value is +1.
qasm = "experiments/vqe_n4.qasm"
problem = QASMBenchmark(
    config=ProblemConfig(
        problem_type=WorkloadType.Benchmark.QASMBench,
        num_qubits=4,
        shots=4096,
        generate_mirror=True,
    ),
    qasm_file=qasm,
).generate()

# 2. Pick a backend. IDEAL and FAKE_IBM need no IBM account.
backend_info = IBMBackendProvider(BackendConfig(
    backend_type=BackendType.IBM.FAKE_IBM,
    backend_name="fake_fez",
    optimization_level=0,
)).get_backend()

# 3. Configure the technique.
technique_config = TechniqueConfig(
    technique=QEMTechnique.ZNE,
    provider=QEMProvider.Mitiq.ZNE,
    technique_config=ZNEConfig(
        scale_factors=[1.0, 3.0, 5.0, 7.0],
        extrapolator=["linear", "polynomial", "exponential", "richardson"],
        folding_method=["global", "random"],
    ),
    rem_config=REMConfig(enabled=False, technique=None),
)

# 4. Run. Transpilation, execution, and post-processing all happen inside run().
result = ZNE_Mitiq(backend_info, technique_config).run(problem)

print(result.mitigated_value, result.mitigated_fidelity)
print(result.metadata["time_milestones"])
```

`run()` returns a
[`MitigatedResult`](qem_profiler/techniques/base.py#L46): mitigated and raw
values, standard error, fidelity, circuits executed, total shots, the list of
per-execution `ExecutionResult` records, and technique metadata.
`consolidate_execution_results()` in
[utils/helpers.py](qem_profiler/utils/helpers.py) folds a multi-circuit run's
job IDs, usage data, and backend snapshots into a single record.

### Profiling arbitrary code

`ResourceProfiler` is independent of the rest of the framework and will profile
anything:

```python
import os
from qem_profiler.profiler.profile import ResourceProfiler, load_defaults

profiler = ResourceProfiler(
    interval_s=1.0,
    output="my_run.csv",
    output_dir="out/experiment_1",
    pid=os.getpid(),
    include_children=True,
)
load_defaults(profiler, use_perf=True, use_pcm=True)   # also: use_gpu, use_uprof, use_scf, use_nsight

profiler.start_background()   # returns once collectors are sampling
...                           # the work you want measured
profiler.stop()               # flushes the CSV, tears down subprocesses
```

`load_defaults()` silently skips collectors whose CPU vendor or tooling is
absent, so the same call is portable across machines.

---

## Extending the framework

Four ABCs define the extension points. Each new implementation is a subclass
plus, usually, an enum value in [utils/config.py](qem_profiler/utils/config.py).

**A new QEM technique** — subclass
[`QEMTechniqueBase`](qem_profiler/techniques/base.py#L80) and implement
`run(problem) -> MitigatedResult`. The contract: a technique prepares circuits,
executes them through the backend interface, and post-processes results. It must
*not* select or modify the backend. Add the technique to `QEMTechnique` and the
provider to the relevant `QEMProvider` inner enum. Record phase boundaries in
`metadata["time_milestones"]` using `time.perf_counter()` so the existing
analysis scripts pick up the breakdown for free.

**A new backend family** — subclass
[`BackendProvider`](qem_profiler/backends/base.py#L67) with `get_backend()`,
`transpiler()`, and `execute_estimator()`. The point of this interface is that
every task returns an identically shaped `ExecutionResult` regardless of where it
ran; populate `backend_data` with the calibration snapshot and `layout_metrics`
so downstream drift analysis keeps working. Add a nested enum to `BackendType`.

**A new workload** — subclass
[`ProblemGenerator`](qem_profiler/workloads/base.py#L67) with `generate() ->
GeneratedProblem`, returning a circuit, its observables, and — where it can be
known — an ideal measurement value, without which fidelity cannot be computed
and is reported as 0. See
[applications/trotter.py](qem_profiler/workloads/applications/trotter.py) for a
constructed problem and
[benchmarks/qasm_bench.py](qem_profiler/workloads/benchmarks/qasm_bench.py) for
one loaded from QASM. Add the family to `WorkloadType`.

**A new profiler collector** — subclass
[`BaseProfiler`](qem_profiler/profiler/base.py) with `start()`, `stop()`, and
`get() -> dict`. `get()` is called once per sampling interval and returns
whatever columns you want in the CSV; prefix your keys to keep the namespace
clean. Register it in `load_defaults()`, guarded by an availability check —
collectors are expected to degrade silently on machines that lack their tooling.

---

## Benchmarks and methodology

### Circuits

Programs are drawn from [QASMBench](https://github.com/pnnl/QASMBench),
selected across the two families that dominate NISQ-era QEM evaluation —
variational eigensolvers and real-time dynamics simulation. Files live in
[experiments/](experiments/); [experiments/programs.txt](experiments/programs.txt)
is the manifest the driver reads by default.

| Circuit | Qubits | Gates | CNOT | Transpiled gates | Family |
|---|---:|---:|---:|---:|---|
| `vqe_n4` | 4 | 89 | 9 | 414 | Variational eigensolver |
| `vqe_uccsd_n4` | 4 | 220 | 88 | 1,832 | VQE with UCCSD |
| `ising_n10` | 10 | 480 | 90 | 2,481 | Ising model simulation |
| `ising_n26` | 26 | 280 | 50 | 1,982 | Ising model simulation |
| `ising_n34` | 34 | 368 | 66 | 2,463 | Ising model simulation |
| `ising_n66` | 66 | 720 | 130 | 5,415 | Ising model simulation |
| `ising_n98` | 98 | 1,072 | 194 | 7,948 | Ising model simulation |
| `basis_trotter_n4` | 4 | 1,626 | 582 | 12,739 | Trotter steps, LiH |
| `vqe_uccsd_n6` | 6 | 2,282 | 1,052 | 21,769 | VQE with UCCSD |
| `vqe_uccsd_n8` | 8 | 10,808 | 5,488 | 116,974 | VQE with UCCSD |
| `vqe_uccsd_n28` | 28 | 399,482 | 296,648 | 9,178,441 | VQE with UCCSD |

Transpiled counts are measured after mapping onto IBM Heron r2. **Transpiled
gate count, not qubit count, is the size metric to reason with** — it is what
predicts both cost and fidelity, and the paper's Fig. 8 exists to make that
point. Note how badly the two orderings disagree: `ising_n98` has 98 qubits and
7,948 transpiled gates, while `basis_trotter_n4` has 4 qubits and 12,739.

Two additional circuits ship in `experiments/` but are not in the default
manifest: `vqe_n24` and `vqe_uccsd_n28`. The latter, at ~9.2 M transpiled gates,
is the largest circuit in the paper and is best run alone.

[PROGRAM.md](PROGRAM.md) records the experiment design behind these choices:
selection criteria, the full run matrix, and the metrics originally targeted.

### Fidelity

Computing fidelity by comparison against a classically simulated ideal state is
exponentially expensive and infeasible at ~100 qubits. Instead every circuit `U`
is transformed into a **mirror circuit** `U · U†`
([`make_mirror_circuit`](qem_profiler/workloads/applications/helpers.py#L19)), so
the ideal output is exactly `|0…0⟩` regardless of what `U` does. The observable
is the spatial average of single-qubit Pauli-Z expectations,

```
M = (1/n) Σᵢ ⟨Zᵢ⟩          ideal value: +1
```

and fidelity is the clipped linear distance from ideal:

```
Fidelity = max(0, 1 − |M̂ − 1|)
```

implemented in
[`fidelity_calculation`](qem_profiler/utils/helpers.py#L188). A run whose
generator supplies no ideal value reports fidelity 0 with a warning — check for
this before interpreting a zero.

Mirroring doubles circuit depth and gate count. The transpiled counts in the
table above are for the original circuits; what actually executes is the mirrored
version.

---

## Known limitations

- **The closed-loop optimizer is not implemented.** See the
  [paper ↔ code map](#paper--code-map). This repository measures pipelines; it
  does not yet optimize them.
- **IBM is the only backend family.** The `BackendProvider` interface is
  provider-agnostic, but only `IBMBackendProvider` exists.
- **PNA is not implemented**, and Mitiq/CUDA-Q REM raise `ValueError`. The enums
  are present because the interfaces anticipate them.
- **IBM's ZNE and PEC only run on real hardware** — the closed-source server-side
  implementations have no simulator path. Under `--real` they are silently
  skipped, producing no output file rather than an error.
- **SQD is IBM-only** and raises on circuits too wide for subspace
  diagonalization; the driver catches this and skips the program. Its config
  slot is currently filled with a `PECConfig`, which is a wart.
- **Layout selection is not hardware-aware.** ESP is computed and recorded but
  never acted on; physical qubits are whatever Qiskit's default layout chooses.
- **Runs are sequential.** Backends × programs × techniques is a nested loop with
  no interleaving, which is exactly the monolithic structure the paper argues
  against — the harness measures the problem rather than solving it.
- **There are no automated tests.** `test/` is empty.

---

## Notebooks

[notebooks/qem/](notebooks/qem/) contains per-technique walkthroughs — no
mitigation, readout mitigation, ZNE, and PEC — useful for seeing a single
technique end to end without the driver's flag matrix.
[notebooks/collecting_stats/](notebooks/collecting_stats/) covers IBM job history
and usage estimation.

A guided tutorial notebook, walking from a single circuit through profiling to
the paper's analysis, is planned.

---

## Citation

```bibtex
@inproceedings{llqm,
  title     = {Towards Continuous Profiling and Optimization of
               Quantum-Classical Pipelines},
  author    = {Bansal, Ayush and Cochell, Owen},
  booktitle = {TBD},
  year      = {TBD}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
