# Experiment sweep

A ready-made measurement campaign over the LLQM framework. One command runs a
cross product of **backends × programs × techniques × providers**, profiles each
run, and writes results to disk in a fixed layout that the analysis scripts
consume.

```bash
python scripts/experiments/motivational_exp.py [flags]
```

Run it from the repository root — every path in this document, and every default
in the script, is relative to it.

**Prerequisites:** [installation](../../README.md#installation) and
[credentials](../../README.md#credentials) are covered in the root README. The
sweep needs an `apikey.json` even when running against the simulator.

---

## Contents

1. [What the sweep does](#what-the-sweep-does)
2. [Quick start](#quick-start)
3. [Flags](#flags)
4. [Recipes](#recipes)
5. [Running in Docker](#running-in-docker)
6. [Benchmark circuits](#benchmark-circuits)
7. [Output](#output)
8. [Cost and runtime](#cost-and-runtime)
9. [Result variability](#result-variability)
10. [Analysis and plotting](#analysis-and-plotting)
11. [Hardware state collection](#hardware-state-collection)
12. [Known quirks](#known-quirks)

---

## What the sweep does

For each backend, for each program, for each enabled technique and provider, the
driver:

1. Loads the circuit from OpenQASM and applies the mirror transform, so the
   ideal expectation value is known without simulating the circuit.
2. Builds the backend — live IBM hardware, or a local Aer simulator seeded with
   that device's current noise model.
3. Configures the technique and runs it, timestamping each classical phase.
4. Attaches the resource profiler for the duration, when asked.
5. Writes a result JSON containing the mitigated value, fidelity, quantum usage,
   the backend calibration snapshot, and the phase timings.

Everything else — layout choice, technique choice, shot allocation — is fixed by
the flags you pass. The sweep enumerates configurations; it does not choose
between them.

---

## Quick start

Confirms the install works without spending QPU time. There is no single-file
flag, so narrow the manifest — entries resolve relative to the manifest's own
directory:

```bash
printf 'vqe_n4.qasm\n' > experiments/smoke.txt
python scripts/experiments/motivational_exp.py \
    --backend-name ibm_marrakesh \
    --path-file experiments/smoke.txt \
    --unmitigated
```

This runs one 4-qubit circuit, unmitigated, on a local Aer simulator carrying
`ibm_marrakesh`'s noise model, and writes one result JSON under `out/`.

---

## Flags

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
| `--enable-pinning` | off | Accepted but currently unused — the pinning logic in the driver is commented out. |

Technique and provider flags combine as a cross product: `--zne-runs
--mitiq-runs` runs Mitiq ZNE, `--zne-runs --pec-runs --profiler-runs` runs both
techniques under the profiler, and so on. `--unmitigated` and
`--measurement-mitigated` need no provider flag.

> **Do not pass `--mitiq-runs` and `--profiler-runs` together** unless you mean
> to. Both write to the same result filename (`zne_mitiq_result.json`,
> `pec_mitiq_result.json`), so the profiled run silently overwrites the
> unprofiled one. They exist as separate flags precisely so profiling overhead
> does not perturb reported timings — collect hardware counters in a separate
> run from the timings you intend to report.

Profiling parameters (1 s sampling interval, `perf` and PCM enabled) are
module-level constants at the top of the script rather than CLI flags.

---

## Recipes

**Mitiq ZNE with full resource profiling, simulated noise:**

```bash
python scripts/experiments/motivational_exp.py \
    --backend-name ibm_marrakesh \
    --zne-runs --profiler-runs --verbose
```

**One technique on real hardware, with its unmitigated baseline:**

```bash
python scripts/experiments/motivational_exp.py \
    --real --backend-name ibm_marrakesh \
    --unmitigated --zne-runs --mitiq-runs
```

**Compare open-source and vendor implementations of the same technique** — only
meaningful on hardware, since IBM's server-side ZNE and PEC have no simulator
path:

```bash
python scripts/experiments/motivational_exp.py \
    --real --backend-name ibm_fez \
    --zne-runs --pec-runs --ibm-runs --mitiq-runs
```

**The full sweep** — all three devices, every program in the default manifest,
every technique and provider — the container's default
([running in Docker](#running-in-docker)). It consumes substantial QPU time and
takes many hours:

```bash
python scripts/experiments/motivational_exp.py \
    --real --unmitigated --measurement-mitigated \
    --zne-runs --pec-runs --sqd-runs \
    --ibm-runs --mitiq-runs --profiler-runs
```

---

## Running in Docker

The provided container carries the profiling toolchain, which is the awkward part
of a local setup: the image installs `perf` and `pcm`, and runs privileged so
Intel PCM can reach the uncore counters.

```bash
docker compose up --build
```

The image ([docker/Dockerfile](../../docker/Dockerfile)) installs those tools and
the package, then invokes [docker/entry.sh](../../docker/entry.sh), which relaxes
`perf_event_paranoid` and launches the sweep. The container mounts the repository
at `/app`, so results land in `out/` on the host.

**Edit `entry.sh` before running it.** By default it runs every QEM method
against every program, which is most likely not what you want — it requires a
large amount of QPU time, classical resources, and many hours of execution. The
flags in that file are the [full sweep](#recipes); replace them with the subset
you actually want.

---

## Benchmark circuits

Programs are drawn from [QASMBench](https://github.com/pnnl/QASMBench), selected
across the two families that dominate NISQ-era QEM evaluation — variational
eigensolvers and real-time dynamics simulation. Files live in
[experiments/](../../experiments/);
[experiments/programs.txt](../../experiments/programs.txt) is the manifest the
driver reads by default.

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

Transpiled counts are measured after mapping onto IBM Heron r2, and they are the
size metric to reason with: **transpiled gate count predicts cost and fidelity;
qubit count does not.** The two orderings disagree badly — `ising_n98` has 98
qubits and 7,948 transpiled gates, while `basis_trotter_n4` has 4 qubits and
12,739. Mirroring then doubles what actually executes.

Two circuits ship in `experiments/` but are absent from the default manifest:
`vqe_n24` and `vqe_uccsd_n28`. The latter, at ~9.2 M transpiled gates, is best
run alone.

[PROGRAM.md](../../PROGRAM.md) records the design behind these choices:
selection criteria, the full run matrix, and the metrics originally targeted.

---

## Output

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

Only the files corresponding to the flags you passed are written. Nothing under
`out/` is committed — `.gitignore` excludes `*.json`, `*.csv`, and `*.log`
wholesale, so results stay local unless you deliberately move them.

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

Milestone keys differ by technique, and they are what makes the
quantum/classical time decomposition possible:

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
[`patch_estimation_in_result_file()`](../../qem_profiler/utils/helpers.py#L285)
back-fills it later, idempotently.

### Profiler CSVs

One file per profiled technique, one row per sampling interval (default 1 s),
with columns contributed by whichever collectors were active on the host:

| Prefix | Source | Examples |
|---|---|---|
| — | psutil | `cpu_util_pct`, `ram_used_gb`, `ram_util_pct`, `cpu<N>_util_pct`, `cpu_freq_mhz`, `swap_used_gb` |
| `perf_` | perf | `perf_instructions`, `perf_cycles`, `perf_ipc`, `perf_cache_miss_pct`, `perf_l1d_miss_pct`, `perf_llc_load_misses` |
| `pcm_` | Intel PCM | DRAM and PCIe bandwidth, L3, memory read/write |
| `gpu0_` | nvidia-smi | `gpu0_util_pct`, `gpu0_mem_used_mib`, `gpu0_power_w`, `gpu0_pcie_rx_mbs` |

Every row carries a `timestamp` (absolute, ISO 8601) and `elapsed_s`. Which
collectors are available on a given machine is covered in the root README's
[collector table](../../README.md#capability-matrix). Plot the result directly:

```bash
python scripts/experiments/plot_profiles.py \
    out/<ts>/<backend>/<program>/motivational_exp_pec.csv
```

`plot_profiles.py` accepts several CSVs at once and overlays them, which is the
quickest way to compare one technique's host behavior against another's.

---

## Cost and runtime

Plan for these before launching a hardware sweep:

- **QPU time is billed per job, and techniques differ by orders of magnitude.**
  ZNE submits one circuit per scale factor; PEC submits a Monte-Carlo sample set
  whose size grows with circuit fault rate. The unmitigated baseline is a single
  job.
- **Classical mitigation dominates for PEC.** Its sampling loop has run for
  hours — up to ~10⁴ s on the largest circuits — against ZNE's seconds-to-minutes
  on the same circuit.
- **Classical work is single-threaded**, because the Mitiq sampling and
  estimation loops are sequential. Nothing in the harness enforces this, and
  PEC's sampling is embarrassingly parallel, so the single-core number
  characterizes the work rather than the best achievable wall time.
- **Queue wait can dwarf both.** On small circuits, wall-clock time is mostly
  spent waiting for a QPU slot, during which the host is idle. The profiler
  records that idle period rather than hiding it.

Start with the simulator (`--real` off) to validate flags and output paths.
Simulated runs still consult the live service for the noise model, but consume
no QPU time.

---

## Result variability

**Runs are not bit-reproducible, and re-running will not give you the same
numbers.** Superconducting QPU noise drifts continuously — between jobs, and
during a long classical phase. A technique that improved fidelity on one
calibration state can degrade it on another; PEC is especially sensitive,
because its learned noise model can be invalidated by drift occurring *during*
its own hours-long sampling phase.

This is why every result carries its backend calibration snapshot and layout
ESP. Two runs with different fidelity can then be told apart as a technique
difference or a hardware-state difference, which is the comparison that actually
matters. Aggregate structure — how cost scales with transpiled gate count, which
techniques are stable across circuits, where a technique breaks down — is what
should reproduce; individual fidelity values are not expected to.

---

## Analysis and plotting

| Script | Purpose |
|---|---|
| [plot_profiles.py](plot_profiles.py) | Plot resource-profiler CSVs as time series; overlays multiple runs. |
| [join_pyspy.py](join_pyspy.py) | Join a py-spy speedscope trace to profiler CSVs by wall-clock time, attributing resource usage to Python call stacks. |
| [../sc_paper/plot_motivational_experiments.py](../sc_paper/plot_motivational_experiments.py) | The main analysis pass over a full sweep — ~20 plots. |
| [../sc_paper/compare_vqe_n4_fez_vs_marrakesh.py](../sc_paper/compare_vqe_n4_fez_vs_marrakesh.py) | Same circuit across two devices in different hardware states. |
| [../quantum_time_by_technique.py](../quantum_time_by_technique.py) | Per-technique ranking of programs by billed QPU seconds. |

### Running the analysis scripts

Both `sc_paper/` scripts read from `data/relevant_exp/` and write PNGs to
`sc_paper_outputs/plots/`:

```bash
python scripts/sc_paper/plot_motivational_experiments.py
python scripts/sc_paper/compare_vqe_n4_fez_vs_marrakesh.py
```

The expected input layout mirrors the driver's own output, one directory per
campaign:

```
data/relevant_exp/
    <campaign_name>/<backend>/<program>/*.json   and   *.csv
```

`plot_motivational_experiments.py` globs all JSON under `DATA_ROOT` recursively,
so any arrangement of campaign directories works — point `DATA_ROOT` at your own
`out/<timestamp>/` tree. `compare_vqe_n4_fez_vs_marrakesh.py` is stricter: it
hardcodes three campaign paths at the top of the file, which you will need to
edit.

### What gets plotted

Selected outputs of `plot_motivational_experiments.py`:

| Plot | Shows |
|---|---|
| `13_fidelity_improvement_heatmap` | Δ fidelity over the unmitigated baseline, every technique × circuit. The one-glance summary. |
| `03_quantum_classical_time_breakdown` | Wall-clock split into quantum and classical components per technique. |
| `04_runtime_scaling_gate_count` / `05_runtime_scaling_qubit_count` | The same cost data against each size metric — the contrast is the point. |
| `02_pec_mitiq_divergence_and_hw_drift` | Raw unclipped PEC estimator against sampling duration, showing where and why PEC breaks down. |
| `01_fidelity_bar_by_circuit_technique` | Per-circuit fidelity bars across techniques. |
| `06_zne_mitiq_time_scaling` | ZNE's folding / execution / extrapolation phases separately. |
| `16_sampling_postprocessing_breakdown` | Classical phase decomposition for the sampling-heavy techniques. |
| `10_quantum_time_estimation_vs_actual` | IBM's pre-run estimate against billed duration. |
| `14_cost_quality_pareto` | Fidelity against total cost, per technique. |
| `17`–`23` | Cross-device comparisons: resource use, fidelity, ESP, QPU seconds, shots. |
| `24_classical_resource_utilisation` | Host counters (perf / PCM) for ZNE against PEC. |

Roughly a third of the plotting functions are commented out in each script's
`main()`; uncomment what you need. Both scripts are long and carry hardcoded
circuit metadata (gate counts, palettes) near the top — read that block before
pointing them at a new circuit set.

---

## Hardware state collection

QPU calibration and queue statistics are collected independently of any sweep:

```bash
python scripts/collecting_stats/collect_ibm_qpu_stats.py --output <dir> --apikey apikey.json
python scripts/collecting_stats/generate_plots.py
```

This records pending job counts and the distribution (median, mean, std,
p25–p99) of two-qubit, readout, and identity error across every IBM QPU. It is
designed to run from cron — drift is only visible over a long collection window,
and a background series makes it possible to place a sweep's results against the
device history around them.

---

## Known quirks

- **`--enable-pinning` does nothing.** The CPU pinning block in the driver is
  commented out. [profiler/pinning.py](../../qem_profiler/profiler/pinning.py)
  works and can be called directly.
- **IBM-side techniques vanish silently without `--real`.** `--zne-runs
  --ibm-runs` on the simulator produces no output file and no error, because the
  server-side implementations have no simulator path.
- **`--mitiq-runs` and `--profiler-runs` collide** on output filenames; see
  [Flags](#flags).
- **Execution is fully sequential** — backends × programs × techniques is a
  nested loop with no interleaving, so the host idles during queue waits and the
  QPU idles during classical post-processing.
- **SQD skips circuits it cannot handle**, catching the width error and moving to
  the next program. Check the log if an expected result file is missing.
- **Names carry history.** `motivational_exp.py` and the `sc_paper/` directory
  are named after the context they were first written for, not after what they
  do. Both are rename candidates.
