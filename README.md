# LLQM (Low-Level Quantum Machine)

A framework for building, running, and optimizing quantum-classical pipelines.

Quantum applications do not execute as a single quantum job. They run as
pipelines — circuit generation, transpilation, layout mapping, quantum
execution, error mitigation, classical post-processing — whose stages have
radically different resource profiles, and whose best configuration depends
jointly on the workload, the mitigation technique, and the noise state of the
device at the moment of execution. LLQM defines the abstractions such a pipeline
is assembled from — **workloads**, **backends**, **mitigation techniques**, and
**profilers** — each behind an interface that keeps it independent of the
others. Anything implementing those interfaces plugs into the framework and is
executed, measured, and compared the same way as everything else.

The objective is a system that closes the loop: profiling each stage of a
running pipeline and using what it learns to select qubit layouts, mitigation
techniques, and resource allocations automatically, instead of requiring a user
to fix them in advance. Measurement is the foundation that decision-making rests
on, so it was built first and is complete; the decision layers are built on the
same interfaces and are where the project is actively heading. The profiling is
not the end goal; it is the substrate the rest of the system is built on.

- **Package:** `qem_profiler` (Python ≥ 3.12)
- **Experiment sweep:** [scripts/experiments/](scripts/experiments/) — see its [README](scripts/experiments/README.md)
- **License:** Apache 2.0
- **Authors:** Ayush Bansal, Owen Cochell

---

## Table of contents

1. [The framework](#the-framework)
2. [What LLQM measures](#what-llqm-measures)
3. [Capability matrix](#capability-matrix)
4. [Repository layout](#repository-layout)
5. [Installation](#installation)
6. [Credentials](#credentials)
7. [Running experiments](#running-experiments)
8. [Usage](#usage)
9. [Extending the framework](#extending-the-framework)
10. [Methodology](#methodology)
11. [Notebooks](#notebooks)

---

## The framework

LLQM is organized around four abstractions. Each is an abstract base class with
a concrete data contract, and each is deliberately unaware of the others:

| Abstraction | Answers | Produces | Base class |
|---|---|---|---|
| **Workload** | what to run | `GeneratedProblem` — circuit, observables, and the ideal value fidelity is measured against | [`ProblemGenerator`](qem_profiler/workloads/base.py#L67) |
| **Backend** | where it runs | `ExecutionResult` — identically shaped whether it came from live hardware, a noise-model simulator, or an ideal simulator | [`BackendProvider`](qem_profiler/backends/base.py#L67) |
| **Technique** | how error is handled | `MitigatedResult` — mitigated value, fidelity, per-phase timings, and every underlying execution | [`QEMTechniqueBase`](qem_profiler/techniques/base.py#L80) |
| **Profiler** | what it cost | one time-series row per sampling interval, fused across active collectors | [`BaseProfiler`](qem_profiler/profiler/base.py) |

A technique prepares circuits and post-processes results; it never selects or modifies a
backend. A backend executes what it is handed and knows nothing about
mitigation. A workload knows neither. Every configurable aspect of a run is a
dataclass in [utils/config.py](qem_profiler/utils/config.py), so a pipeline
configuration is a value that can be constructed, serialized, and compared —
not a pattern of call sites.

That discipline is what makes the next step tractable: because no technique can
reach around and pin its own backend, something *above* both of them is free to
choose — which is exactly what an optimizer has to do.

### Where this is going

Today a caller specifies a configuration and LLQM executes and measures it. The
direction of the project is to invert that relationship: LLQM observes, then
decides.

| Capability | State |
|---|---|
| Hardware-aware layout selection | ESP and circuit-weighted error are computed and recorded on every run; nothing yet *selects* a layout from them, so physical qubits are whatever the transpiler's default picks. |
| Workload classification and candidate technique ranking | Planned. Technique and workload family are caller-specified. |
| Profile-driven technique selection and shot allocation | Planned. The per-technique cost and fidelity measurements a cost model would need are already collected. |
| Typed task decomposition and cross-job scheduling | Planned. Execution is a sequential loop today, which leaves the host idle during queue waits and the QPU idle during classical post-processing. |
| Resource provisioning | Planned. Classical mitigation work currently runs single-threaded. |
| Closed-loop feedback | Planned. Fidelity is computed and recorded per run; no edge yet feeds it back into a decision. |

Every one of these consumes measurements the framework already produces.
Extending this framework is possible, see 
[Extending the framework](#extending-the-framework).

---

## What LLQM measures

LLQM instruments a pipeline end to end. For a single run of one circuit under
one mitigation technique, it records:

- **Fidelity** — mitigated expectation value against the mirror-circuit ideal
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
interpretable.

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
| SQD | Qiskit / IBM addon | [techniques/sqd/ibm.py](qem_profiler/techniques/sqd/ibm.py) | Raises on circuits too wide for subspace diagonalization; the sweep skips those programs. Its config slot currently takes a `PECConfig`. |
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
  experiments/             The experiment sweep — see its README
    motivational_exp.py    Sweep driver
    plot_profiles.py       Plot resource-profiler CSVs as time series
    join_pyspy.py          Join py-spy speedscope traces to profiler CSVs
  sc_paper/                Analysis and figure generation for sweep results
  collecting_stats/        IBM QPU queue-depth and error-rate collection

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

Intel PCM additionally needs privileged access to uncore counters. A container
image carrying all of this is provided — see
[running in Docker](scripts/experiments/README.md#running-in-docker).

---

## Credentials

Runs against IBM hardware (and against the noise-model simulator, which fetches
its noise model from the live service) need an IBM Quantum Platform API token.

Create `apikey.json` in the repository root:

```json
{ "apikey": "<your-ibm-quantum-token>" }
```

**The sweep driver reads this file unconditionally at startup**, before it
inspects any other flag. Even a simulator-only run will fail without it.

The token can also be supplied through the `IBM_APIKEY` environment variable
when using the library directly; `BackendConfig.apikey` takes precedence.

To run with **no IBM account at all**, use the library directly with
`BackendType.IBM.FAKE_IBM` or `IDEAL` (see [Usage](#usage)). The sweep driver
does not expose those backend types.

---

## Running experiments

A ready-made sweep over backends, programs, techniques, and providers lives in
[scripts/experiments/](scripts/experiments/). It handles circuit loading,
technique configuration, profiler lifecycle, and result serialization, so a full
measurement campaign is one command.

**See [scripts/experiments/README.md](scripts/experiments/README.md)** for the
flag reference, run recipes, benchmark circuits, output format, and analysis
tooling. Start there if you want measurements rather than a library.

---

## Usage

The sweep driver is a thin loop over the library. Direct use is four objects:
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
absent, so the same call is portable across machines. The CSV it produces is one
row per sampling interval; its columns are documented under
[profiler CSVs](scripts/experiments/README.md#profiler-csvs).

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

## Methodology

### Layout quality

Every execution scores the physical qubits the circuit actually landed on,
against the backend's calibration data at that moment
([`compute_layout_error_metrics`](qem_profiler/utils/helpers.py#L78)):

- **Circuit-weighted average error** — per-instruction error rates weighted by
  how often each instruction appears in the transpiled circuit.
- **Expected Success Probability (ESP)** — the product of per-operation success
  probabilities across the circuit.

Both land in `backend_data.layout_metrics` on every result, alongside the full
calibration snapshot. This is what makes runs comparable across a drifting
device: two runs with different fidelity can be told apart as a technique
difference or a hardware-state difference.

---

## Notebooks

[notebooks/qem/](notebooks/qem/) contains per-technique walkthroughs — no
mitigation, readout mitigation, ZNE, and PEC — useful for seeing a single
technique end to end without the sweep's flag matrix.
[notebooks/collecting_stats/](notebooks/collecting_stats/) covers IBM job history
and usage estimation.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
