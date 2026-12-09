<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/llqm-logo-dark.svg">
    <img alt="LLQM — The Quantum Observability Stack" src="assets/llqm-logo.svg" width="260">
  </picture>
</p>

<h2 align="center">
  The Quantum Observability Stack
</h2>

<p align="center">
  <a href="https://github.com/xlab-uiuc/llqm/actions/workflows/ci.yml">
    <img src="https://github.com/xlab-uiuc/llqm/actions/workflows/ci.yml/badge.svg" alt="Tests">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache 2.0">
  </a>
  <a href="pyproject.toml">
    <img src="https://img.shields.io/badge/python-3.12%2B-blue.svg" alt="Python 3.12+">
  </a>
</p>

**LLQM** (*Low-Level Quantum Machine*) is an open-source observability framework for quantum-classical stacks. It continuously profiles executions across every layer—from input circuits and transpilation to error mitigation, classical HPC stages, and live QPU hardware state—to produce structured, layer-specific metrics that drive optimization policies.

Beyond collecting telemetry, LLQM identifies and exposes the **cross-layer data and metrics** that matter across stack boundaries. For example, surfacing live hardware calibration metrics up to the application layer improves circuit mapping and configuration directly, increasing result fidelity while reducing both quantum and classical resource usage. By turning low-level system telemetry into clean **metrics and information abstractions**, LLQM decouples quantum application and algorithm development from hardware-specific tuning and systems expertise.

LLQM's goal is to make the quantum stack **understandable**, give application developers and algorithm researchers actionable **metrics and abstractions**, and make quantum-classical executions **reproducible**. In end-to-end evaluations on 156-qubit IBM Heron processors, simple policies built on LLQM metrics cut QPU time by up to **8.4×** and measurement shots by up to **231×** at matched or higher fidelity.

## Why LLQM?

A modern quantum workload is not a standalone circuit—it is a multi-stage quantum-classical pipeline spanning circuit generation, transpilation, qubit mapping, quantum execution, error mitigation, and classical post-processing. Existing workflow tools orchestrate jobs as black boxes, hiding where fidelity and compute budgets are actually lost:

- **Cross-layer coupling:** A decision in one layer reshapes outcomes across the entire pipeline. A poor physical qubit layout can collapse Zero-Noise Extrapolation (ZNE) fidelity to near zero or inflate Probabilistic Error Cancellation (PEC) QPU time by **1.8×**. Without profiling, **23.9%** of mitigated runs in our benchmarks yielded *lower* fidelity than running unmitigated while consuming up to **127×** more QPU time.
- **Heterogeneous quantum–classical bottlenecks:** Techniques and phases within the same workflow have drastically different resource footprints—QPU time can range from a few seconds to hundreds of seconds while classical mitigation consumes tens of thousands of CPU-seconds and gigabytes of DRAM bandwidth. Coarse job-level averages erase these bottlenecks.
- **Drifting hardware:** QPU noise profiles drift on timescales of minutes. Static qubit layouts and learned noise models often go stale while jobs wait in queues.
- **Reproducibility & expertise barrier:** Without linking results to exact configurations, calibration snapshots, and per-phase telemetry, runs are hard to reproduce—and getting good results requires deep expertise across hardware, mitigation, and HPC systems.

LLQM addresses this by decomposing workflows into fine-grained, typed tasks (`CPU`, `GPU`, `QPU`), profiling every task against the live device calibration snapshot, and exposing clean cross-layer metrics and pluggable policy interfaces so optimization adapts continuously instead of relying on static guesswork.

## Architecture

<p align="center">
  <a href="assets/llqm-architecture.png">
    <img src="assets/llqm-architecture.png" alt="LLQM observability and optimization architecture: workload classification, pre-processor, typed queues and drift gate, pre-schedule planner, executors, post-processor, and continuous profiler feedback loops" width="100%">
  </a>
</p>

LLQM turns each quantum-classical job into a measurable, adaptive five-stage pipeline:

1. **Workload Classifier** — ingests frontend-agnostic circuits along with user constraints (target fidelity, shot budgets, time budgets) and identifies workload properties and candidate techniques.
2. **Pre-Processor** — uses live calibration snapshots and profiler cost models to drive pluggable policies for hardware-aware **qubit layout selection** (ranked by Expected Success Probability and Circuit-Weighted Average error), **algorithm & configuration selection**, and **task decomposition** into typed CPU/GPU/QPU tasks with resource predictions.
3. **Typed Queues, Drift Gate & Pre-Schedule Planner** — stages ready work in resource-specific queues. Before QPU dispatch, the **Drift Gate** checks calibration freshness and triggers selective refreshes if hardware has drifted, while the planner coordinates cross-job dispatch.
4. **Executors** — dispatches tasks through a unified backend abstraction to local CPUs, isolated worker processes, noiseless or noisy Aer simulators, IBM Quantum QPUs, or external orchestrators and HPC backends.
5. **Post-Processor & Continuous Profiler** — aggregates results, checks fidelity constraints, triggers intra-job adaptation when targets are not met, and records structured per-phase telemetry in the **LLQM Profiler** to improve future cost models and policy decisions.

See the [architecture guide](docs/architecture.md) and [JobContext design](docs/job-context-design.md) for internal contracts and extension points.

## Key Capabilities

- **Continuous phase-level observability:** Records structured JSON telemetry (`observations.jsonl`, job summaries, and CSV/JSON exports) linking circuit features, technique and implementation, qubit layout, planned vs. execution calibration snapshots, queue wait vs. execution time, CPU/GPU/QPU usage (`psutil`, `perf`, `nvidia-smi`), and fidelity verdicts—explicitly labeling observed, estimated, and unavailable metrics.
- **Cross-layer metrics & pluggable policies:** Exposes hardware and runtime abstractions—including Expected Success Probability (`ESP`), Circuit-Weighted Average (`CWA`) error, and calibration freshness—through swappable layout (`EspLayout`, `TranspilerLayout`), placement (`BestPlacement`), configuration (`ConfigurationModel`), and drift-refresh policies.
- **Frontend- & backend-agnostic execution:** Accepts [OpenQASM 2/3](https://openqasm.com/) and [Qiskit](https://www.ibm.com/quantum/qiskit) circuits; runs across local CPUs, process-isolated workers, noiseless and fake-device [Qiskit Aer](https://qiskit.github.io/qiskit-aer/) simulators, and [IBM Quantum](https://www.ibm.com/quantum) hardware, with abstractions designed to compose with orchestrators such as [QFw](https://github.com/openQSE/QFw) and HPC schedulers.
- **Built-in mitigation & hybrid workflows:** Includes unmitigated sampling and observable estimation; Quantum Error Mitigation via [ZNE](https://arxiv.org/abs/1612.02058), [PEC](https://arxiv.org/abs/2201.09866), [PNA](https://arxiv.org/abs/2606.20441) (pre- and post-processing variants), and IBM Runtime mitigation (`TREX`, `ZNE`, `PEC`); and Sample-Based Quantum Diagonalization ([SQD](https://arxiv.org/abs/2405.05068)).
- **Reproducible benchmarking & sweeps:** Declarative experiment specifications support multi-backend configuration sweeps, independent repetitions with derived seeds, drift injection, and full provenance export.

## Installation

LLQM targets **Python 3.12+** on Linux:

```sh
git clone https://github.com/xlab-uiuc/llqm.git
cd llqm
python3.12 -m venv .venv
source .venv/bin/activate

# Core install (local CPU + Qiskit Aer simulation)
python -m pip install -e .

# Full install (adds Mitiq, PNA, SQD, IBM Runtime, twirling, telemetry, OpenQASM 3)
python -m pip install -e '.[all]'
```

Individual optional extras (`mitiq`, `pna`, `sqd`, `ibm`, `twirling`, `telemetry`, `qasm3`) are declared in [`pyproject.toml`](pyproject.toml).

## Quick Start

### Python API (no credentials required)

Run a Bell circuit locally on Aer and inspect its execution summary and telemetry:

```python
from llqm.core.job import describe_job
from llqm.interface import run_openqasm

job = run_openqasm("examples/circuits/bell.qasm", shots=1024, seed=7)
counts = job.artifacts[job.outcome.candidate_artifact_id].data
summary = describe_job(job)

print("Status:", job.outcome.status)
print("Counts:", dict(sorted(counts.items())))
print("Tasks recorded:", len(summary["tasks"]))
```

Or run the bundled quickstart script from the repository root:

```sh
python examples/quickstart.py
```

```text
Status: completed
Counts: {'00': ..., '11': ...}
Total shots: 1024
```

### Command-Line Interface

Run a single profiled experiment against a simulated IBM device snapshot (requires `.[ibm]`, no credentials needed):

```sh
llqm run examples/circuits/bell.qasm --technique unmitigated --backend-name ibm_fez --output-dir out/cli
```

Compare multiple techniques across backends with system telemetry enabled (`--profile`):

```sh
llqm batch examples/circuits/bell.qasm --technique unmitigated zne pna \
  --backend-name ibm_fez ibm_marrakesh --repetitions 3 --profile --output-dir out/batch
```

See [Running LLQM](docs/running-llqm.md) for real IBM Quantum execution (`--real`), configuration files, layout policies, and experiment specifications.

## Documentation

- [Running LLQM](docs/running-llqm.md) — CLI, Python API, techniques, backends, constraints, and profiling telemetry
- [Examples](examples/README.md) — local quickstarts and reproducible experiment suites
- [Architecture](docs/architecture.md) and [JobContext Design](docs/job-context-design.md) — system structure, ownership, and lifecycle contracts
- [Documentation Outline & Sample Tutorial](docs/documentation-example.md) — guided walkthrough
- [Release Process](docs/releasing.md) — packaging and versioning

## Contributing

We welcome contributions of new backend adapters, mitigation and hybrid algorithms, telemetry collectors, and optimization policies. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, test suites (`pytest`, `ruff`, `scripts/check_docs.py`), and pull request guidelines.

> **Status:** LLQM is under active pre-1.0 development and interfaces may evolve. The `qem_profiler/` directory retains the legacy prototype and comparison reference.

## License

LLQM is licensed under the [Apache License 2.0](LICENSE).
