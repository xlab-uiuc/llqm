# LLQM: Low-Level Quantum Machine

<p align="center">
  <img src="assets/llqm-logo.svg#gh-light-mode-only" alt="LLQM — Continuous Profiling &amp; Optimization" width="400">
  <img src="assets/llqm-logo-dark.svg#gh-dark-mode-only" alt="LLQM — Continuous Profiling &amp; Optimization" width="400">
</p>

[![Tests](https://github.com/xlab-uiuc/llqm/actions/workflows/ci.yml/badge.svg)](https://github.com/xlab-uiuc/llqm/actions/workflows/ci.yml)
[![License: Apache 2.0](<https://img.shields.io/badge/license-Apache%202.0-blue.svg>)](LICENSE)

## Overview

LLQM is a profiling-guided framework for continuous optimization of QCSC workflows and Quantum-Classical pipelines. LLQM decomposes quantum-classical workflows into fine-grained tasks and captures their resource requirements, execution dependencies, and sensitivity to quantum hardware conditions. Through unified profiling of classical computation, QPU execution, and queue dependencies, LLQM identifies opportunities for cross-stage optimization. Guided by user-specified quality targets and resource budgets, the framework optimizes qubit layouts, algorithmic and execution configurations, dynamically refines resource estimates, and selectively updates hardware-dependent preparation as conditions change. By incorporating execution feedback within and across runs, LLQM enables adaptive, hardware-aware, and fidelity-aware workflow optimization while reducing the need for manual tuning.

LLQM is built for researchers and developers building workflows that combine quantum execution with classical preparation and analysis; and
building algorithms without the need of understanding the underlying workflows and software optimizations.

Since LLQM connects each execution to its inputs, outputs, configuration, backends, and resource evidences, it supports comparing diverse algorithmic implementations and studying how qubit layouts, configurations, and calibrations affect quality and cost.

LLQM currently supports the following features:
- Frontend-Agnostic user-interface:
  - input circuit with fidelity and resource constraints, technique and hardware preferences.
  - different frontend adapters: [OpenQASM](https://openqasm.com/), [Qiskit](https://www.ibm.com/quantum/qiskit).
  - application circuit generator
- Classifier:
  - workload classification and optimization decision filters
- LLQM Profiler:
  - Telemetry collector (mapped with QPU calibration data): per-pipeline and per-algorithmic phase CPU/GPU/QPU and memory usage.
  - (Resource cost, result-fidelity) models: cost-quality models created and refined from profiles collected over time.
- Pre-processing:
  - Efficient qubit-layout selection.
  - Efficient QEM algorithm, implementation and configuration selection.
  - Task decomposition
    - Creating hardware-aware dynamic typed-task directed-acyclic graph.
  - Resource Estimator and provisioner.
- Scheduling and Execution:
  - Typed task queues: cpu, gpu, qpu
  - Drift / Staleness gate: maintain validity + quality of qubit-layouts and dependent computation and artifacts.
  - Configurable scheduling policy planner
- Backend/Orchestrator-Agnostic execution interface:
  - Tasks sent to arbitrary backends/orchestrators: [IBM Quantum](https://www.ibm.com/quantum), HPC backends, [QFw](https://github.com/openQSE/QFw), local backends, [Aer](https://qiskit.github.io/qiskit-aer/) simulator.
- Result post-processing:
  - Result aggregation and fidelity estimation
  - Re-execution with pipeline optimization if fidelity constraint not met.
- Algorithms and applications:
  - Quantum error mitigation (QEM) - [ZNE](https://arxiv.org/abs/1612.02058), [PEC](https://arxiv.org/abs/2201.09866), [PNA](https://arxiv.org/abs/2606.20441).
  - Sample-based quantum diagonalization ([SQD](https://arxiv.org/abs/2405.05068)).

### How it works

```mermaid
flowchart LR
    Input[Qiskit / OpenQASM] --> Job[Application and job]
    Job --> Plan[Select and prepare work]
    Plan --> Execute[Classical / quantum execution]
    Execute --> Results[Collect and assess results]
    Results --> Output[Output and provenance]
    Results --> Plan
    Results -. observations .-> Profile[Profiler]
    Profile -. informs decisions .-> Plan
```

The [architecture guide](docs/architecture.md) explains the internal responsibilities. Classification and general quality prediction are research extensions, not automatic behavior promised by this diagram.

## Installation

Use Python 3.12 on Linux for the initially validated development setup. Broader platform support has not yet been established.

```sh
git clone https://github.com/xlab-uiuc/llqm.git
cd llqm
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The default installation provides local Qiskit/Aer execution. Select integrations as needed:

| Install                                           | Enables                                      |
| ------------------------------------------------- | -------------------------------------------- |
| `python -m pip install -e '.[mitiq]'`             | Mitiq ZNE and PEC                            |
| `python -m pip install -e '.[pna]'`               | PNA propagation                              |
| `python -m pip install -e '.[sqd]'`               | SQD solver                                   |
| `python -m pip install -e '.[twirling]'`          | Samplomatic twirling                         |
| `python -m pip install -e '.[ibm]'`               | Fake IBM QPU devices and Qiskit Runtime integration |
| `python -m pip install -e '.[telemetry,qasm3]'`   | psutil telemetry and OpenQASM 3 import       |
| `python -m pip install -e '.[all,dev]'`           | All integrations and contributor tools       |

Extras can be combined. Fake-device mitigation examples generally need `qiskit` plus the selected technique extra. Installing an integration does not submit hardware jobs. `requirements.txt` retains the legacy environment snapshot; it is not the default installation specification.

## Five-minute local example

From the repository root:

```sh
llqm run examples/circuits/bell.qasm --shots 1024 --seed 7
python examples/quickstart.py
```

The CLI prints a JSON job summary. The Python example prints a compact summary resembling:

```text
Status: completed
Counts: {'00': ..., '11': ...}
Total shots: 1024
```

The counts should add to 1024; individual counts fluctuate. This uses a noiseless local simulator and needs no credentials. Completion without a quality target does not claim measured fidelity.

## Supported capabilities

| Area         | Current scope                                                                             |
| ------------ | ----------------------------------------------------------------------------------------- |
| Inputs       | Qiskit circuits and OpenQASM; explicit mirror benchmarks and Trotter workloads            |
| Execution    | Local CPU, process-isolated CPU, noiseless/noisy Aer, IBM adapter                         |
| Applications | Unmitigated sampling/estimation, ZNE, PEC, PNA pre/post variants, SQD                     |
| Decisions    | Explicit selections, layout scoring, measured configuration models, drift refresh         |
| Evidence     | Task/continuation observations, resource evidence labels, reference-based quality metrics |
| Experiments  | Configuration sweeps, independent repetitions, exports and telemetry summaries            |

Support depends on the technique/backend combination. Read the [running guide](docs/running-llqm.md) for options and the [validation matrix](qem_profiler/docs/parity-progress.md) for limitations. Unknown resource measurements remain unknown; see [budget accounting and completion policy](docs/job-context-design.md#budget-accounting-and-attempts) before relying on hard-limit guarantees.

## Documentation

- [Documentation outline and sample tutorial](docs/documentation-example.md)
- [Running LLQM](docs/running-llqm.md)
- [Examples](examples/README.md)
- [Migrating qem_profiler workflows](qem_profiler/docs/migration-guide.md)
- [Architecture](docs/architecture.md) and [JobContext design](docs/job-context-design.md)
- [Release process](docs/releasing.md)

## Development and contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks, and extension expectations. Architecture changes should be discussed in an issue before broad implementation.

## Project status and roadmap

LLQM is research software under active development; interfaces may change before 1.0. The `qem_profiler` directory is the legacy implementation and comparison reference.

## License

LLQM is licensed under the [Apache License 2.0](LICENSE).