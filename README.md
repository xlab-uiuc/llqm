# LLQM: Low-Level Quantum Machine

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/llqm-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/llqm-logo.svg">
    <img src="assets/llqm-logo.svg" alt="LLQM — Continuous Profiling &amp; Optimization" width="400">
  </picture>
</p>

[![Tests](https://github.com/xlab-uiuc/llqm/actions/workflows/ci.yml/badge.svg)](https://github.com/xlab-uiuc/llqm/actions/workflows/ci.yml)
[![License: Apache 2.0](<https://img.shields.io/badge/license-Apache%202.0-blue.svg>)](LICENSE)

## Introduction

LLQM is a quantum–classical execution and profiling framework for researchers and developers building workflows that combine quantum execution with classical preparation and analysis. Quantum error mitigation (QEM) and sample-based quantum diagonalization (SQD) are its current applications.

LLQM connects each execution to its inputs, outputs, configuration, backend, and resource evidence. It supports comparing implementations and studying how layout, configuration, and calibration affect quality and cost.

### What can I run today?

Run local sampling and observable estimation on Qiskit Aer, explore noisy-device simulations, and execute ZNE, PEC, PNA, and SQD workflows. IBM integrations have offline tests; live-hardware validation remains pending. Some legacy profiling and learned-noise workflows are still incomplete. See the [capability status](qem_profiler/docs/parity-progress.md) and [current limitations](docs/running-llqm.md#limitations).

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
| `python -m pip install -e '.[mitiq]'`           | Mitiq ZNE and PEC                            |
| `python -m pip install -e '.[pna]'`             | PNA propagation                              |
| `python -m pip install -e '.[sqd]'`             | SQD solver                                   |
| `python -m pip install -e '.[twirling]'`        | Samplomatic twirling                         |
| `python -m pip install -e '.[ibm]'`             | Fake IBM devices and IBM Runtime integration |
| `python -m pip install -e '.[telemetry,qasm3]'` | psutil telemetry and OpenQASM 3 import       |
| `python -m pip install -e '.[all,dev]'`         | All integrations and contributor tools       |

Extras can be combined. Fake-device mitigation examples generally need `ibm` plus the selected technique extra. Installing an integration does not submit hardware jobs. `requirements.txt` retains the legacy environment snapshot; it is not the default installation specification.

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

## Research and reproducibility

Record the LLQM version/commit, dependency versions, seeds, backend, calibration basis, and experiment configuration alongside results. A mirror-observable quality score is a benchmark proxy, not a general quantum-state fidelity measurement.

**To complete:** add public paper/preprint links and an archived reproducibility package. Development references in `papers/` can be local symlinks and are not prerequisites for using LLQM.

## Development and contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks, and extension expectations. Architecture changes should be discussed in an issue before broad implementation.

## Project status and roadmap

LLQM is research software under active development; interfaces may change before 1.0. The `qem_profiler` directory is the legacy implementation and comparison reference.

**To complete:** agree the first public release scope, supported platform matrix, and maintenance expectations.

## Citation

**To complete:** confirm the software author list, preferred paper, release date, and archival identifier before adding `CITATION.cff`. Until then, identify the repository URL and exact commit in reproducibility records; no DOI or publication metadata is implied.

## License

LLQM is licensed under the [Apache License 2.0](LICENSE). Optional dependencies retain their own licenses.

## Acknowledgments

**To complete:** acknowledge contributors, institutions, funding, and upstream projects. LLQM integrates Qiskit/Aer and optional algorithm and profiling libraries; retain applicable notices when migrating their code.
