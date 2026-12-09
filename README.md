<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/llqm-logo-dark.svg">
    <img alt="LLQM: The Quantum Observability Stack" src="assets/llqm-logo.svg" width="260">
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

**LLQM** (*Low-Level Quantum Machine*) is an open-source observability framework for the quantum-classical stack. It continuously profiles executions across every layer (input circuits, transpilation, error mitigation, classical compute, and live QPU state) to build layer-specific metrics that drive optimization policies.

By surfacing useful **cross-layer data and metrics** across stack boundaries, such as exposing hardware calibration data to the application layer to improve input circuits, result fidelity, and resource usage, LLQM turns raw telemetry into clean **information abstractions**. This decouples application and algorithm development from low-level hardware expertise, aiming to:

- **Improve understandability** of where fidelity and compute resources go across the quantum stack.
- **Provide metrics and abstractions** for application developers, algorithm researchers, and policy authors.
- **Enable reproducibility** by tying every run to its inputs, configuration, calibration snapshot, and telemetry.

## Why LLQM?

Quantum applications run as multi-stage quantum-classical pipelines, not standalone circuits. Treating them as black boxes hides three core problems:

- **Cross-layer coupling:** Local choices (like qubit layout or mitigation settings) reshape downstream fidelity and cost.
- **Heterogeneous workloads:** QPU, CPU, and GPU phases have very different compute and memory footprints that job-level averages hide.
- **Drifting hardware:** QPU noise drifts on the scale of minutes, turning static layouts and noise models stale before execution.

LLQM decomposes jobs into fine-grained typed tasks (`QPU`, `CPU`, `GPU`), profiles each task against the live calibration snapshot, and exposes pluggable interfaces for layout, configuration, scheduling, and drift-handling policies.

## Architecture

<p align="center">
  <a href="assets/llqm-architecture.png">
    <img src="assets/llqm-architecture.png" alt="LLQM architecture showing workload classification, pre-processor, typed queues, drift gate, planner, executors, post-processor, and continuous profiler loops" width="100%">
  </a>
</p>

See the [architecture guide](docs/architecture.md) and [JobContext design](docs/job-context-design.md) for component details.

## Features

- **Continuous telemetry:** Per-task JSON records of QPU/CPU/GPU time, memory, queue wait, calibration snapshots, and fidelity verdicts (`observations.jsonl`, CSV/JSON exports).
- **Cross-layer metrics & pluggable policies:** Built-in `ESP`, `CWA`, and calibration-freshness signals with swappable layout, placement, configuration, and drift policies.
- **Frontend- & backend-agnostic:** Supports [OpenQASM 2/3](https://openqasm.com/) and [Qiskit](https://www.ibm.com/quantum/qiskit) across local CPU/process workers, [Qiskit Aer](https://qiskit.github.io/qiskit-aer/) (noiseless and fake-device), and [IBM Quantum](https://www.ibm.com/quantum) hardware.
- **Built-in pipelines:** Unmitigated sampling/estimation, error mitigation ([ZNE](https://arxiv.org/abs/1612.02058), [PEC](https://arxiv.org/abs/2201.09866), [PNA](https://arxiv.org/abs/2606.20441), IBM Runtime `TREX`/`ZNE`/`PEC`), [SQD](https://arxiv.org/abs/2405.05068), and reproducible experiment sweeps.

## Quick Start

Requires **Python 3.12+** on Linux:

```sh
git clone https://github.com/xlab-uiuc/llqm.git && cd llqm
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e .          # core (local CPU + Aer)
# python -m pip install -e '.[all]' # optional: Mitiq, PNA, SQD, IBM Runtime, telemetry
```

Run a local Bell-circuit example (no credentials required):

```python
from llqm.core.job import describe_job
from llqm.interface import run_openqasm

job = run_openqasm("examples/circuits/bell.qasm", shots=1024, seed=7)
print(job.outcome.status, job.artifacts[job.outcome.candidate_artifact_id].data)
print("Recorded tasks:", len(describe_job(job)["tasks"]))
```

Or run from the CLI (with `.[ibm]` installed for simulated IBM snapshots, no credentials needed):

```sh
python examples/quickstart.py
llqm run examples/circuits/bell.qasm --technique unmitigated --backend-name ibm_fez --output-dir out/cli
```

## Documentation

- [Running LLQM](docs/running-llqm.md): CLI, Python API, backends, techniques, constraints, and telemetry
- [Examples](examples/README.md): quickstarts and experiment suites
- [Architecture](docs/architecture.md) & [JobContext Design](docs/job-context-design.md): internals and extension points
- [Tutorial](docs/documentation-example.md) | [Release Process](docs/releasing.md) | [Contributing](CONTRIBUTING.md)

> LLQM is under active pre-1.0 development; interfaces may evolve. `qem_profiler/` holds the legacy reference implementation.

## License

[Apache License 2.0](LICENSE).
