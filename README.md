# LLQM: Low Level Quantum Machine

LLQM runs quantum programs through a profiling-driven task runtime: typed CPU and QPU tasks, artifacts, continuations, and a JobContext that owns readiness, validity, and accounting. It provides unmitigated execution, ZNE, PEC, PNA, SQD, provider-managed IBM mitigation, layout and configuration decisions, drift recovery, profiling, and experiment workflows.

## Running

```sh
pip install -e .
llqm run qem_profiler/experiments/vqe_n4.qasm --shots 4096 --seed 1234
llqm run qem_profiler/experiments/vqe_n4.qasm --mirror --technique zne --device fake_fez --fidelity-target 0.5
llqm experiment examples/experiments/offline_suite.toml --output-dir out/suite
```

- [docs/running-llqm.md](docs/running-llqm.md): commands, techniques, backends, constraints, decisions, profiling.
- [docs/migration-guide.md](docs/migration-guide.md): mapping the `qem_profiler` experiment workflows to LLQM.
- [docs/parity-progress.md](docs/parity-progress.md): capability status and validation.
- [docs/architectural_plan.md](docs/architectural_plan.md) and [docs/job-context-design.md](docs/job-context-design.md): the design.
