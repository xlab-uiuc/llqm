# LLQM: Low Level Quantum Machine

Experimenting on different strategies and incorporate them into our core-framework.

## Running

Run an OpenQASM circuit end to end on a local, noiseless Aer simulator (no credentials or network needed):

```sh
python -m llqm run qem_profiler/experiments/vqe_n4.qasm --shots 4096 --seed 1234
```

See [docs/running-llqm.md](docs/running-llqm.md) for options, supported inputs, and deferred behavior, and [docs/architectural_plan.md](docs/architectural_plan.md) for the design.
