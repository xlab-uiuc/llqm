# Features

These are early feature-planning notes, not a list of current capabilities. See [Running LLQM](running-llqm.md) for supported behavior and the [capability report](../qem_profiler/docs/parity-progress.md) for validation status.

## Frontend-agnostic interface

Create a frontend-agnostic interface to convert inputs from different SDKs to the LLQM application object.

## Circuit / application classification

Based on the input circuit, figure out the circuit / application type and classify it.

## Multiple iterations and statistical aggregation

Quantum computation is stochastic. Can we run multiple iterations and statistically average or take the median?
Note: Create multiple tasks!
