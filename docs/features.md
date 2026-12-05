# Features

These are early feature-planning notes, not a list of current capabilities. See [Running LLQM](running-llqm.md) for supported behavior and the [capability report](../qem_profiler/docs/parity-progress.md) for validation status.

## Backend Configuration

Backend types are too specific, suggest changing to:
```
AER -> Simulator           # noiseless, fake-device, or explicit noise model
IBM -> Hardware           # IBM Quantum hardware
```
Overall system should not need to care about the vendor or hardware type
(weather it's a cloud API or local QPU), that should be abstracted behind the backend.

## Frontend-agnostic interface

Create a frontend-agnostic interface to convert inputs from different SDKs to the LLQM application object.

## Circuit / application classification

Based on the input circuit, figure out the circuit / application type and classify it.

## Multiple iterations and statistical aggregation

Quantum computation is stochastic. Can we run multiple iterations and statistically average or take the median?
Note: Create multiple tasks!

## Backend cost exposure

Backends (or adaptors) should have the ability to expose costs.
For example, an adaptor can expose the cost per QPU second.
We can take this into account when choosing which backend to run on.

## pydantic validators

We can greatly simplify the dataclasses and validators by using pydantic to automatically validate parameter values.
This will require a pretty large rewrite.

## Interface

Currently, it seems like it is very IBM oriented. This is fine for now,
but I think at some point we should have a more generic entrypoint,
or have an interface specifically for using IBM backends.

## Classifiers

We need to implement classifiers, and we need to have the interface (or whatever is submitting jobs) to use these.

## Database integration

We have LOTS of data that is laying around in different classes.
Maybe it would be useful to support storing this data in a non-volatile database of some kind
instead of in-memory?
This should be an optional feature.

## QEM Selection Policy

Do we need a user policy for choosing the QEM method/parameters?
Should this go before or after the layout/backend selection?
Personally I think it must go after (so we have a good understanding of the errors present).
