# QEM Profiler — Quantum Error Mitigation Resource Profiling Framework

A framework for profiling compute, memory and other resource bottlenecks in quantum computing pipelines, with deep analysis of how different QEM techniques, parameters, workloads and noise profiles (backends) affect execution time, resource consumption, and accuracy/fidelity.

## Architecture

## Quick Start

## Programmatic Usage

## Key Design Decisions

## Configuration Reference

## Extending the framework

### TODOs

* [ ] Workloads:
  * [ ] Create problem generator based on IBM's library for now, can expand later.
    * [ ] VQE generator
    * [X] Trotter circuits
    * [ ] SQD problems
    * [ ] QAOA problems
  * [ ] Create benchmark generator - list of circuits from existing and implemented benchmarks.
* [ ] Backends:
  * [ ] IBM backends
    * [ ] Real backend
    * [ ] Fake backends
    * [ ] Backends based on custom noise
    * [ ] Ideal backend
* [ ] Techniques:
  * [ ] ZNE
    * [ ] IBM based - will run only on real backends (none other)
    * [ ] Mitiq based - should run on all backends
  * [ ] PEC
    * [ ] IBM based - will run only real backends (none other) - to confirm
    * [ ] Mitiq based - should run on all backends
  * [ ] PNA
    * [ ] IBM based - works fully on real backends only.
      * [ ] Figure out a workaround for the noise-learner part which needs real backend.
* [ ] Figure out problem with GPU not being used in the computation
* [ ] Profiler:
  * [ ] Nvidia utilities for the gpu
  * [ ] perf for cpu profiling
  * [ ] heaptrack possibly for memory tracking
  * [ ] AMD microprof setup for CPU-GPU-memory interactions
  * [ ] Intel PCM integration (for intel systems)

## Requirements
