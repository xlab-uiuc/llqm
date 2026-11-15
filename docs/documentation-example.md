# Documentation outline — proposed

This is a sample structure for review, not a commitment to a documentation generator or published website. User-facing guides should describe released behavior; the design documents also contain planned behavior.

## Tutorials

Start with a complete small example before explaining options. Proposed sequence: local sampling, observable estimation, noisy simulation, one mitigation technique, profiling, and a reproducible experiment.

### Sample: your first local run

**Goal:** prepare a Bell state and inspect sampled counts. **Prerequisites:** Python 3.12, a repository checkout, and `python -m pip install -e .`. No credentials or quantum hardware are needed.

From the repository root, run:

```sh
python examples/quickstart.py
```

The example reads [bell.qasm](../examples/circuits/bell.qasm), executes it on local Aer, checks that the output contains only `00`/`11`, and checks that the counts sum to 1024. Both outcomes should occur with roughly equal frequency. Inspect the full result using:

```sh
llqm run examples/circuits/bell.qasm --shots 1024 --seed 7
```

Look for `status`, `final_artifact`, `provenance`, and execution records in the JSON output. No fidelity target was requested, so completion does not imply an assessed fidelity. A missing `llqm` command usually means the environment is not activated or the package has not been installed.

## How-to guides

Write one focused procedure per guide: choose an adapter, bind parameters, select a layout, set a shot budget, enable telemetry, run a configuration sweep, or investigate a failed job. Each guide should identify required extras and expected outputs. Use [Running LLQM](running-llqm.md) as the initial source.

## Reference

Document public Python entry points, CLI commands, TOML fields, technique options, and output schemas. Include units, defaults, supported combinations, and error behavior. Mark experimental APIs. Do not present private helper objects as stable public API.

## Architecture

Provide a short conceptual overview before linking the detailed [architecture](architecture.md) and [JobContext design](job-context-design.md). Explain task/continuation ownership, backend submission, provenance, profiling, and refresh with one small worked execution trace.

## Extension guides

Show how to add a technique, backend, frontend, or collector. Include the minimum interface, ownership constraints, registration, a small offline test, and failure handling. A new backend must state which usage and calibration evidence it can actually report.

## Documentation conventions

- Test runnable commands in CI where practical; separate local examples from hardware operations.
- Distinguish currently supported behavior from roadmap ideas.
- Keep large experiments and paper replication instructions separate from introductory tutorials.
- Use repository-relative links and public paper URLs once available; no workstation-specific paths.
- Link to one capability matrix instead of maintaining conflicting support lists.
