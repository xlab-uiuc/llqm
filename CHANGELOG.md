# Changelog

Record user-visible changes here. Release dates are added when a release is actually published.

## Unreleased

### Added

- LLQM task-based execution, mitigation and SQD workflows, profiling, and experiment tooling; see the [capability matrix](qem_profiler/docs/parity-progress.md#capability-status) for validation limits.
- Standalone Bell-circuit quickstart and a small local experiment.
- Contributor guidance, documentation outline, issue/PR templates, and CI checks.

### Changed

- Package dependencies are separated into a local-execution base and optional integrations.
- README now distinguishes implemented functionality, incomplete parity, and pending hardware validation.

### Known limitations

- See [current limitations](docs/running-llqm.md#limitations) and [capability status](qem_profiler/docs/parity-progress.md).
- Package metadata currently uses version `0.1.0`; this entry does not assert a published release.
