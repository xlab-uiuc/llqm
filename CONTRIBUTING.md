# Contributing to LLQM

LLQM is research software under active development. Bug reports, reproducible experiments, documentation improvements, and implementations are welcome.

## Set up a development environment

Use Python 3.12 on Linux, the initial CI target:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[all,dev]'
```

The workspace's `.python-version` may refer to a maintainer's local pyenv environment; contributors can use the explicit interpreter above. It is not an installation prerequisite.

## Run checks

```sh
python -m pytest -q
python -m ruff check llqm tests scripts/check_docs.py examples/quickstart.py
python -m ruff format --check scripts/check_docs.py examples/quickstart.py
python scripts/check_docs.py
python examples/quickstart.py
python -m build
python -m twine check dist/*
```

CI uses mocked IBM responses and local Aer execution. Do not add tests that contact IBM services or submit hardware jobs to the ordinary suite. Platform-specific telemetry should report unavailable evidence or skip its hardware-dependent check when the required tool/device is absent.

## Code and tests

- Follow the surrounding code style; keep docstrings and comments concrete and readable.
- Keep independently reusable types and helpers in `llqm/common`; keep algorithm-specific helpers with their owners.
- Preserve ownership: JobContext manages readiness and accounting, techniques construct work, adapters execute it, and the Post-processor collects results and invokes continuations.
- Add focused regression tests for changed behavior. For numerical work, explain the reference, seeds, and tolerance rather than assuming a legacy output is correct.
- Update examples and documentation when interfaces or supported combinations change.

The initial Ruff gate checks syntax and selected correctness errors across the code. Formatting is enforced on the new example/check scripts; a project-wide formatting migration should be a separate change, not mixed into algorithm work.

`scripts/check_docs.py` discovers root Markdown files and documents under `docs`, `examples`, `.github`, and `qem_profiler/docs`, including untracked files. It checks local Markdown destinations and HTML image sources, including both README logo variants. It does not check external URLs or heading anchors. Update relative links when moving documents; archived plans live in `docs/archive` and legacy migration/parity notes in `qem_profiler/docs`.

## Propose a change

For a bug, include the LLQM commit/version, Python and dependency versions, a small local reproducer, and expected versus actual behavior. Remove credentials and private provider data from logs.

For a new technique, backend, or architectural change, start an issue explaining the workflow, ownership, payload contracts, and validation strategy. Reference [the architecture](docs/architecture.md). Keep implementation-specific objects internal until a shared abstraction is needed.

Open a pull request describing the problem, resulting behavior, checks run, and remaining limits. Avoid unrelated refactors. Maintainers review changes before merging; contributors are not expected to run paid hardware experiments.
