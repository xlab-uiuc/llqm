# Releases and packaging

## Version policy

Use `MAJOR.MINOR.PATCH`. Before 1.0, a minor release may change public interfaces; describe migrations in the changelog. Patch releases should preserve the public interface. The version in `pyproject.toml` is the package source of truth.

The current `0.1.0` metadata is not evidence of a published PyPI release. The repository uses source-install instructions until maintainers confirm the package name, publication destination, and release ownership.

The source archive includes documentation and examples. Large legacy research fixtures and locally linked papers are not bundled; use a repository checkout for the complete legacy-comparison test suite.

## Dependencies

Base dependencies cover local Qiskit/Aer execution. Extras cover Mitiq, PNA, SQD, twirling, IBM/fake devices, telemetry, and OpenQASM 3. `all` installs the integrations and `dev` installs contribution tools. Initial integration pins match the reviewed environment; expand version ranges after validating compatibility.

`requirements.txt` is retained as a legacy environment snapshot, including exploratory tools. It no longer supplies wheel dependencies. Capture a resolved environment with experimental results when reproducing research.

## Before a release

1. Review open correctness issues and the capability matrix. Identify exactly what is supported and what remains experimental.
2. Confirm Apache-2.0 metadata matches `LICENSE`, and retain upstream attribution.
3. Finalize the README, citation metadata, public paper links, and release notes.
4. Run the complete offline suite, documentation checks, and CI. Confirm no test requires credentials.
5. Build both distributions with `python -m build`, then run `python -m twine check dist/*`.
6. Install the wheel in a fresh virtual environment. From outside the checkout, run the copied quickstart and check `llqm --help`. Repeat with the source distribution before publishing.
7. Update the version/changelog, tag the reviewed commit, and create release notes stating validation and remaining gaps.
8. Publish artifacts only through a maintainer-controlled release process. Package-index publishing and GitHub releases are not performed by the ordinary CI workflow.

## CI scope

The proposed GitHub workflow targets Python 3.12 on Ubuntu. It checks lint, focused formatting, local documentation links, the full offline test suite, wheel/sdist builds, and a base-only installed-wheel smoke test. Broader Python/OS support should be added after compatibility work, especially for Unix-specific process telemetry.

Hardware validation, GPU/vendor telemetry validation, PyPI publication, DOI archival, and a hosted documentation site remain separate release activities.
