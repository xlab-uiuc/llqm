# Examples

Run these from a checkout after installing LLQM. The quickstart uses only the default dependencies and can also be copied alongside its `circuits` directory to run against an installed wheel.

| Example | Command | Requirements | Expected result |
| --- | --- | --- | --- |
| Bell sampling | `python examples/quickstart.py` | Base installation; seconds on a typical laptop | Completed job, 1024 total shots, only `00`/`11` |
| CLI run | `llqm run examples/circuits/bell.qasm --technique unmitigated --backend-name ibm_fez --output-dir out/cli` | `.[ibm]` (fake device snapshot) | Mirrored Bell circuit on `fake_fez`; job summary and `summary.csv` |
| Small experiment | `python -c "from llqm.experiments.runner import load_spec, run_experiment; run_experiment(load_spec('examples/experiments/quickstart.toml'), output_dir='out/quickstart')"` | Base installation | Job summaries and observations |
| Mitigation comparison | `python -c "from llqm.experiments.runner import load_spec, run_experiment; run_experiment(load_spec('examples/experiments/offline_suite.toml'), output_dir='out/suite')"` | `.[all]`; legacy circuit fixtures in the checkout | Multiple technique results; potentially substantial runtime |
| Layout and configuration sweep | `python -c "from llqm.experiments.runner import load_spec, run_experiment; run_experiment(load_spec('examples/experiments/configuration_matrix.toml'), output_dir='out/configuration-matrix')"` | `.[all]`; legacy fixtures; larger memory/time budget | Good/bad-layout sweep; full-size validation remains pending |
| Configuration/layout study | `python -c "from llqm.experiments.runner import load_spec, run_experiment; run_experiment(load_spec('examples/experiments/end_to_end.toml'), output_dir='out/end-to-end')"` | `.[all]`; legacy fixtures; larger memory/time budget | Model/layout comparison; known model-layout and drift-timer issues |

The larger research experiments are not five-minute tutorials. Their exact runtime and memory depend on workload, settings, and hardware. They use fake-device simulation, not IBM hardware. See [migration notes](../qem_profiler/docs/migration-guide.md) for workflow assumptions.

Experiment file paths currently resolve from the working directory. Use the repository root for the supplied specifications. Public examples do not need the locally linked papers.

The Bell examples are the small installation checks used by CI. The three larger research experiments are not run in full by CI. Smaller checks exercise their execution paths, but the model-layout and drift-timer issues affect `end_to_end.toml`; full-size validation of the configuration matrix remains pending. PEC exceeded the timeout in the latest bounded offline-suite check. See [current limitations](../docs/running-llqm.md#limitations) before interpreting experiment results.
