"""Command-line entry point: ``python -m llqm run <file.qasm> ...`` or ``python -m llqm batch ...``."""

from llqm.interface import main

# Guarded: spawned worker processes (the telemetry sampler) re-import __main__.
if __name__ == "__main__":
    raise SystemExit(main())
