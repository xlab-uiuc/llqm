"""Accepting application requests and returning job outcomes.

``run_openqasm`` runs one OpenQASM program end to end on a fresh runtime
and returns its job, whose records stay inspectable; ``run_program`` does
the same with any technique, observables, and runtime configuration.
``llqm.core.job.describe_job`` summarizes a job as JSON. ``main`` is the
``llqm`` command-line entry point, with ``run`` (one program, one
technique, one backend) and ``batch`` (every combination of several); its
arguments mirror qem_profiler's motivational_exp.py.
"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Literal

from llqm.applications.classifier import BaseClassifier
from llqm.applications.workloads import average_z_observable, mirror_application, with_exact_references
from llqm.common.types import JSONObject
from llqm.config import load_config
from llqm.core.application import Constraints, Hints
from llqm.core.job import JobContext, JobStatus
from llqm.experiments.runner import run_experiment
from llqm.frontends.openqasm import OpenQASMFrontend
from llqm.frontends.qiskit import to_sparse_pauli_op
from llqm.master import LLQMMaster, default_backends
from llqm.policy.layout import EspLayout

__all__ = ["main", "run_openqasm", "run_program"]


def run_openqasm(source: str | Path, *, shots: int = 1024, seed: int | None = None,
                 optimization_level: int = 0, technique: str = "unmitigated", backend: str = "aer",
                 constraints: Constraints | None = None, timeout: float | None = None) -> JobContext:
    """Run an OpenQASM program or file on a local runtime and return the ended job.

    The technique and backend are selected explicitly. The default
    runtime provides the local CPU backend and a noiseless Aer simulator.
    A job still running after ``timeout`` seconds is ended as CANCELLED
    and its queued work is cancelled. A submission already running on a
    backend cannot be interrupted, so this returns only after it finishes;
    ``timeout`` bounds the job's outcome, not the wall time of the call.
    """

    if constraints is None:
        constraints = Constraints()

    application = OpenQASMFrontend().convert(
        source, hints=Hints(techniques=(technique,), backends=(backend,)), constraints=constraints,
    )
    options = {"shots": shots, "seed": seed, "optimization_level": optimization_level}
    with LLQMMaster() as master:
        job = master.submit(application, technique_options=options)
        try:
            master.wait(job, timeout)
        except TimeoutError:
            if job.status is JobStatus.ACTIVE:
                job.terminate(JobStatus.CANCELLED, reason=f"not finished within {timeout} s")
                master.job_changed(job)
    return job


def run_program(source: str | Path, *, technique: str = "unmitigated", backend: str = "aer",
                technique_options: dict | None = None, observables: tuple[str, ...] = (), mirror: bool = False,
                references: str | None = None, constraints: Constraints | None = None, device: str | None = None,
                config: str | Path | None = None, layout: str | None = None, layout_options: dict | None = None,
                timeout: float | None = None, observations_path: str | Path | None = None, classifier: BaseClassifier | None = None) -> JobContext:
    """Run a QASM program with any technique on a configured or default runtime; return the ended job.

    ``observables`` are Pauli labels or ``average_z``; ``mirror`` applies
    the explicit mirror transformation; ``references="statevector"``
    attaches exact references; ``device`` adds a fake-device Aer backend
    named ``device``; ``config`` loads a runtime configuration instead.
    ``layout`` names an ``EspLayout`` strategy (``esp_best``, ``esp_worst``
    or ``transpiler``) configured with ``layout_options``; without it the
    transpiler chooses the layout.
    """
    
    if constraints is None:
        constraints = Constraints()

    # Built first, so an unknown strategy or option fails before any work starts.
    layout_policy = EspLayout(layout, **(layout_options or {})) if layout else None
    hints = Hints(techniques=(technique,), backends=(backend,))
    application = OpenQASMFrontend().convert(source, hints=hints, constraints=constraints)
    n = application.program.num_qubits

    # Do we need to preform classification?

    if classifier is not None:

        application = application.with_classification(classifier.classify(application))

    if observables:
        application = replace(application, observables=tuple(
            average_z_observable(n) if o == "average_z" else to_sparse_pauli_op(o, n) for o in observables))
    if mirror:
        application = mirror_application(application)
    elif references == "statevector" and application.observables:
        application = with_exact_references(application)
    if config is not None:
        master = LLQMMaster.from_config(load_config(config), layout_policy=layout_policy)
    else:
        from llqm.backends.ibm.aer import AerAdapter

        backends = list(default_backends()) + ([AerAdapter(backend_id="device", device=device)] if device else [])
        master = LLQMMaster(backends=backends, layout_policy=layout_policy)
    with master:
        job = master.submit(application, technique_options=technique_options or {})
        try:
            master.wait(job, timeout)
        except TimeoutError:
            if job.status is JobStatus.ACTIVE:
                job.terminate(JobStatus.CANCELLED, reason=f"not finished within {timeout} s")
                master.job_changed(job)
    if observations_path is not None:
        master.profiler.export(observations_path)
    return job


# Teqniques to run, defines the QEM method and backend
TECHNIQUES = ("unmitigated", "measurement-mitigated", "zne", "zne-optimized", "zne-ibm", "pec",
              "pec-optimized", "pec-ibm", "pna", "pna-optimized", "pna-post", "sqd")

# IBM Runtime mitigation (including TREX) needs a cloud session.
HARDWARE_ONLY_TECHNIQUES = frozenset({"measurement-mitigated", "zne-ibm", "pec-ibm"})

# LLQM's ZNE compiles folds at level 0; a higher level can cancel them.
LEVEL_ZERO_TECHNIQUES = frozenset({"zne", "zne-optimized"})

# Default IBM backends to run on
DEFAULT_BACKENDS = ("ibm_kingston", "ibm_fez", "ibm_marrakesh")

# Default API key file
DEFAULT_API_FILE = Path(__file__).resolve().parents[1] / "apikey.json"

# Default output directory for results
DEFAULT_OUTPUT_DIR = Path.home() / "data" / "motivational_experiments"

# Legacy ProblemConfig default; LLQM's own default is 1024.
SHOTS = 4096

# Worker count of the legacy optimized PEC. PEC sampling is CPU-bound Python, so
# it runs in worker processes: threads would contend for the GIL and inflate
# every task's measured time.
PROCESS_WORKERS = 32

# PEC always draws max_num_samples, as legacy runs did (the precision is never
# reachable), and samples in worker processes.
_PEC = {"noise_model": "local_depolarizing", "mode": "barrier", "precision": 1e-6, "process_isolation": True}
_ZNE = {"scale_factors": [1, 3, 5, 7], "extrapolators": ["linear", "polynomial", "exponential", "richardson"]}
_PNA = {"max_err_terms": 10_000, "max_obs_terms": 10_000}

# Each technique name and the LLQM technique and options it runs, taken from
# the legacy script's unprofiled branch. Legacy sequential runs use barrier mode.
TECHNIQUE_PRESETS: dict[str, tuple[str, JSONObject]] = {
    "unmitigated": ("unmitigated", {}),
    "measurement-mitigated": ("ibm_estimator", {"mitigation": "trex"}),
    "zne": ("zne", {**_ZNE, "folding_methods": ["global", "random"], "mode": "barrier"}),
    "zne-optimized": ("zne", {**_ZNE, "folding_methods": ["global"], "mode": "pipelined"}),
    "zne-ibm": ("ibm_estimator", {"mitigation": "zne", "zne": {
        "noise_factors": [1, 3, 5, 7],
        "extrapolator": ["linear", "polynomial_degree_2", "exponential", "double_exponential"]}}),
    "pec": ("pec", {**_PEC, "max_num_samples": 100}),
    "pec-optimized": ("pec", {**_PEC, "max_num_samples": 32}),
    "pec-ibm": ("ibm_estimator", {"mitigation": "pec", "pec": {"max_overhead": 100.0}}),
    "pna": ("pna", {**_PNA, "num_terms_to_measure": 500}),
    "pna-optimized": ("pna", {**_PNA, "num_terms_to_measure": 500, "precision_tier_fractions": [0.7, 0.2, 0.07],
                              "num_processes": 16}),
    "pna-post": ("pna", {**_PNA, "variant": "post"}),
    "sqd": ("sqd", {}),
}


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return value


def _add_common_arguments(parser: argparse.ArgumentParser, *, batch: bool) -> None:
    """Arguments that are shared between run and batch."""
    many = {"nargs": "+"} if batch else {}
    parser.add_argument("--technique", required=True, choices=TECHNIQUES, metavar="TECHNIQUE", **many,
                        help=("techniques to run (several allowed)" if batch else "technique to run")
                             + f": {', '.join(TECHNIQUES)}")
    if batch:
        parser.add_argument("--backend-name", nargs="+", default=None,
                            help=f"IBM backends to run on (default: {' '.join(DEFAULT_BACKENDS)}; "
                                 "without --real, those with no fake snapshot are skipped)")
    else:
        parser.add_argument("--backend-name", required=True, help="IBM backend to run on (e.g. ibm_fez)")
    parser.add_argument("--real", action="store_true",
                        help="run on the real QPU instead of a simulator with the backend's noise")
    parser.add_argument("--api-file", type=Path, default=DEFAULT_API_FILE,
                        help="JSON file holding the IBM Quantum API key (default: apikey.json at the repo root)")
    parser.add_argument("--api-key", default=None,
                        help='name of the key under "_all_keys" in --api-file (default: its "apikey")')
    parser.add_argument("--optimization", action="store_true",
                        help="transpile at optimization level 3 instead of 0")
    parser.add_argument("--profile", action="store_true", help="record resource usage while each run executes")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="results go in a timestamped directory under this one (default: %(default)s)")
    parser.add_argument("--verbose", action="store_true", help="log at INFO instead of WARNING")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llqm", description="Low-Level Quantum Machine")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run one program with one technique on one backend",
                              description="Run one OpenQASM program with one technique on one backend.")
    run.add_argument("source", type=Path, help="OpenQASM file")
    _add_common_arguments(run, batch=False)

    batch = commands.add_parser("batch", help="run every combination of programs, techniques, and backends",
                                description="Run every program with every technique on every backend, "
                                            "--repetitions times. The arguments are those of run, except "
                                            "that programs, techniques, and backends may be repeated.")
    batch.add_argument("sources", type=Path, nargs="*", metavar="source", help="OpenQASM files")
    batch.add_argument("--qasm-path", type=Path, default=None,
                       help="directory searched recursively for .qasm files")
    batch.add_argument("--path-file", type=Path, default=None,
                       help="text file of .qasm paths, one per line, relative to the file's directory")
    batch.add_argument("--repetitions", type=_positive_int, default=1,
                       help="times to repeat every combination (default 1)")
    _add_common_arguments(batch, batch=True)
    return parser


def _programs(args: argparse.Namespace) -> list[Path]:
    """Return the QASM files to run"""
    if args.command == "run":
        return [args.source]
    programs = list(args.sources)
    if args.qasm_path is not None:
        programs += args.qasm_path.rglob("*.qasm")
    if args.path_file is not None:
        for line in args.path_file.read_text().splitlines():
            if not line.strip():
                continue
            path = args.path_file.parent / line.strip()
            if path.is_file() and path.suffix == ".qasm":
                programs.append(path)
            else:
                logging.getLogger(__name__).warning("skipping invalid QASM path in %s: %s", args.path_file, path)
    return list(dict.fromkeys(programs))


def _simulated_device(name: str) -> str:
    """Return the fake snapshot that simulates IBM backend ``name`` (``ibm_fez`` -> ``fake_fez``)."""
    return "fake_" + name.removeprefix("ibm_")


def _requested_backends(args: argparse.Namespace) -> list[str]:
    """Return the backend names asked for, defaults included, without duplicates."""
    if args.command == "run":
        return [args.backend_name]
    return list(dict.fromkeys(args.backend_name or DEFAULT_BACKENDS))


def _resolve_backends(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[str]:
    """Return the backends to run on, rejecting simulated backends that have no fake snapshot.

    Certain backends are incompatible with the AER simulator as they have no fake snapshot.
    If real mode is not enabled, then we check that every backend can be simulated and reject those that cannot.
    """
    names = _requested_backends(args)
    if args.real:
        return names
    try:
        from llqm.backends.ibm.aer import fake_device_names

        available = set(fake_device_names())
    except ModuleNotFoundError:
        return names  # run_experiment reports the missing dependency.
    missing = [name for name in names if _simulated_device(name) not in available]
    if missing and (args.command == "run" or args.backend_name is not None):
        simulable = ", ".join(sorted("ibm_" + device.removeprefix("fake_") for device in available))
        parser.error(f"no fake snapshot simulates {', '.join(missing)} (--backend-name takes IBM backend names, "
                     f"simulated without --real as fake_<name>); available: {simulable}")
    if missing:
        logging.getLogger(__name__).warning("skipping default backends with no fake snapshot to simulate them: %s",
                                            ", ".join(missing))
    names = [name for name in names if name not in missing]
    if not names:
        parser.error("none of the default backends has a fake snapshot; name one with --backend-name")
    return names


def _backend_spec(name: str, args: argparse.Namespace) -> JSONObject:
    """Return the runtime entry for one backend: the QPU itself, or its fake snapshot on Aer."""
    if args.real:
        spec: JSONObject = {"id": name, "kind": "ibm", "backend_name": name, "token_file": str(args.api_file)}
        if args.api_key:
            spec["token_name"] = args.api_key
        return spec
    device = _simulated_device(name)
    return {"id": device, "kind": "aer", "device": device}


def build_spec(args: argparse.Namespace, programs: Sequence[Path]) -> JSONObject:
    """Return the experiment specification for parsed run or batch arguments."""
    techniques = args.technique if args.command == "batch" else [args.technique]
    backend_names = _requested_backends(args)
    backends = [_backend_spec(name, args) for name in dict.fromkeys(backend_names)]
    common = {"shots": SHOTS, "optimization_level": 3 if args.optimization else 0}
    runs = []
    for backend in backends:
        for name in dict.fromkeys(techniques):
            technique, options = TECHNIQUE_PRESETS[name]
            runs.append({"label": f"{name}@{backend['id']}", "technique": technique, "backend": backend["id"],
                         "options": {**common, **options}})
    spec: JSONObject = {
        "name": f"llqm-{args.command}",
        "repetitions": getattr(args, "repetitions", 1),
        "runtime": {"backends": [{"id": "local", "kind": "local"},
                                 {"id": "process", "kind": "process", "max_workers": PROCESS_WORKERS},
                                 *backends]},
        "workloads": [{"qasm": str(path), "mirror": True} for path in programs],
        "runs": runs,
    }
    if args.profile:
        spec["telemetry"] = {"enabled": True, "interval_s": 1.0, "perf": True}
    return spec


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return 0 when every job completed, 1 otherwise, 2 on bad input."""
    
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    techniques = set(args.technique if args.command == "batch" else [args.technique])

    ##
    # Input validation and sanity checks
    ##

    # If the IBM backend is selected, then we need to run on real hardware
    if not args.real and (needs_hardware := sorted(HARDWARE_ONLY_TECHNIQUES & techniques)):
        verb: Literal['needs', 'need'] = "needs" if len(needs_hardware) == 1 else "need"
        parser.error(f"{', '.join(needs_hardware)} {verb} --real (IBM runtime mitigation runs only on hardware)")

    # If the ZNE technique is selected, then we cannot use optimization level 3
    # It folds away the noise amplification that ZNE relies on, so it must be run at level 0
    if args.optimization and (level_zero := sorted(LEVEL_ZERO_TECHNIQUES & techniques)):
        parser.error(f"--optimization cannot be used with {', '.join(level_zero)}: "
                     "ZNE folds are compiled at optimization level 0, and higher levels can cancel them")

    # Ensure the API key file exists if it is provided
    if args.real and not args.api_file.is_file():
        parser.error(f"--real needs an API key file; {args.api_file} does not exist")

    # Ensure every simulated backend has a fake snapshot; defaults without one are skipped
    backends = _resolve_backends(parser, args)
    if args.command == "batch":
        args.backend_name = backends

    # Batch specific tests
    if args.command == "batch":

        # Ensure that at least one program is provided and that the provided paths exist
        if not (args.sources or args.qasm_path or args.path_file):
            parser.error("batch needs at least one program: give sources, --qasm-path, or --path-file")

        # Ensure that the provided paths exist and are of the correct type
        if args.qasm_path is not None and not args.qasm_path.is_dir():
            parser.error(f"--qasm-path {args.qasm_path} is not a directory")

        # Ensure that the provided paths exist and are of the correct type
        if args.path_file is not None and not args.path_file.is_file():
            parser.error(f"--path-file {args.path_file} does not exist")

    programs = _programs(args)

    # If we are empty, then we did not find any programs to run
    if not programs:
        parser.error("no QASM programs found")

    # Ensure that all provided programs exist
    if missing := [str(p) for p in programs if not p.is_file()]:
        parser.error(f"QASM file not found: {', '.join(missing)}")

    stems = [p.stem for p in programs]

    # Ensure that no two programs share a file name
    if duplicates := {s for s in stems if stems.count(s) > 1}:
        parser.error(f"programs share a file name, so their results would overwrite: {', '.join(duplicates)}")

    output_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        rows = run_experiment(build_spec(args, programs), output_dir=output_dir)
    except ModuleNotFoundError as error:
        print(f"llqm: missing dependency {error.name!r}; install LLQM with its extras: pip install 'llqm[all]'",
              file=sys.stderr)
        return 2
    print(json.dumps({"output_dir": str(output_dir), "runs": len(rows),
                      "statuses": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}},
                     indent=2))
    return 0 if all(r["status"] == "completed" for r in rows) else 1
