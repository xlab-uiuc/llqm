"""
Generate cached SQD quantum executions, and nothing else.

Runs each instance's circuit once per qubit layout and saves the shots. No
postselection, no recovery, no solve: the classical half is left to
``motivational_exp.py --load-sqd-execution``, which replays these caches and
profiles only the classical work.

The point is to spend device time once and sweep the classical knobs
afterwards. Run at the *largest* shot budget you intend to study: shots are
independent draws, so the first N shots of a cache are a valid N-shot run, and
``motivational_exp.py --sqd-shots N`` replays exactly that prefix. Every
smaller budget in a sweep is then a nested subset of the same execution, which
also keeps device drift out of the shot axis.

Layouts are chosen as in ``sqd_layout_exp.py`` - ``best``/``worst`` patches
from the device's calibration data, ``default`` for the transpiler's own
choice. Caches land in

    <output-dir>/<timestamp>/<backend>/<instance>_<layout>[_run<r>]/sqd_execution.npz

and the timestamped directory is what ``--load-sqd-execution`` takes. Each
cache records its instance and layout strategy, so the replay finds them by
content rather than by directory name.

Typical use:

    python scripts/experiments/sqd_gen_cache.py --real --backend-name ibm_fez \
        --instances h10_r0.95_n20 --layouts best worst default --sqd-shots 16384
"""

import argparse
import json
import logging
import os
import pathlib
import time
from datetime import datetime

from qem_profiler.backends.ibm import IBMBackendProvider
from qem_profiler.techniques.sqd.cached import EXECUTION_CACHE_NAME, save_execution
from qem_profiler.techniques.sqd.ibm import SQD_IBM
from qem_profiler.utils.config import (
    BackendConfig,
    BackendType,
    ProblemConfig,
    QEMProvider,
    QEMTechnique,
    REMConfig,
    TechniqueConfig,
    WorkloadType,
)
from qem_profiler.utils.qubit_selection import (
    extract_device_errors,
    select_layouts,
    select_layouts_for_circuit,
)
from qem_profiler.workloads.applications.sqd import SQDGenerator, discover

logger = logging.getLogger(__name__)

sqd_problems_dir = "experiments/sqd"

# Device patches only. The uniform and ideal reference arms of
# sqd_layout_exp.py run no circuit on the device, so there is nothing to cache.
layout_strategies = ["best", "worst", "default"]

backends = ["ibm_kingston", "ibm_fez", "ibm_marrakesh"]

apikey_file = "apikey.json"

# Arms in the order their routed-circuit quality should fall: ESP strictly
# decreasing and CWA strictly increasing along it.
layout_order = ["best", "default", "worst"]

layout_metrics_name = "layout_metrics.json"


def check_layout_order(metrics: dict[str, dict]) -> list[str]:
    """Return a description of every broken ESP / CWA invariant, or [] if none.

    ``metrics`` maps strategy to the ``layout.metrics`` dict SQD_IBM.execute
    records. Arms are compared neighbour to neighbour along ``layout_order``,
    skipping any not run, so ``best`` and ``worst`` are still compared when
    ``default`` is left out. ESP is compared in log form: on deep circuits the
    ESP itself underflows to 0.0 on every arm.
    """
    present = [s for s in layout_order if metrics.get(s) is not None]
    violations = []
    for better, worse in zip(present, present[1:]):
        b, w = metrics[better], metrics[worse]
        if not b["log_expected_success_probability"] > w["log_expected_success_probability"]:
            violations.append(
                f"ESP: {better} (log ESP {b['log_expected_success_probability']:.6g}) is not above "
                f"{worse} ({w['log_expected_success_probability']:.6g})")
        if not b["circuit_weighted_avg_error"] < w["circuit_weighted_avg_error"]:
            violations.append(
                f"CWA: {better} ({b['circuit_weighted_avg_error']:.6g}) is not below "
                f"{worse} ({w['circuit_weighted_avg_error']:.6g})")
    return violations


def parse_args():
    parser = argparse.ArgumentParser(description="Generate cached SQD quantum executions for later classical replay.")
    parser.add_argument("--api-file", type=str, default=apikey_file, help="File containing the API key for IBM Quantum Cloud.")
    parser.add_argument("--output-dir", type=str, default="out/sqd_cache", help="Directory the timestamped cache directory is created in.")
    parser.add_argument("--sqd-path", type=str, default=sqd_problems_dir, help="Directory of SQD instances (.ham.json sidecars with their .qasm circuits).")
    parser.add_argument("--instances", type=str, nargs="*", default=None, help="Only run instances whose name contains one of these substrings (default: all discovered).")
    parser.add_argument("--sqd-shots", type=int, default=8192, help="Shots per execution. Use the largest budget you intend to sweep; smaller budgets are replayed as prefixes of this one.")
    parser.add_argument("--layouts", type=str, nargs="+", default=layout_strategies, choices=layout_strategies, help="Qubit patches to run each instance on. 'default' leaves the choice to the transpiler.")
    parser.add_argument("--repeats", type=int, default=1, help="Independent executions per (instance, layout).")
    parser.add_argument("--two-qubit-weight", type=float, default=1.0, help="Weight of the coupling error term when scoring candidate qubit patches.")
    parser.add_argument("--max-edge-error", type=float, default=None, help="Exclude couplings whose 2q error exceeds this from qubit selection.")
    parser.add_argument("--optimization-level", type=int, default=0, choices=[0, 1, 2, 3], help="Qiskit transpiler optimization level (0 matches sqd_layout_exp.py).")
    parser.add_argument("--seed-transpiler", type=int, default=0, help="Transpiler seed. Fixed so the routed circuit that --layout-selection circuit scored is the one that runs.")
    parser.add_argument("--layout-selection", type=str, default="circuit", choices=["circuit", "patch"], help="'circuit' picks best/worst by the ESP of the routed circuit (select_layouts_for_circuit); 'patch' by the circuit-independent patch score alone.")
    parser.add_argument("--max-layout-candidates", type=int, default=None, help="Proxy-ranked patches tried per strategy under --layout-selection circuit (default: all).")
    parser.add_argument("--real", action="store_true", default=False, help="Run on real QPUs instead of simulation.")
    parser.add_argument("--fake", action="store_true", default=False, help="Run on a local FakeBackend; needs no API key.")
    parser.add_argument("--backend-name", type=str, default="", help="Name of the backend to execute on.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()

    if args.fake:
        token = None
    else:
        with open(args.api_file, "r") as f:
            token = json.load(f)["apikey"]

    output_base_dir = pathlib.Path(args.output_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(output_base_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(output_base_dir / "sqd_gen_cache.log"),
            logging.StreamHandler()
        ]
    )

    with open(output_base_dir / "cache_config.json", "w") as f:
        json.dump({k: v for k, v in vars(args).items() if k != "api_file"}, f, indent=4)

    if args.backend_name:
        backends = [args.backend_name]

    sqd_instances = discover(args.sqd_path)
    if args.instances:
        sqd_instances = [
            s for s in sqd_instances
            if any(pattern in s.name for pattern in args.instances)
        ]
    if not sqd_instances:
        logger.warning(f"No SQD instances found in {args.sqd_path}.")

    technique_config = TechniqueConfig(
        technique=QEMTechnique.SQD,
        provider=QEMProvider.Qiskit.SQD,
        technique_config=None,
        rem_config=REMConfig(enabled=False, technique=None)
    )

    written, failed = [], []

    # One row per execution plus one ordering check per (instance, repeat),
    # rewritten after every instance so a QPU batch that dies part-way still
    # leaves the metrics of what did run.
    layout_metrics = {"runs": [], "order_checks": []}

    for backend_name in backends:
        if args.fake:
            backend_type = BackendType.IBM.FAKE_IBM
        elif not args.real:
            backend_type = BackendType.IBM.AER_FROM_NOISE
        else:
            logger.warning("Real QPU mode enabled. Circuits will be executed on real quantum hardware.")
            backend_type = BackendType.IBM.REAL_IBM

        backend_info = IBMBackendProvider(BackendConfig(
            backend_name=backend_name,
            apikey=token,
            backend_type=backend_type,
            optimization_level=args.optimization_level,
            seed_transpiler=args.seed_transpiler,
            qubit_picking_strategy=",".join(args.layouts),
        )).get_backend()

        # Patches are chosen on the device that supplies the noise; see
        # sqd_layout_exp.py for why that is `source_backend` under Aer.
        calibration_backend = backend_info.source_backend or backend_info.backend
        try:
            device_errors = extract_device_errors(calibration_backend)
            if args.max_edge_error is not None:
                device_errors = device_errors.drop_couplings_above(args.max_edge_error)
        except ValueError as exc:
            logger.warning(f"Cannot select qubits on {backend_name}: {exc} Using the transpiler's layout for every run.")
            device_errors = None

        backend_dir = output_base_dir / os.path.basename(backend_name)

        for sidecar in sqd_instances:

            instance_name = sidecar.name.replace(".ham.json", "")

            problem_config = ProblemConfig(
                problem_type=WorkloadType.Application.SQD,
                shots=args.sqd_shots,
                generate_mirror=False,
            )
            probe_circuit = SQDGenerator(
                config=problem_config, problem_file=str(sidecar)).generate().circuit
            num_qubits = probe_circuit.num_qubits

            if device_errors is None:
                layouts = {strategy: None for strategy in args.layouts}
            else:
                try:
                    if args.layout_selection == "circuit":
                        layouts = select_layouts_for_circuit(
                            device_errors, probe_circuit, calibration_backend, args.layouts,
                            optimization_level=args.optimization_level,
                            seed_transpiler=args.seed_transpiler,
                            two_qubit_weight=args.two_qubit_weight,
                            max_candidates=args.max_layout_candidates)
                    else:
                        layouts = select_layouts(device_errors, num_qubits, args.layouts,
                                                 two_qubit_weight=args.two_qubit_weight)
                except ValueError as exc:
                    logger.warning(f"Skipping {instance_name}: {exc}")
                    continue

            # repeat -> strategy -> routed-circuit metrics of that execution
            instance_metrics: dict[int, dict[str, dict]] = {}

            for strategy, layout in layouts.items():
                for repeat in range(args.repeats):

                    run_name = f"{instance_name}_{strategy}"
                    if args.repeats > 1:
                        run_name = f"{run_name}_run{repeat}"

                    working_dir = backend_dir / run_name
                    os.makedirs(working_dir, exist_ok=True)

                    # Regenerated per run so one strategy's initial_layout
                    # cannot leak into the next.
                    problem = SQDGenerator(config=problem_config, problem_file=str(sidecar)).generate()
                    if layout is not None:
                        problem.extra_params["initial_layout"] = layout.qubits
                    problem.extra_params["execution_cache_metadata"] = {
                        "instance": instance_name,
                        "layout_strategy": strategy,
                        "repeat": repeat,
                        "selected_layout": layout.to_dict() if layout is not None else None,
                    }

                    logger.warning(f"Sampling {instance_name} [{strategy}, repeat {repeat}] ({num_qubits} qubits, {args.sqd_shots} shots)...")

                    start = time.perf_counter()
                    try:
                        execution = SQD_IBM(backend_info, technique_config).execute(problem)
                    except Exception:
                        # One failed execution should not cost the rest of a
                        # QPU batch.
                        logger.exception(f"{run_name}: sampling failed")
                        failed.append(str(working_dir))
                        continue

                    cache_file = working_dir / EXECUTION_CACHE_NAME
                    save_execution(str(cache_file), execution["bitstring_matrix"], execution["metadata"])
                    written.append(str(cache_file))

                    logger.warning(f"Saved {cache_file} (job {execution['metadata']['job_id']}, {time.perf_counter() - start:.1f}s)")

                    metrics = execution["metadata"]["layout"]["metrics"]
                    if metrics is None:
                        logger.warning(f"{run_name}: no calibration data to score the layout; ESP/CWA not recorded.")
                    else:
                        instance_metrics.setdefault(repeat, {})[strategy] = metrics
                        logger.warning(
                            f"{run_name}: log ESP={metrics['log_expected_success_probability']:.6g} "
                            f"(ESP={metrics['expected_success_probability']:.4g}), "
                            f"CWA={metrics['circuit_weighted_avg_error']:.4g}")
                    layout_metrics["runs"].append({
                        "backend": backend_name,
                        "instance": instance_name,
                        "layout_strategy": strategy,
                        "repeat": repeat,
                        "cache": str(cache_file),
                        "job_id": execution["metadata"]["job_id"],
                        "requested_layout": execution["metadata"]["layout"]["requested"],
                        "metrics": metrics,
                    })

            for repeat, by_strategy in sorted(instance_metrics.items()):
                violations = check_layout_order(by_strategy)
                for violation in violations:
                    logger.warning(f"{instance_name} [repeat {repeat}]: layout invariant broken - {violation}")
                layout_metrics["order_checks"].append({
                    "backend": backend_name,
                    "instance": instance_name,
                    "repeat": repeat,
                    "strategies": [s for s in layout_order if s in by_strategy],
                    "satisfied": not violations,
                    "violations": violations,
                })

            with open(output_base_dir / layout_metrics_name, "w") as f:
                json.dump(layout_metrics, f, indent=4)

    broken = [c for c in layout_metrics["order_checks"] if not c["satisfied"]]
    if broken:
        logger.warning(
            f"Layout invariants broken in {len(broken)} of {len(layout_metrics['order_checks'])} "
            f"(instance, repeat) group(s): "
            + ", ".join(f"{c['backend']}/{c['instance']}[repeat {c['repeat']}]" for c in broken))

    logger.warning(f"Wrote {len(written)} cache(s) under {output_base_dir}; {len(failed)} failed.")
    if written:
        logger.warning(f"Replay with: python scripts/experiments/motivational_exp.py --load-sqd-execution {output_base_dir}")
