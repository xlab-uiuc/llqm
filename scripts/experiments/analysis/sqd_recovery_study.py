"""
Does configuration recovery change the answer? Re-analysis, no QPU time.

Every run in a sweep retains its per-shot bitstrings in ``samples.npz``, which
means the postprocessing question can be settled on data already on disk: take
the same shots, push them through the same solver, and change only whether
out-of-sector samples are discarded or repaired.

For each run this script produces two solves from one set of shots:

``baseline``
    ``postselect_and_solve`` with no recovery - the number already in the
    sweep's summary. Recomputed rather than read, so any disagreement with the
    recorded ``energy_error`` is a signal that the reconstruction is wrong and
    shows up as a warning instead of silently biasing the comparison.

``recovered``
    the same call with ``configuration_recovery`` enabled: S-CORE repairs the
    discarded shots back into the ``(n_alpha, n_beta)`` sector and re-solves,
    for as many iterations as asked.

**Run the classical arms too.** The interesting failure mode of recovery on
small instances is that it works for a reason that has nothing to do with the
device: the repair rule emits in-sector configurations, and on a sector this
codebase's `uniform-sector` control can already enumerate, more configurations
means a lower energy whatever produced them. The `uniform` arm - random
bitstrings over all 2^n, no circuit - is the control that separates the two. If
`uniform` plus recovery lands where `default` plus recovery lands, recovery is
the thing being measured, not SQD.

Usage:

    python scripts/experiments/analysis/sqd_recovery_study.py \\
        scripts/experiments/out/h12_device_20260820/sweep_20260820_225847 \\
        --sqd-path experiments/sqd --out recovery_study.csv

Filters (``--instances``, ``--strategies``, ``--shots``, ``--limit``) exist
because a full sweep is 480 runs and a recovered solve on h12 can span most of
an 853,776-determinant sector. Pilot on a slice before committing to the lot.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

from math import comb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from qem_profiler.techniques.sqd.ibm import postselect_and_solve  # noqa: E402
from qem_profiler.utils.config import ProblemConfig, WorkloadType  # noqa: E402
from qem_profiler.workloads.applications.sqd import (  # noqa: E402
    SQDGenerator,
    discover,
)

logger = logging.getLogger("sqd_recovery_study")


# The reconstruction check. The baseline solve here should reproduce the
# sweep's recorded energy to numerical noise; anything above this means the
# samples were unpacked wrong (bit order is the usual culprit - see
# DEVICE_RUN_HANDOFF.md) and every number downstream is meaningless.
RECONSTRUCTION_TOLERANCE = 1e-6


def load_samples(path: pathlib.Path) -> np.ndarray:
    """Unpack a run's ``samples.npz`` back into the MSB-first bool matrix.

    ``np.packbits`` pads the final byte, so the qubit count stored alongside is
    required to trim it - without ``count`` the matrix comes back wider than
    the circuit and the alpha/beta split lands off by the padding.
    """
    with np.load(path) as data:
        packed = data["packed_bits"]
        num_qubits = int(data["num_qubits"])
    return np.unpackbits(packed, axis=1, count=num_qubits).astype(bool)


def instance_params(sqd_path: pathlib.Path, instance_name: str) -> dict:
    """The instance's Hamiltonian and sector, as the technique receives them.

    Goes through ``SQDGenerator`` rather than reading the sidecar directly so
    the integrals, the spin target and the reference CI vector are assembled by
    the same code the experiment used. A second reader of that format is a
    second thing that can disagree with it.
    """
    matches = [p for p in discover(sqd_path)
               if p.name.removesuffix(".ham.json") == instance_name]
    if not matches:
        matches = [p for p in discover(sqd_path) if instance_name in p.name]
    if not matches:
        raise FileNotFoundError(
            f"no SQD instance in {sqd_path} matching {instance_name!r}")

    config = ProblemConfig(
        problem_type=WorkloadType.Application.SQD,
        num_qubits=0,
        shots=1,
    )
    return SQDGenerator(config, str(matches[0])).generate().extra_params


def discover_runs(sweep_dir: pathlib.Path) -> list[pathlib.Path]:
    """Every run directory under a sweep that has both a result and its shots."""
    runs = []
    for result in sorted(sweep_dir.rglob("sqd_ibm_result.json")):
        if (result.parent / "samples.npz").exists():
            runs.append(result.parent)
    return runs


def analyse_run(job: dict) -> dict:
    """Baseline and recovered solve for one run. Runs in a worker process."""
    run_dir = pathlib.Path(job["run_dir"])
    record = json.loads((run_dir / "sqd_ibm_result.json").read_text())

    row = {
        "run_dir": str(run_dir),
        "instance": record.get("instance"),
        "strategy": record.get("layout_strategy"),
        "repeat": record.get("repeat"),
        "shots": record.get("shots"),
        "backend": (record.get("backend_data") or {}).get("name"),
        "job_id": record.get("job_id"),
        "recorded_energy_error": record.get("energy_error"),
    }

    params = job["params"]
    reference_energy = record.get("reference_energy")
    matrix = load_samples(run_dir / "samples.npz")

    started = time.perf_counter()

    # Baseline: exactly what the sweep did.
    baseline = postselect_and_solve(matrix, params)

    def recover(repair_mode: str) -> dict:
        return postselect_and_solve(
            matrix,
            {**params, "configuration_recovery": {
                "iterations": job["iterations"],
                # Seeded per run, not globally: the repair rule is stochastic,
                # and a shared seed would correlate the noise across arms that
                # are supposed to be independent. The same seed is used for
                # both modes, so the ablation differs from the real thing in
                # the prior and not in the draw.
                "seed": job["seed"],
                "num_batches": job["num_batches"],
                "samples_per_batch": job["samples_per_batch"],
                "repair_mode": repair_mode,
            }},
        )

    recovered = recover("occupancy")
    # The ablation: same loop, same shots, same seed, occupancy prior removed.
    flat = recover("flat") if job["ablate"] else None

    row["seconds"] = time.perf_counter() - started

    solves = [("baseline", baseline), ("recovered", recovered)]
    if flat is not None:
        solves.append(("flat", flat))

    for label, solved in solves:
        post = solved["postselection"]
        overlap = solved.get("reference_overlap") or {}
        row[f"{label}_energy"] = solved["total_energy"]
        row[f"{label}_energy_error"] = (
            solved["total_energy"] - reference_energy
            if reference_energy is not None else None
        )
        row[f"{label}_subspace_dimension"] = solved["subspace_dimension"]
        row[f"{label}_captured_weight"] = overlap.get("captured_weight")
        row[f"{label}_dominant_captured"] = overlap.get(
            "dominant_determinant_captured")
        row[f"{label}_spin_squared"] = solved["spin_squared"]

    # `postselection` is reported from the raw shots on *both* paths - it
    # describes what the device did, and that does not change when the
    # postprocessing does. So the surviving-shot counts below are the
    # baseline's by construction, and the recovered side's equivalent has to
    # come from the recovery block instead.
    post = baseline["postselection"]
    row["baseline_kept"] = post["kept"]
    row["baseline_unique_kept"] = post["unique_kept"]

    recovery_block = recovered["configuration_recovery"]
    best_step = recovery_block["trace"][recovery_block["best_iteration"]]
    # Configurations that actually reached the solver after repair. This is
    # the count to compare against `baseline_unique_kept`: it is how many
    # distinct in-sector determinants the same shots produced once the
    # discarded ones were repaired rather than thrown away.
    row["recovered_configurations"] = best_step["unique_configurations"]

    # Pooled distinct occupation strings, the quantity the crossover scales in.
    # The subspace is `pool x pool`, so this is its square root and it is the
    # coupon in the coupon-collector argument. Recorded for the device because
    # it is the one number in the scaling argument that cannot be obtained
    # without a QPU: a device re-draws strings near Hartree-Fock and so fills
    # more slowly than a uniform sampler.
    #
    # Read off the solver's own `ci_strs_a` rather than recomputed from the
    # bitstrings. With `open_shell=False` solve_fermion merges both spins into
    # one set and uses it for each, so ci_strs_a IS the pool - checked against
    # a recomputation on the 20 Aug data, which agreed exactly (184 strings,
    # 184^2 = the recorded 33,856 subspace). Every ladder rung has
    # n_alpha == n_beta; the union guards the open-shell case rather than
    # silently reporting one spin.
    norb = int(params["num_spatial_orbitals"])
    row["k"] = comb(norb, int(params["num_alpha"]))
    for label, solved in solves:
        state = solved["sci_state"]
        strings = set(int(x) for x in state.ci_strs_a) | \
            set(int(x) for x in state.ci_strs_b)
        row[f"{label}_strings"] = len(strings)
        row[f"{label}_string_fraction"] = len(strings) / row["k"]

    if flat is not None:
        flat_block = flat["configuration_recovery"]
        flat_step = flat_block["trace"][flat_block["best_iteration"]]
        row["flat_configurations"] = flat_step["unique_configurations"]
        row["flat_best_iteration"] = flat_block["best_iteration"]
        # How much of the recovery gain the occupancy prior is responsible for,
        # on a log scale, because the two span decades. Positive means the
        # prior helped; ~0 means the repair could have been random.
        if row["flat_energy_error"] and row["recovered_energy_error"]:
            row["prior_log_gain"] = float(np.log10(
                abs(row["flat_energy_error"]) / abs(row["recovered_energy_error"])))
        else:
            row["prior_log_gain"] = None
    row["recovered_weight"] = recovery_block["recovered_weight"]
    row["best_iteration"] = recovery_block["best_iteration"]
    row["survival_fraction"] = baseline["postselection"]["survival_fraction"]
    row["discarded_baseline"] = 1.0 - row["survival_fraction"]
    row["discarded_recovered"] = 1.0 - recovery_block["recovered_weight"]
    row["trace_energies"] = ";".join(
        "" if step["energy"] is None else f"{step['energy']:.9f}"
        for step in recovery_block["trace"]
    )

    # Iteration 0 of the trace *is* the baseline solve, on the same shots
    # through the same call. If the two disagree the loop is not seeded the way
    # this script claims and the A/B is not internal after all.
    first = recovery_block["trace"][0]
    if first["energy"] is not None:
        row["seed_iteration_matches_baseline"] = bool(
            abs(first["energy"] - baseline["total_energy"]) < RECONSTRUCTION_TOLERANCE
        )
    else:
        row["seed_iteration_matches_baseline"] = None

    # The reconstruction check against what the sweep actually recorded.
    if row["recorded_energy_error"] is not None and row["baseline_energy_error"] is not None:
        drift = abs(row["recorded_energy_error"] - row["baseline_energy_error"])
        row["reconstruction_drift"] = drift
        if drift > RECONSTRUCTION_TOLERANCE:
            logger.warning(
                "%s: recomputed baseline error %.6f but the sweep recorded "
                "%.6f (drift %.2e). The samples may be unpacked wrong.",
                run_dir.name, row["baseline_energy_error"],
                row["recorded_energy_error"], drift)
    else:
        row["reconstruction_drift"] = None

    return row


def _worker(job: dict) -> dict:
    try:
        return analyse_run(job)
    except Exception as exc:                      # keep one bad run from
        logging.getLogger(__name__).exception(    # killing a 480-run sweep
            "failed on %s", job["run_dir"])
        return {"run_dir": job["run_dir"], "status": "error", "error": repr(exc)}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Re-solve a finished SQD sweep with and without "
                    "self-consistent configuration recovery.")
    parser.add_argument("sweep_dir", type=pathlib.Path,
                        help="Sweep directory holding the per-budget batches.")
    parser.add_argument("--sqd-path", type=pathlib.Path,
                        default=pathlib.Path("experiments/sqd"),
                        help="Directory of SQD instances, for the integrals "
                             "and the reference CI vector.")
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path("recovery_study.csv"),
                        help="Where to write the per-run CSV.")
    parser.add_argument("--iterations", type=int, default=5,
                        help="Recovery iterations past the seed solve. "
                             "Iteration 0 is plain postselection.")
    parser.add_argument("--num-batches", type=int, default=1,
                        help="Batches per iteration. 1 (the default) means no "
                             "subsampling, which is what keeps the comparison "
                             "about recovery rather than about batching.")
    parser.add_argument("--samples-per-batch", type=int, default=None,
                        help="Configurations per batch. Unset means every "
                             "recovered configuration goes to the solver.")
    parser.add_argument("--seed", type=int, default=1234,
                        help="Base seed; the run index is added to it.")
    parser.add_argument("--ablate", action="store_true", default=False,
                        help="Also solve with the occupancy prior removed "
                             "(repair_mode='flat'), which repairs the Hamming "
                             "weight at random instead of toward the emerging "
                             "ground state. Adds a third solve per run and "
                             "answers whether recovery is enumeration or a "
                             "real classical heuristic.")
    parser.add_argument("--instances", type=str, nargs="*", default=None,
                        help="Only runs whose instance name contains one of these.")
    parser.add_argument("--strategies", type=str, nargs="*", default=None,
                        help="Only these arms (default, uniform, "
                             "uniform-sector, ideal).")
    parser.add_argument("--shots", type=int, nargs="*", default=None,
                        help="Only these shot budgets.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after this many runs. For pilots.")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Worker processes. Each solve is single-threaded "
                             "in PySCF, so this scales close to linearly.")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s")

    run_dirs = discover_runs(args.sweep_dir)
    logger.info("found %d runs with retained samples under %s",
                len(run_dirs), args.sweep_dir)

    # Instance params are megabytes of integrals and are shared by every run of
    # that instance, so they are loaded once and handed to the workers rather
    # than re-read per run.
    params_cache: dict[str, dict] = {}
    jobs = []

    for run_dir in run_dirs:
        record = json.loads((run_dir / "sqd_ibm_result.json").read_text())
        instance = record.get("instance")
        strategy = record.get("layout_strategy")
        shots = record.get("shots")

        if args.instances and not any(t in instance for t in args.instances):
            continue
        if args.strategies and strategy not in args.strategies:
            continue
        if args.shots and shots not in args.shots:
            continue
        if record.get("status") != "ok":
            logger.warning("skipping %s: status %s", run_dir.name,
                           record.get("status"))
            continue

        if instance not in params_cache:
            params_cache[instance] = instance_params(args.sqd_path, instance)

        jobs.append({
            "run_dir": str(run_dir),
            "params": params_cache[instance],
            "iterations": args.iterations,
            "num_batches": args.num_batches,
            "samples_per_batch": args.samples_per_batch,
            "seed": args.seed + len(jobs),
            "ablate": args.ablate,
        })
        if args.limit and len(jobs) >= args.limit:
            break

    logger.info("analysing %d runs with %d worker(s)", len(jobs), args.jobs)

    started = time.perf_counter()
    if args.jobs > 1:
        with mp.get_context("fork").Pool(args.jobs) as pool:
            rows = []
            for done, row in enumerate(pool.imap_unordered(_worker, jobs), 1):
                rows.append(row)
                logger.info("%d/%d done", done, len(jobs))
    else:
        rows = []
        for done, job in enumerate(jobs, 1):
            rows.append(_worker(job))
            logger.info("%d/%d done", done, len(jobs))

    logger.info("finished in %.1f s", time.perf_counter() - started)

    if not rows:
        logger.error("nothing to write")
        return

    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("wrote %s (%d rows)", args.out, len(rows))
    summarise(rows)


def summarise(rows: list[dict]) -> None:
    """Median energy error per (instance, strategy, budget), both ways.

    Medians, not means: the classical arms are bimodal near the crossover -
    they either collect the string carrying most of the ground state or they do
    not - and the mean hides that the spread is what separates the arms.
    """
    ok = [r for r in rows if r.get("status") != "error"
          and r.get("baseline_energy_error") is not None]
    if not ok:
        return

    groups: dict[tuple, list[dict]] = {}
    for row in ok:
        groups.setdefault(
            (row["instance"], row["strategy"], row["shots"]), []).append(row)

    print()
    print(f"{'instance':<26} {'arm':<15} {'shots':>6} {'n':>3} "
          f"{'base err':>10} {'recov err':>10} {'discard':>8} {'recov disc':>10}")
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2])):
        instance, strategy, shots = key
        group = groups[key]
        base = np.median([r["baseline_energy_error"] for r in group])
        recov = np.median([r["recovered_energy_error"] for r in group])
        disc = np.median([r["discarded_baseline"] for r in group])
        rdisc = np.median([r["discarded_recovered"] for r in group])
        print(f"{instance:<26} {strategy:<15} {shots:>6} {len(group):>3} "
              f"{base:>10.5f} {recov:>10.5f} {disc:>8.4f} {rdisc:>10.4f}")


if __name__ == "__main__":
    main()
