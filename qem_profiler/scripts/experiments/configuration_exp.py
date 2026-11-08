#!/home/ayushb/.pyenv/versions/qem-profiler-0.1/bin/python

"""
Configuration experiment for PNA (pre-heavy), without the profiler.

Runs the mirrored ``ising_n10`` circuit (same observable as the motivational runs)
on two pinned hardware layouts, a "good" and a "bad" one picked by
``qem_profiler/scripts/qubit_selection.py``, across a grid of

  * retained measurement-term budgets: the final cutoff on the propagated
    noise-mitigating observable (``num_terms_to_measure``), NOT the propagation
    expansion caps, which stay at the existing 10000-term settings;
  * total measurement-shot budgets: the shots spent on the whole mitigated
    measurement, summed over every measurement group, not shots per term.

2 layouts x 3 term budgets x 3 shot budgets = 18 configurations.

The run has three stages:

  1. Layouts: chosen once by calibration-driven qubit selection on the routed
     circuit and saved to ``layouts.json``. Pass that file back in with
     ``--layout-file`` (e.g. from the Aer run to the QPU run) so every run uses
     the same two layouts.
  2. Preflight (no jobs submitted): pin each layout, propagate the inverse noise
     once per layout, and for every configuration truncate, group, allocate the
     shots and save the measurement plan. Term counts are checked here, so a
     term budget that cannot produce a distinct retained set is flagged before
     anything reaches the QPU. ``--preflight-only`` stops after this stage.
  3. Execution: each configuration is a normal (vanilla) PNA-pre run (``PNA_Open``),
     reusing the layout's propagated observable, with its uniform shots per
     measurement group scaled to the configuration's total budget.
"""

import logging
import argparse
import csv
import dataclasses
import json
import math
import os
import pathlib
import sys
import time

from dataclasses import dataclass
from datetime import datetime

import jsonpickle
import numpy as np
import qiskit

from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator

from qem_profiler.src.utils.config import BackendConfig, BackendType
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import (
    TechniqueConfig, QEMTechnique, QEMProvider, PNAConfig, ProblemConfig, REMConfig, WorkloadType
)
from qem_profiler.src.techniques.pna.common import check_sampling_overhead, rate_mass
from qem_profiler.src.utils.noise import build_pauli_lindblad_model
from qem_profiler.src.techniques.pna.open import PNA_Open
from qem_profiler.src.utils.helpers import compute_layout_error_metrics, consolidate_execution_results
from qem_profiler.src.workloads.base import GeneratedProblem
from qem_profiler.src.workloads.benchmarks.qasm_bench import QASMBenchmark
from qem_profiler.scripts.experiments.motivational_exp import apikey_file, tee_stdio_to_file
from qem_profiler.scripts.qubit_selection import extract_device_errors, select_layouts_for_circuit

logger = logging.getLogger(__name__)

# Environment variables
HOME = os.getenv("HOME", "/home/ayushb")

###
# Circuit Generation Parameters
###

# The mirrored ising_n10 circuit, as listed in experiments/programs.txt
qasm_program = str(pathlib.Path(__file__).resolve().parents[2] / "experiments" / "ising_n10.qasm")

###
# Experiment Matrix
###

# Final cutoff on the propagated observable (largest |coeff| terms kept)
term_budgets = [100, 500, 2000]
# Total shots of the mitigated measurement, across every measurement group
shot_budgets = [8192, 32768, 131072]

# Layout name -> qubit_selection strategy
layout_strategies = {"good": "best", "bad": "worst"}

###
# PNA Parameters (fixed across the matrix)
###

# Propagation expansion caps, the existing 10000-term settings
max_err_terms = 10_000
max_obs_terms = 10_000

# Fewest shots any measurement group gets, so no retained term goes unmeasured
min_shots_per_group = 1

###
# Layout and Transpilation Parameters
###

# Optimization level 0 keeps the pinned layout and the mirror (U, barrier, U^dagger)
optimization_level = 0
# Same seed for the layout search and the runs, so the router lands where it was scored
seed_transpiler = 0
# Couplings above this 2q error are broken rather than bad; see DeviceErrors.drop_couplings_above
max_coupling_error = 0.1
# Largest PNA sampling overhead (log10 gamma, as check_sampling_overhead reports it) a
# layout may carry. The worst placements on a device are far past what PNA can absorb
# (sum|lambda| in the thousands), so the bad layout is the worst one under this cap.
# check_sampling_overhead reports gamma as exp(2*sum|lambda|), but the addon's actual
# scale factor is about exp(sum|lambda|), so 4 here is a real gamma of ~100: a shot
# noise of ~gamma/sqrt(shots), ~1 at 8192 shots and ~0.3 at 131072, which keeps the
# bad layout clearly worse than the good one but still measurable.
max_log10_gamma = 4.0

###
# Backend Configuration
###

backend_name = "ibm_marrakesh"

output_dir_base = HOME + "/data/configuration_experiments"


@dataclass
class PNABudgetConfig(PNAConfig):
    """PNA parameters plus the configuration's measurement shots: a total budget, or a fixed count per group."""
    # Shots of the whole mitigated measurement, summed over every measurement group
    total_shots: int | None = 8192
    # Fewest shots a measurement group gets
    min_shots_per_group: int = 1
    # When set, every measurement group gets exactly this many shots and total_shots is ignored
    shots_per_group: int | None = None


def shots_to_precision(shots: int) -> float:
    """Estimator precision that buys exactly ``shots`` shots per measurement basis.

    The Estimator spends ``ceil(1 / precision**2)`` shots on each basis. Asking for
    ``1 / sqrt(shots)`` can land a hair above ``shots`` in floating point and round
    up to ``shots + 1``, so the precision is taken a quarter shot lower: ``ceil`` and
    ``round`` both give back ``shots``.
    """
    return 1.0 / math.sqrt(shots - 0.25)


def allocate_tier_shots(
    bases: list[int],
    weights: list[float],
    total_shots: int,
    min_shots: int,
) -> list[int]:
    """Integer shots per measurement basis for each tier, within a total budget.

    ``weights`` are the tiers' relative shots per basis (``1 / precision**2`` of each
    tier). Vanilla PNA-pre measures a single tier, so every basis gets
    ``total_shots // bases`` and the rest is the leftover. Every basis gets at least
    ``min_shots``; a tier whose proportional share falls below that is pinned at it
    and the other tiers re-share what is left. The shares are then floored, and the
    remainder goes out one shot per basis to the tier furthest below its share, for
    as long as a whole tier still fits. The total never exceeds ``total_shots``, and
    what is left over is smaller than the smallest tier's basis count.

    Raises:
        ValueError: ``min_shots`` on every basis alone exceeds the budget.
    """
    bases = np.asarray(bases, dtype=int)
    weights = np.asarray(weights, dtype=float)

    if int(bases.sum()) * min_shots > total_shots:
        raise ValueError(
            f"{int(bases.sum())} measurement groups at {min_shots} shot(s) each need "
            f"{int(bases.sum()) * min_shots} shots, over the {total_shots}-shot budget."
        )

    pinned = np.zeros(len(bases), dtype=bool)
    while True:
        free = ~pinned
        share = np.full(len(bases), float(min_shots))
        if free.any():
            remaining = total_shots - int(bases[pinned].sum()) * min_shots
            share[free] = remaining * weights[free] / float(np.dot(bases[free], weights[free]))
        newly_pinned = free & (share < min_shots)
        if not newly_pinned.any():
            break
        pinned |= newly_pinned

    shots = np.maximum(np.floor(share).astype(int), min_shots)
    leftover = total_shots - int(np.dot(bases, shots))
    while True:
        fits = np.flatnonzero(bases <= leftover)
        if not len(fits):
            break
        tier = fits[np.argmax(share[fits] - shots[fits])]
        shots[tier] += 1
        leftover -= int(bases[tier])

    return [int(s) for s in shots]


def load_calibration(path: str) -> dict:
    """A stored device calibration: a run's pna_pre_result.json, or a BackendProperties dict."""
    with open(path, "r") as f:
        data = json.load(f)
    if "gates" in data and "qubits" in data:
        return data
    return data["backend_data"][0]["backend_properties"]


def replay_calibration(backend, properties: dict) -> dict:
    """
    Overwrite a backend's calibration with a stored one (``BackendProperties.to_dict()``).

    Everything Aer's ``NoiseModel.from_backend`` and the Pauli-Lindblad model read
    is replaced: gate and readout errors with their durations on the target, and
    every qubit's T1, T2 and frequency. ``properties()`` returns the stored
    calibration too, so the results record what was simulated. Entries the
    stored calibration lacks keep the backend's own values and are counted.
    """
    from qiskit.providers import QubitProperties
    from qiskit.transpiler import InstructionProperties
    from qiskit_ibm_runtime.models import BackendProperties

    scale = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0, "GHz": 1e9, "MHz": 1e6, "Hz": 1.0, "": 1.0}

    def values(parameters):
        return {p["name"]: p["value"] * scale.get(p.get("unit", ""), 1.0) for p in parameters}

    gates = {(g["gate"], tuple(g["qubits"])): values(g["parameters"]) for g in properties["gates"]}
    qubits = [values(q) for q in properties["qubits"]]

    target, replaced, kept = backend.target, 0, 0
    for name in target.operation_names:
        for qargs, current in list(target[name].items()):
            if not qargs or current is None:
                continue
            if name == "measure":
                stored = qubits[qargs[0]] if qargs[0] < len(qubits) else {}
                error, duration = stored.get("readout_error"), stored.get("readout_length")
            else:
                stored = gates.get((name, tuple(qargs))) or gates.get((name, tuple(reversed(qargs)))) or {}
                error, duration = stored.get("gate_error"), stored.get("gate_length")
            if error is None:
                kept += 1
                continue
            target.update_instruction_properties(name, qargs, InstructionProperties(
                duration=duration if duration is not None else current.duration, error=error))
            replaced += 1

    old = target.qubit_properties or [None] * target.num_qubits
    target.qubit_properties = [
        QubitProperties(
            t1=q.get("T1", getattr(o, "t1", None)),
            t2=q.get("T2", getattr(o, "t2", None)),
            frequency=q.get("frequency", getattr(o, "frequency", None)),
        )
        for q, o in zip(qubits, old)
    ]

    stored_properties = BackendProperties.from_dict(properties)
    backend.properties = lambda *args, **kwargs: stored_properties
    return {"replaced": replaced, "kept": kept, "last_update_date": properties.get("last_update_date")}


def sparse_terms(observable: SparsePauliOp) -> list[dict]:
    """Terms of a device-wide observable as (Pauli, physical qubits, coefficient)."""
    return [
        {"pauli": label, "qubits": [int(q) for q in qubits], "coeff": float(np.real(coeff))}
        for label, qubits, coeff in observable.to_sparse_list()
    ]


class PNA_PreBudgeted(PNA_Open):
    """Vanilla PNA-pre whose shots are scaled to a total shot budget, with a shared propagation.

    Everything else is ``PNA_Open.run``: transpilation, noise model, the
    single-process propagation, truncation, the raw pass, the sequential jobs and
    the result. Two methods change:

      * ``_generate_mitigating_observable`` reuses the propagated observable of a
        previous run with the same circuit and observable from ``propagation_cache``,
        so every configuration of a layout measures cuts of the same observable;
      * ``_partition_observable`` keeps vanilla's single tier with the same shots on
        every basis, and picks that shot count so the total fits ``total_shots``.
    """

    def __init__(self, backend_info, config, propagation_cache: dict | None = None) -> None:
        super().__init__(backend_info, config)
        self.propagation_cache = propagation_cache if propagation_cache is not None else {}
        # Shots per tier of the last partition, read back into the measurement plan
        self.last_allocation: dict | None = None

    def _generate_mitigating_observable(self, noisy_circuit, observable, pna_cfg):
        key = (
            noisy_circuit.num_qubits,
            tuple(sorted(dict(noisy_circuit.count_ops()).items())),
            pna_cfg.max_err_terms, pna_cfg.max_obs_terms, pna_cfg.atol, pna_cfg.search_step,
        )
        cached = self.propagation_cache.get(key)
        if cached is not None and cached["observable"].equiv(observable):
            logger.info("Reusing the propagated observable (%d terms)", len(cached["mitigating_observable"]))
            return cached["mitigating_observable"]

        mitigating_observable = super()._generate_mitigating_observable(noisy_circuit, observable, pna_cfg)
        self.propagation_cache[key] = {"observable": observable, "mitigating_observable": mitigating_observable}
        return mitigating_observable

    def _partition_observable(self, observable, pna_cfg, base_precision):
        tiers = super()._partition_observable(observable, pna_cfg, base_precision)
        assert isinstance(pna_cfg, PNABudgetConfig)

        bases = [tier.num_bases for tier in tiers]
        if pna_cfg.shots_per_group is not None:
            # A fixed count per group: the total follows from how many groups there are
            shots = [pna_cfg.shots_per_group] * len(tiers)
        else:
            # Vanilla measures one tier, uniform over its bases; the budget fixes the scale
            weights = [1.0 / tier.effective_precision**2 for tier in tiers]
            shots = allocate_tier_shots(bases, weights, pna_cfg.total_shots, pna_cfg.min_shots_per_group)

        for tier, tier_shots in zip(tiers, shots):
            tier.precision = shots_to_precision(tier_shots)

        self.last_allocation = {
            "total_shot_budget": pna_cfg.total_shots if pna_cfg.shots_per_group is None else None,
            "fixed_shots_per_group": pna_cfg.shots_per_group,
            "min_shots_per_group": pna_cfg.min_shots_per_group,
            "planned_shots": int(np.dot(bases, shots)),
            "tiers": [
                {
                    "terms": len(tier.observable),
                    "one_norm": tier.one_norm,
                    "num_groups": tier.num_bases,
                    "shots_per_group": tier_shots,
                    "shots": tier.num_bases * tier_shots,
                    "precision": tier.precision,
                }
                for tier, tier_shots in zip(tiers, shots)
            ],
        }
        return tiers


def measurement_plan(tiers, allocation: dict) -> dict:
    """Terms, coefficients, grouping and shots per group of one configuration.

    Groups are the qubit-wise-commuting groups the run counts its measurement
    bases with (``_count_measurement_bases``), one Estimator circuit each.
    """
    plan_tiers = []
    for tier, tier_allocation in zip(tiers, allocation["tiers"]):
        groups = tier.observable.group_commuting(qubit_wise=True)
        plan_tiers.append({
            **tier_allocation,
            "groups": [
                {"shots": tier_allocation["shots_per_group"], "terms": sparse_terms(group)}
                for group in groups
            ],
        })
    return {**allocation, "tiers": plan_tiers}


def configuration_key(num_terms: int, shot_setting: int, per_group: bool = False) -> str:
    """Key of one configuration of a layout, also its directory under the layout."""
    shots = f"per_group_{shot_setting}" if per_group else f"shots_{shot_setting}"
    return os.path.join(f"terms_{num_terms}", shots)


def shot_label(shot_setting: int, per_group: bool) -> str:
    """How a configuration's shot setting reads in the log."""
    return f"shots/group={shot_setting}" if per_group else f"shots={shot_setting}"


def result_summary(data: dict, budget: int | None) -> dict:
    """Summary columns of one saved result. ``budget`` is None for fixed shots per group."""
    executed_shots = data["metadata"].get("executed_shots_mitigated")
    return {
        "executed_shots_mitigated": executed_shots,
        "executed_shots_raw": data["metadata"].get("executed_shots_raw"),
        "budget_utilisation": executed_shots / budget if executed_shots is not None and budget else None,
        "raw_value": data["raw_value"],
        "mitigated_value": data["mitigated_value"],
        "std_error": data.get("std_error"),
        "mitigated_fidelity": data["mitigated_fidelity"],
        "job_ids": data["job_id"],
        "total_time": data["execution_time_milestones"]["total"],
    }


def technique_config_for(num_terms: int, shot_setting: int, min_shots: int, per_group: bool = False) -> TechniqueConfig:
    """The PNA-pre configuration of one cell of the matrix: a total budget, or shots per group."""
    return TechniqueConfig(
        technique=QEMTechnique.PNA,
        provider=QEMProvider.Qiskit.PNA,
        technique_config=PNABudgetConfig(
            max_err_terms=max_err_terms,
            max_obs_terms=max_obs_terms,
            num_terms_to_measure=num_terms,
            total_shots=None if per_group else shot_setting,
            min_shots_per_group=min_shots,
            shots_per_group=shot_setting if per_group else None,
        ),
        rem_config=REMConfig(
            enabled=False,
            technique=None
        )
    )


def sampling_overhead(backend_info, problem: GeneratedProblem, physical_qubits: list[int], seed: int) -> dict:
    """PNA's sampling overhead on a placement, from the noise model the run would build.

    Same pinned circuit, noise model and formula as ``check_sampling_overhead`` in the
    run itself, without propagating anything.
    """
    pinned = pin_layout(backend_info, problem, physical_qubits, seed)
    model = build_pauli_lindblad_model(backend_info, pinned.circuit, source=PNAConfig().noise_model_source)
    mass = rate_mass(model)
    return {"rate_mass": mass, "log10_gamma": 2.0 * mass / math.log(10.0)}


def select_layouts(backend_info, problem, max_error: float, max_gamma: float, seed: int) -> dict:
    """Pick the good and bad layouts of the circuit with qubit_selection.

    Scored against the calibrated device (``source_backend``, which is the device
    itself on hardware and the noise model's source under Aer), on the measured
    circuit so readout error counts, with the run's optimization level and seed.
    Each layout is the most extreme placement whose PNA sampling overhead stays
    within ``max_gamma`` (log10 gamma), so the bad one is as bad as PNA can still run.
    """
    device = backend_info.source_backend or backend_info.backend
    errors = extract_device_errors(device).drop_couplings_above(max_error)

    measured = problem.circuit.copy()
    measured.measure_all()

    overheads: dict[tuple[int, ...], dict] = {}

    def within_overhead(order: list[int]) -> bool:
        overheads[tuple(order)] = sampling_overhead(backend_info, problem, order, seed)
        logger.info(f"Placement {order}: sum|lambda|={overheads[tuple(order)]['rate_mass']:.3f}, "
                    f"log10 gamma={overheads[tuple(order)]['log10_gamma']:.2f}")
        return overheads[tuple(order)]["log10_gamma"] <= max_gamma

    # "default" is only there so a pair of arms that is out of order gets logged
    chosen = select_layouts_for_circuit(
        errors, measured, device,
        strategies=[*layout_strategies.values(), "default"],
        optimization_level=optimization_level,
        seed_transpiler=seed,
        accept=within_overhead,
    )

    layouts = {name: chosen[strategy].to_dict() for name, strategy in layout_strategies.items()}
    for layout in layouts.values():
        layout["sampling_overhead"] = overheads[tuple(layout["qubits"])]

    good, bad = layouts["good"], layouts["bad"]
    logger.warning(
        f"Good layout {good['qubits']}: log ESP {good['circuit_metrics']['log_expected_success_probability']:.3f}, "
        f"log10 gamma {good['sampling_overhead']['log10_gamma']:.2f}; "
        f"bad layout {bad['qubits']}: log ESP {bad['circuit_metrics']['log_expected_success_probability']:.3f}, "
        f"log10 gamma {bad['sampling_overhead']['log10_gamma']:.2f} (cap {max_gamma})"
    )
    if (bad["circuit_metrics"]["log_expected_success_probability"]
            >= good["circuit_metrics"]["log_expected_success_probability"]
            or bad["sampling_overhead"]["rate_mass"] <= good["sampling_overhead"]["rate_mass"]):
        logger.warning("The bad layout is not worse than the good one on both ESP and sampling "
                       "overhead; raise --max-log10-gamma to give the arms room to separate.")

    last_update = None
    try:
        properties = device.properties()
        last_update = str(properties.last_update_date) if properties is not None else None
    except Exception:
        logger.debug("No calibration timestamp on %s", device, exc_info=True)

    return {
        "backend": getattr(device, "name", None),
        "circuit": problem.extra_params.get("name"),
        "num_qubits": problem.circuit.num_qubits,
        "selected_at": datetime.now().isoformat(),
        "calibration_last_update": last_update,
        "optimization_level": optimization_level,
        "seed_transpiler": seed,
        "max_coupling_error": max_error,
        "max_log10_gamma": max_gamma,
        "layouts": layouts,
    }


def pin_layout(backend_info, problem: GeneratedProblem, physical_qubits: list[int], seed: int) -> GeneratedProblem:
    """Transpile the problem onto the given physical qubits and map its observable.

    Transpiled against the calibrated device, so under Aer the circuit carries the
    device's qubit indices and the device noise model hits the chosen qubits (the
    idle ones are truncated by the simulator). The observable follows the final
    layout, routing permutation included. PNA's own level-0 transpilation of the
    result is then a no-op, which the preflight checks.
    """
    device = backend_info.source_backend or backend_info.backend
    pm = generate_preset_pass_manager(
        backend=device,
        optimization_level=optimization_level,
        initial_layout=list(physical_qubits),
        seed_transpiler=seed,
    )
    circuit = pm.run(problem.circuit)

    placed = circuit.layout.initial_index_layout(filter_ancillas=True)
    if list(placed) != list(physical_qubits):
        raise RuntimeError(f"Transpiler placed the circuit on {placed}, not on {list(physical_qubits)}.")

    return GeneratedProblem(
        config=problem.config,
        circuit=circuit,
        observable=problem.observable.apply_layout(circuit.layout),
        ideal_bitstring=problem.ideal_bitstring,
        ideal_measurement_value=problem.ideal_measurement_value,
        extra_params={**problem.extra_params, "initial_layout": list(physical_qubits)},
    )


def preflight_layout(technique, backend_info, pinned: GeneratedProblem, layout_dir: str, max_gamma: float,
                     shot_settings: list[int], per_group: bool) -> dict:
    """Propagate once for a layout, then plan every configuration of it. Submits no jobs."""

    pna_cfg = technique.config.technique_config
    name = os.path.basename(layout_dir)

    # -- The circuit PNA will run, as PNA_Open.run transpiles it --
    transpiled = IBMBackendProvider.transpiler(backend_info, pinned)
    if (dict(transpiled.circuit.count_ops()) != dict(pinned.circuit.count_ops())
            or not transpiled.observable.equiv(pinned.observable)):
        raise RuntimeError("PNA's transpilation changed the pinned circuit or its observable.")

    active_qubits = sorted({
        transpiled.circuit.find_bit(qubit).index
        for instruction in transpiled.circuit.data for qubit in instruction.qubits
    })

    # -- Noise model and the propagation shared by every configuration of the layout --
    model = technique._build_noise_model(transpiled.circuit, pna_cfg)
    overhead = check_sampling_overhead(model)

    # The layouts are kept fixed across runs while the calibration moves, so a layout
    # chosen under the cap can drift past it by the time it runs
    if overhead["log10_gamma"] > max_gamma:
        logger.warning(
            "The %s layout's sampling overhead is log10 gamma=%.2f on today's calibration, "
            "above the %.1f cap it was selected under.", name, overhead["log10_gamma"], max_gamma,
        )

    start = time.perf_counter()
    mitigating_observable = technique._generate_mitigating_observable(
        model.to_noisy_circuit(), transpiled.observable, pna_cfg
    )
    propagation_seconds = time.perf_counter() - start

    coeffs = np.abs(mitigating_observable.coeffs)
    num_terms = len(mitigating_observable)
    num_nonzero = int(np.count_nonzero(coeffs))

    logger.warning(
        "Propagated observable on %s: %d terms (%d nonzero), 1-norm %.4g, in %.1fs",
        pinned.extra_params["initial_layout"], num_terms, num_nonzero, float(coeffs.sum()), propagation_seconds,
    )

    # -- Retained term sets --
    # Truncation keeps the largest |coeff| terms, so the retained sets are nested and
    # two budgets keep the same nonzero terms once the smaller one reaches every
    # nonzero term. Those configurations measure the same thing.
    terms = {}
    for num_terms_to_measure in sorted(term_budgets):
        retained_nonzero = min(num_terms_to_measure, num_nonzero)
        equivalent_to = next(
            (smaller for smaller in sorted(term_budgets)
             if smaller < num_terms_to_measure and min(smaller, num_nonzero) == retained_nonzero),
            None,
        )
        if equivalent_to is not None:
            logger.warning(
                "Term budget %d keeps the same %d nonzero terms as budget %d: equivalent configurations.",
                num_terms_to_measure, retained_nonzero, equivalent_to,
            )
        elif num_nonzero < num_terms_to_measure:
            logger.warning(
                "Term budget %d is distinct but only %d nonzero terms exist to retain.",
                num_terms_to_measure, num_nonzero,
            )
        terms[str(num_terms_to_measure)] = {
            "retained_nonzero_terms": retained_nonzero,
            "fully_used": num_nonzero >= num_terms_to_measure,
            "equivalent_to": equivalent_to,
        }

    # -- Measurement plan of every configuration --
    base_precision = 1.0 / np.sqrt(transpiled.config.shots)
    configurations = {}
    for num_terms_to_measure in term_budgets:
        measured_observable, truncated_one_norm = technique._truncate_observable(
            mitigating_observable, num_terms_to_measure
        )
        for shot_setting in shot_settings:
            cfg = technique_config_for(num_terms_to_measure, shot_setting, pna_cfg.min_shots_per_group,
                                       per_group).technique_config
            tiers = technique._partition_observable(measured_observable, cfg, base_precision)
            plan = measurement_plan(tiers, technique.last_allocation)
            plan.update({
                "retained_terms": len(measured_observable),
                "measurement_groups": sum(tier["num_groups"] for tier in plan["tiers"]),
                "truncated_one_norm": truncated_one_norm,
                "measured_one_norm": float(np.abs(measured_observable.coeffs).sum()),
                **terms[str(num_terms_to_measure)],
            })

            key = configuration_key(num_terms_to_measure, shot_setting, per_group)
            config_dir = os.path.join(layout_dir, key)
            os.makedirs(config_dir, exist_ok=True)
            with open(os.path.join(config_dir, "measurement_plan.json"), "w") as f:
                json.dump(plan, f, indent=2)

            # The preflight record keeps the allocation, the plan file also the groups
            configurations[key] = {**plan, "tiers": technique.last_allocation["tiers"]}

            logger.warning(
                "Plan %s terms=%d %s: %d retained terms in %d groups, %d planned shots %s",
                name, num_terms_to_measure, shot_label(shot_setting, per_group), plan["retained_terms"],
                plan["measurement_groups"],
                plan["planned_shots"], [t["shots_per_group"] for t in plan["tiers"]],
            )

    return {
        "physical_qubits": pinned.extra_params["initial_layout"],
        "active_physical_qubits": active_qubits,
        "circuit_ops": dict(transpiled.circuit.count_ops()),
        "circuit_depth": transpiled.circuit.depth(),
        "layout_metrics": compute_layout_error_metrics(
            backend_info.source_backend or backend_info.backend, transpiled.circuit
        ).to_dict(),
        "observable": sparse_terms(transpiled.observable),
        "noise_model_summary": model.summary(),
        "sampling_overhead": overhead,
        "propagation_seconds": propagation_seconds,
        "mitigating_observable_terms": num_terms,
        "mitigating_observable_nonzero_terms": num_nonzero,
        "mitigating_observable_one_norm": float(coeffs.sum()),
        "term_budgets": terms,
        "configurations": configurations,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run the PNA-pre configuration experiment (layouts x term budgets x shot budgets).")
    parser.add_argument("--api-key", type=str, default=None, help="Actual api-key to use")
    parser.add_argument("--api-file", type=str, default=apikey_file, help="File containing the API key for IBM Quantum Cloud.")
    parser.add_argument("--output-dir", type=str, default=output_dir_base, help="Directory to store the results under (a timestamped run directory is created).")
    parser.add_argument("--run-dir", type=str, default=None, help="Existing run directory to continue: configurations with a result already there are skipped.")
    parser.add_argument("--qasm-file", type=str, default=qasm_program, help="QASM program to run (mirrored).")
    parser.add_argument("--backend-name", type=str, default=backend_name, help="Name of the backend to execute on.")
    parser.add_argument("--real", action="store_true", default=False, help="Running on real QPUs instead of simulation.")
    parser.add_argument("--layout-file", type=str, default=None, help="layouts.json of an earlier run, to reuse its good and bad layouts instead of selecting new ones.")
    parser.add_argument("--max-coupling-error", type=float, default=max_coupling_error, help="Couplings with a larger 2q error are excluded from layout selection.")
    parser.add_argument("--max-log10-gamma", type=float, default=max_log10_gamma, help="Largest PNA sampling overhead (log10 gamma) a selected layout may carry; the bad layout is the worst placement under it.")
    parser.add_argument("--seed-transpiler", type=int, default=seed_transpiler, help="Transpiler seed for layout selection and the runs.")
    parser.add_argument("--min-shots-per-group", type=int, default=min_shots_per_group, help="Fewest shots any measurement group gets.")
    parser.add_argument("--calibration-from", type=str, default=None, help="Simulate with a stored device calibration instead of the live one: a pna_pre_result.json of an earlier run (or a BackendProperties JSON). Simulation only; needs no API key.")
    parser.add_argument("--shots-per-group", type=int, nargs="+", default=None, help="Give every measurement group exactly these many shots (one configuration each) instead of splitting the total shot budgets.")
    parser.add_argument("--preflight-only", action="store_true", default=False, help="Select layouts, propagate and save the measurement plans, but submit no jobs.")
    parser.add_argument("--skip-equivalent", action="store_true", default=False, help="Skip configurations whose retained nonzero terms equal those of a smaller term budget.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    return parser.parse_args()

if __name__ == "__main__":

    # Parse command-line arguments
    args = parse_args()

    # A continued run writes into its own directory, a new one into a timestamped one
    output_base_dir = pathlib.Path(args.run_dir or pathlib.Path(args.output_dir) / datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(output_base_dir, exist_ok=True)

    # Set logging level based on verbose flag and configure file logging
    log_file = os.path.join(output_base_dir, "configuration_experiments.log")
    log_level = logging.INFO if args.verbose else logging.WARNING

    # Mirror every byte written to stdout/stderr into the log file before logging is
    # configured, so nothing printed by this script or its dependencies is lost.
    tee_stdio_to_file(log_file)

    # Configure logging to write to the console only; the tee above puts it in the
    # file. force=True overrides any root handler an imported library installed.
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stderr)],
        force=True,
    )

    # Route warnings.warn() through logging instead of straight to stderr.
    logging.captureWarnings(True)

    logger.info(f"Logging to file: {log_file}")
    logger.info(f"Output directory: {output_base_dir}")


    if args.calibration_from and args.real:
        sys.exit("--calibration-from replays a stored calibration in simulation; it cannot be used with --real.")

    # Load the API key (a replayed calibration needs no connection)
    token = ""
    if args.calibration_from:
        pass
    elif args.api_key:
        token = args.api_key
    else:
        with open(args.api_file, "r") as f:
            data = json.load(f)

        token = data["apikey"]
        logger.info("API Key fetched successfully.")

    prog = args.qasm_file

    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    ###
    # Backend Setup
    ###

    if not args.real:
        logger.warning("Simulation mode enabled. Circuits will be executed on a local simulator instead of real QPUs.")
        backend_type = BackendType.IBM.AER_FROM_NOISE
    else:
        logger.warning("Real QPU mode enabled. Circuits will be executed on real quantum hardware.")
        backend_type = BackendType.IBM.REAL_IBM

    if args.calibration_from:
        # The device's bundled fake has the right topology; its calibration is
        # replaced with the stored one before the simulator's noise model is built
        fake_name = "fake_" + args.backend_name.removeprefix("ibm_")
        backend_info = IBMBackendProvider(BackendConfig(
            backend_name=fake_name,
            backend_type=BackendType.IBM.FAKE_IBM,
            optimization_level=optimization_level
        )).get_backend()
        if backend_info.source_backend.name != fake_name:
            sys.exit(f"No bundled fake device {fake_name} to replay a calibration of {args.backend_name} on.")
        replayed = replay_calibration(backend_info.source_backend, load_calibration(args.calibration_from))
        logger.warning(f"Replaying the {args.backend_name} calibration of {replayed['last_update_date']} from "
                       f"{args.calibration_from}: {replayed['replaced']} target entries replaced, "
                       f"{replayed['kept']} kept from {fake_name}.")
    else:
        backend_config = BackendConfig(
            backend_name=args.backend_name,
            apikey=token,
            backend_type=backend_type,
            optimization_level=optimization_level
        )

        backend_info = IBMBackendProvider(backend_config).get_backend()

    if not args.real:
        # The layouts pin the circuit to the device's physical qubits (up to 155), but
        # AerSimulator(noise_model=...) has a 31-qubit target, so the local Estimator
        # fails to transpile its X/Y measurement-basis circuits onto qubits past 30.
        # The same noise model on the device's own target, as the QPU's Estimator sees it.
        simulator = AerSimulator.from_backend(backend_info.source_backend)
        backend_info = dataclasses.replace(
            backend_info,
            backend=simulator,
            noise_model=simulator.options.noise_model,
            coupling_map=simulator.target.build_coupling_map(),
            num_qubits=simulator.num_qubits,
            name=f"aer_replay_{args.backend_name}" if args.calibration_from else backend_info.name,
        )

    logger.info(f"Backend Name: {backend_info.name}")

    working_dir = os.path.join(output_base_dir, args.backend_name, os.path.basename(prog).replace('.qasm', ''))
    os.makedirs(working_dir, exist_ok=True)


    ###
    # Circuit Generation
    ###

    # Load the circuit from the QASM file

    circuit = qiskit.QuantumCircuit.from_qasm_file(prog)

    config = ProblemConfig(problem_type=WorkloadType.Benchmark.QASMBench, num_qubits=circuit.num_qubits, num_gates=circuit.size(), generate_mirror=True)
    problem = QASMBenchmark(config=config, qasm_file=prog).generate()


    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    ###
    # Layouts (chosen once, then reused by every run through --layout-file)
    ###

    layout_file = os.path.join(output_base_dir, "layouts.json")
    source_layout_file = args.layout_file or (layout_file if os.path.exists(layout_file) else None)

    if source_layout_file:
        with open(source_layout_file, "r") as f:
            layout_record = json.load(f)
        logger.warning(f"Reusing layouts from {source_layout_file}: "
                       f"{ {name: layout['qubits'] for name, layout in layout_record['layouts'].items()} }")

        if layout_record["num_qubits"] != problem.circuit.num_qubits:
            raise ValueError(f"{source_layout_file} is for a {layout_record['num_qubits']}-qubit circuit, "
                             f"not {problem.circuit.num_qubits}.")
        if layout_record.get("backend") not in (None, args.backend_name):
            logger.warning(f"{source_layout_file} was selected on {layout_record['backend']}, running on {args.backend_name}.")
        if layout_record.get("seed_transpiler") not in (None, args.seed_transpiler):
            logger.warning(f"{source_layout_file} was scored with seed_transpiler={layout_record['seed_transpiler']}, "
                           f"running with {args.seed_transpiler}: the router may not land where it was scored.")
    else:
        logging.warning("Selecting the good and bad layouts...")
        layout_record = select_layouts(backend_info, problem, args.max_coupling_error, args.max_log10_gamma, args.seed_transpiler)

    # Every run directory carries the layouts it ran on
    with open(layout_file, "w") as f:
        json.dump(layout_record, f, indent=2)

    layouts = {name: layout_record["layouts"][name]["qubits"] for name in layout_strategies}
    logger.warning(f"Layouts: {layouts}")

    pinned_problems = {
        name: pin_layout(backend_info, problem, qubits, args.seed_transpiler)
        for name, qubits in layouts.items()
    }


    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    ###
    # Preflight: propagate once per layout and plan every configuration, before any job
    ###

    propagation_caches = {name: {} for name in layouts}

    # Each configuration's shots: a fixed count per measurement group, or a total
    # budget split across the groups
    per_group = args.shots_per_group is not None
    shot_settings = args.shots_per_group if per_group else shot_budgets

    preflight = {
        "backend": backend_info.name,
        "program": prog,
        "term_budgets": term_budgets,
        "shot_budgets": None if per_group else shot_budgets,
        "shots_per_group": shot_settings if per_group else None,
        "min_shots_per_group": args.min_shots_per_group,
        "layouts": {},
    }
    for name, pinned in pinned_problems.items():
        logging.warning(f"Preflight for the {name} layout {layouts[name]}...")

        technique = PNA_PreBudgeted(
            backend_info,
            technique_config_for(max(term_budgets), max(shot_settings), args.min_shots_per_group, per_group),
            propagation_cache=propagation_caches[name],
        )
        preflight["layouts"][name] = preflight_layout(
            technique, backend_info, pinned, os.path.join(working_dir, name), args.max_log10_gamma,
            shot_settings, per_group,
        )

    planned_total = sum(
        configuration["planned_shots"]
        for layout in preflight["layouts"].values()
        for configuration in layout["configurations"].values()
    )
    preflight["planned_mitigated_shots_total"] = planned_total
    # Fixed shots per group have no budget: the total follows from the group counts
    preflight["budget_total"] = planned_total if per_group else len(layouts) * len(term_budgets) * sum(shot_budgets)
    preflight["equivalent_configurations"] = [
        {"layout": name, "term_budget": k, "equivalent_to": info["equivalent_to"]}
        for name, layout in preflight["layouts"].items()
        for k, info in layout["term_budgets"].items() if info["equivalent_to"] is not None
    ]

    with open(os.path.join(output_base_dir, "preflight.json"), "w") as f:
        f.write(jsonpickle.encode(preflight, unpicklable=False, keys=True, indent=4))  # type: ignore

    logger.warning(f"Preflight done: {planned_total} planned mitigated shots against a "
                   f"{preflight['budget_total']} budget; equivalent configurations: "
                   f"{preflight['equivalent_configurations'] or 'none'}")

    if args.preflight_only:
        logger.warning("Preflight only, no jobs submitted.")
        sys.exit(0)


    ################################################################################################################
    ################################################################################################################
    ################################################################################################################


    ###
    # Execution
    ###

    # Layouts innermost, so the good and bad run of a configuration are submitted back to
    # back and calibration drift over the run does not line up with the layout.
    summary_rows = []
    failures = 0
    for num_terms_to_measure in term_budgets:
        for shot_setting in shot_settings:
            for name, pinned in pinned_problems.items():

                config_key = configuration_key(num_terms_to_measure, shot_setting, per_group)
                plan = preflight["layouts"][name]["configurations"][config_key]
                config_dir = os.path.join(working_dir, name, config_key)
                result_file = os.path.join(config_dir, "pna_pre_result.json")
                # A total budget to stay under, or None when each group's shots are fixed
                budget = None if per_group else shot_setting
                label = f"{name} terms={num_terms_to_measure} {shot_label(shot_setting, per_group)}"

                row = {
                    "layout": name,
                    "physical_qubits": layouts[name],
                    "term_budget": num_terms_to_measure,
                    "shot_budget": budget,
                    "shots_per_group": shot_setting if per_group else None,
                    "retained_terms": plan["retained_terms"],
                    "retained_nonzero_terms": plan["retained_nonzero_terms"],
                    "equivalent_to": plan["equivalent_to"],
                    "measurement_groups": plan["measurement_groups"],
                    "planned_shots": plan["planned_shots"],
                }

                if os.path.exists(result_file):
                    logger.warning(f"Skipping {label}: {result_file} exists.")
                    with open(result_file, "r") as f:
                        summary_rows.append({**row, "status": "existing", **result_summary(json.load(f), budget)})
                    continue
                if args.skip_equivalent and plan["equivalent_to"] is not None:
                    logger.warning(f"Skipping {label}: equivalent to term budget {plan['equivalent_to']}.")
                    summary_rows.append({**row, "status": "skipped_equivalent"})
                    continue

                ##
                # PNA (pre) Mitigation with qiskit-addon-pna (vanilla), uniform shots per group
                ##

                logging.warning(f"Running PNA-pre on {label}...")

                technique_config = technique_config_for(num_terms_to_measure, shot_setting, args.min_shots_per_group, per_group)
                technique = PNA_PreBudgeted(backend_info, technique_config, propagation_cache=propagation_caches[name])

                try:
                    baseline_time = time.perf_counter()

                    mitigated_result = technique.run(pinned)

                    stop_time = time.perf_counter() - baseline_time
                except Exception as e:
                    logger.exception(f"{label} failed")
                    summary_rows.append({**row, "status": "failed", "error": repr(e)})
                    failures += 1
                    continue

                # The run re-plans from the same propagated observable, so it must land
                # on exactly the plan saved in preflight
                if technique.last_allocation["tiers"] != plan["tiers"]:
                    logger.warning(f"{label}: executed allocation {technique.last_allocation['tiers']} "
                                   f"differs from the saved plan {plan['tiers']}.")

                executed_shots = mitigated_result.metadata["executed_shots_mitigated"]
                if executed_shots != plan["planned_shots"]:
                    logger.warning(f"{label}: executed {executed_shots} mitigated shots, planned {plan['planned_shots']}.")

                # Add the start time to the milestones

                execution_time_milestones = {"start": 0.0}
                if 'time_milestones' in mitigated_result.metadata:
                    for key, value in mitigated_result.metadata['time_milestones'].items():
                        execution_time_milestones[key] = value - baseline_time
                execution_time_milestones["end"] = stop_time
                execution_time_milestones["total"] = stop_time

                # Consolidated execution results:
                execution_results = consolidate_execution_results(mitigated_result)
                mitigated_result.metadata["results_metadata"] = execution_results.metadata

                configuration = {
                    "layout": name,
                    "physical_qubits": layouts[name],
                    "term_budget": num_terms_to_measure,
                    "shot_budget": budget,
                    "shots_per_group": shot_setting if per_group else None,
                    "allocation": technique.last_allocation,
                    "planned_shots": plan["planned_shots"],
                    "equivalent_to": plan["equivalent_to"],
                    # The propagation ran once in preflight; this run reused it
                    "propagation_reused": True,
                    "propagation_seconds": preflight["layouts"][name]["propagation_seconds"],
                    "measurement_plan_file": os.path.join(config_dir, "measurement_plan.json"),
                }

                data = {
                    "raw_value": float(mitigated_result.raw_value) if mitigated_result.raw_value is not None else None,
                    "mitigated_value": float(mitigated_result.mitigated_value),
                    "mitigated_fidelity": float(mitigated_result.mitigated_fidelity),
                    "std_error": float(mitigated_result.std_error) if mitigated_result.std_error is not None else None,
                    "job_id": execution_results.job_ids,
                    "quantum_usage_data": execution_results.quantum_usage_data,
                    "backend_data": execution_results.backend_data,
                    "configuration": configuration,
                    "metadata": mitigated_result.metadata,
                    "execution_time_milestones": execution_time_milestones,
                }
                with open(result_file, "w") as f:
                    f.write(jsonpickle.encode(data, unpicklable=False, keys=True, indent=4))  # type: ignore

                summary_rows.append({**row, "status": "done", **result_summary(data, budget)})

                # Rewritten after every configuration, so a run that dies part way keeps its summary
                with open(os.path.join(output_base_dir, "configurations_summary.json"), "w") as f:
                    f.write(jsonpickle.encode(summary_rows, unpicklable=False, keys=True, indent=4))  # type: ignore

                # Each group's shots reach the Estimator as a precision, which the local
                # Estimator turns back into exactly the planned shots. If the backend
                # converts it differently every later configuration would spend the
                # wrong budget too, so stop at the first one that is over budget or off
                # by more than a shot per group. The result above is kept.
                if ((budget is not None and executed_shots > budget)
                        or abs(executed_shots - plan["planned_shots"]) > plan["measurement_groups"]):
                    logger.error(f"Stopping: {label} executed {executed_shots} mitigated shots against "
                                 f"{plan['planned_shots']} planned ({plan['measurement_groups']} groups, budget "
                                 f"{budget}). The backend does not turn the requested precision into the planned shots.")
                    sys.exit(1)

    with open(os.path.join(output_base_dir, "configurations_summary.json"), "w") as f:
        f.write(jsonpickle.encode(summary_rows, unpicklable=False, keys=True, indent=4))  # type: ignore

    # Every column any row has, in the order they first appear
    fields = list(dict.fromkeys(key for row in summary_rows for key in row))
    with open(os.path.join(output_base_dir, "configurations_summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    logger.warning(f"Done: {sum(row['status'] == 'done' for row in summary_rows)} configurations run, "
                   f"{failures} failed. Summary in {output_base_dir}")

    if failures:
        sys.exit(1)
