"""
Replaying a saved SQD quantum execution.

The quantum half of an SQD run is a fixed set of bitstrings: once the shots are
back, nothing downstream touches the device again. Saving them lets the
classical half - postselection, configuration recovery and the selected-CI
solves - be rerun and profiled on its own, any number of times, without
spending queue time or letting device drift between runs change the input.

``save_execution`` is called by :class:`~...sqd.ibm.SQD_IBM` right after
sampling, before anything classical runs, so a cache survives a solve that
fails. ``SQD_Cached`` reads one back and sends it through the identical
``postselect_and_solve`` the hardware path uses.
"""

from __future__ import annotations

import json
import logging
import time

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from qem_profiler.backends.base import ExecutionResult
from qem_profiler.techniques.base import QEMTechniqueBase, MitigatedResult
from qem_profiler.techniques.sqd.ibm import (
    _complex_array_to_dict,
    postselect_and_solve,
)
from qem_profiler.utils.config import ResultType
from qem_profiler.workloads.base import GeneratedProblem


logger = logging.getLogger(__name__)


# File name a cached execution is written under inside a run's working
# directory, and looked up under when one is loaded.
EXECUTION_CACHE_NAME = "sqd_execution.npz"


def save_execution(path: str, bitstring_matrix: np.ndarray,
                   metadata: dict[str, Any]) -> None:
    """Write sampled bitstrings and their provenance to ``path``.

    The bits are packed one per qubit, as ``samples.npz`` already does. The
    metadata goes in as a JSON string rather than pickled objects so the file
    loads with ``allow_pickle=False``.
    """
    np.savez_compressed(
        path,
        packed_bits=np.packbits(bitstring_matrix, axis=1),
        num_qubits=np.array(bitstring_matrix.shape[1]),
        metadata=np.array(json.dumps(
            {"saved_at": datetime.now().isoformat(), **metadata})),
    )


def load_execution(path: str) -> dict[str, Any]:
    """Read a cache written by ``save_execution``.

    Returns the bitstrings as an MSB-first bool matrix, one row per shot - the
    form ``postselect_and_solve`` takes - alongside the saved metadata.
    """
    with np.load(path, allow_pickle=False) as data:
        num_qubits = int(data["num_qubits"])
        bitstring_matrix = np.unpackbits(
            data["packed_bits"], axis=1, count=num_qubits).astype(bool)
        metadata = json.loads(str(data["metadata"]))

    return {
        "bitstring_matrix": bitstring_matrix,
        "num_qubits": num_qubits,
        "shots": int(bitstring_matrix.shape[0]),
        "metadata": metadata,
        "path": path,
    }


def read_execution_metadata(path: str) -> dict[str, Any]:
    """The metadata of a cache, without unpacking its shots."""
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["metadata"]))


def find_executions(backend_dir: str, instance_name: str,
                    layouts: list[str] | None = None) -> list[str]:
    """Every cache under ``backend_dir`` that belongs to ``instance_name``.

    Matched on the instance recorded inside the cache, so ``h10_r0.95_n20``
    does not pick up ``h10_r0.95_n20_local``'s caches through a shared prefix.
    A cache with no recorded instance is matched on its directory name, which
    ``--save-sqd-execution`` sets to the instance name. ``layouts``, when
    given, keeps only caches whose recorded layout strategy is in it.
    """
    found = []
    for path in sorted(Path(backend_dir).glob(f"*/{EXECUTION_CACHE_NAME}")):
        metadata = read_execution_metadata(str(path))
        if (metadata.get("instance") or path.parent.name) != instance_name:
            continue
        if layouts is not None and metadata.get("layout_strategy") not in layouts:
            continue
        found.append(str(path))
    return found


def truncate_execution(execution: dict[str, Any], shots: int) -> dict[str, Any]:
    """The first ``shots`` shots of a cached execution.

    Shots are independent draws, so a prefix is itself a valid execution at
    the smaller budget - and successive budgets in a sweep are nested subsets
    of one run, which keeps device drift off the shot axis.
    """
    if shots > execution["shots"]:
        raise ValueError(
            f"{execution['path']} holds {execution['shots']} shots; "
            f"{shots} were requested.")
    return {**execution,
            "bitstring_matrix": execution["bitstring_matrix"][:shots],
            "shots": shots}


class SQD_Cached(QEMTechniqueBase):
    """SQD over bitstrings from a saved execution instead of a device.

    The execution is read from ``problem.extra_params["cached_execution"]``,
    already loaded by ``load_execution``. Loading is left to the caller so the
    disk read falls outside whatever profiling window wraps ``run``, which then
    covers the classical postprocessing and nothing else.

    Emits the same metadata schema as :class:`~...sqd.ibm.SQD_IBM`, with the
    job id and layout carried over from the run that produced the shots.
    """

    def run(
        self,
        problem: GeneratedProblem,
        pre_function: Callable | None = None,
        post_function: Callable | None = None,
    ) -> MitigatedResult:

        params = problem.extra_params
        execution = params.get("cached_execution")
        if execution is None:
            raise ValueError(
                "SQD_Cached needs extra_params['cached_execution'], as "
                "returned by load_execution().")

        bitstring_matrix = execution["bitstring_matrix"]
        saved = execution["metadata"]

        # A cache from a different instance would solve without complaint and
        # report a meaningless energy, so check what can be checked.
        if execution["num_qubits"] != problem.circuit.num_qubits:
            raise ValueError(
                f"cached execution {execution['path']} has "
                f"{execution['num_qubits']} qubits; the instance has "
                f"{problem.circuit.num_qubits}.")
        for key in ("num_alpha", "num_beta"):
            if key in saved and int(saved[key]) != int(params[key]):
                raise ValueError(
                    f"cached execution {execution['path']} has {key}="
                    f"{saved[key]}; the instance has {params[key]}.")

        shots = execution["shots"]

        # Same four-stamp shape as the hardware path. The first span is empty
        # because no sampling happens here; the original sampling time is in
        # `cached_execution` below.
        time_milestones = [time.perf_counter()]
        time_milestones.append(time.perf_counter())

        pre_function() if pre_function else None

        time_milestones.append(time.perf_counter())

        solved = postselect_and_solve(bitstring_matrix, params)

        time_milestones.append(time.perf_counter())

        post_function() if post_function else None

        total_energy = solved["total_energy"]
        sci_state_summary = solved["sci_state_summary"]

        eresult = ExecutionResult(
            job_id=saved.get("job_id"),
            raw_result=None,
            result_type=ResultType.EIGEN,
            measurement_value=total_energy,
            fidelity=0,
            metadata={
                "eigenvalues": _complex_array_to_dict(np.array([total_energy])),
                "eigenvectors": (
                    sci_state_summary["amplitudes"]
                    if sci_state_summary["amplitudes_inline"]
                    else {"real": [], "imag": [],
                          "note": f"{sci_state_summary['num_amplitudes']} "
                                  "amplitudes; too large to inline. See "
                                  "sci_state_summary.dominant_configurations, "
                                  "or the saved .npz for the full vector."}
                ),
                **solved,
                # The layout the shots were taken on, as recorded at the time.
                "layout": saved.get("layout"),
                "cached_execution": {
                    "path": execution["path"],
                    "job_id": saved.get("job_id"),
                    "backend": saved.get("backend"),
                    "layout_strategy": saved.get("layout_strategy"),
                    # What the cache holds versus the prefix replayed here.
                    "cached_shots": saved.get("shots"),
                    "shots_used": shots,
                    "quantum_execution_time": saved.get("quantum_execution_time"),
                    "saved_at": saved.get("saved_at"),
                },
            },
        )

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=[eresult],
            mitigated_value=eresult.measurement_value,
            raw_value=None,
            std_error=0,
            # Nothing ran on a device in this call.
            num_circuits_executed=0,
            total_shots=shots,
            metadata={
                "technique": "sqd",
                "provider": "cached",
                "num_samples": shots,
                "time_milestones": time_milestones,
            },
        )
