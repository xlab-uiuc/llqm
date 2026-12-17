"""Sample-based quantum diagonalization (SQD) of a qubit Hamiltonian, as LLQM tasks.

The program is sampled in the computational basis, the distinct sampled
bitstrings span a subspace, and the Hamiltonian (the application's single
observable) is projected onto that subspace and diagonalized. Phases: a CPU
task prepares the measured circuit; one QPU task samples it; a CPU task
projects and diagonalizes (``qiskit-addon-sqd``), with a dense solver when
the subspace is too small for the sparse eigensolver; the terminal
continuation submits the computed eigenvalues, the ground state when
requested, and the solver diagnostics. No placeholder value is produced.
"""

from collections.abc import Mapping
from functools import partial
from typing import Any

import numpy as np

from llqm.backends.base import PYTHON_CPU, QISKIT_SAMPLER, BackendDescription
from llqm.common.types import JSONObject, JSONValue
from llqm.common.validation import validate_positive_integer
from llqm.core.application import Application
from llqm.core.artifact import Artifact, ArtifactKind
from llqm.core.continuation import ContinuationInputs
from llqm.core.job import JobContext
from llqm.core.task import QPUOperation
from llqm.techniques.base import (
    COMMON_OPTIONS,
    Technique,
    TechniqueContext,
    circuit_problems,
    cpu_resources,
    new_id,
    parse_common_options,
)
from llqm.techniques.unmitigated import prepare_sampling_circuit

__all__ = ["SQD", "solve_sampled_subspace", "counts_to_bitstrings"]

MAX_QUBITS = 63


def counts_to_bitstrings(counts: Mapping[str, int]) -> np.ndarray:
    """Return the distinct sampled bitstrings as a boolean matrix (leftmost character first)."""
    return np.array([[c == "1" for c in key] for key in sorted(counts)], dtype=bool)


def solve_sampled_subspace(counts: Mapping[str, int], hamiltonian: Any, *, num_eigenvalues: int = 1,
                           return_eigenvectors: bool = False) -> dict[str, Any]:
    """Project ``hamiltonian`` onto the sampled bitstrings and return its lowest eigenvalues.

    The sparse solver (``solve_qubit``) needs more distinct bitstrings than
    eigenvalues plus one; smaller subspaces are solved densely.
    """
    from qiskit_addon_sqd.qubit import project_operator_to_subspace, solve_qubit, sort_and_remove_duplicates

    bitstrings = counts_to_bitstrings(counts)
    unique = sort_and_remove_duplicates(bitstrings)
    dimension = unique.shape[0]
    if dimension > num_eigenvalues + 1:
        # eigsh defaults to the largest magnitude; the ground energy is the smallest algebraic.
        values, vectors = solve_qubit(bitstrings, hamiltonian, k=num_eigenvalues, which="SA")
        solver = "sparse_eigsh"
    else:
        projected = project_operator_to_subspace(unique, hamiltonian)
        values, vectors = np.linalg.eigh(projected.toarray())
        values, vectors = values[:num_eigenvalues], vectors[:, :num_eigenvalues]
        solver = "dense_eigh"
    order = np.argsort(np.real(values))
    values = np.real(np.asarray(values)[order])
    result = {"eigenvalues": [float(v) for v in values], "energy": float(values[0]), "solver": solver,
              "subspace_dimension": int(dimension), "num_samples": int(sum(counts.values())),
              "subspace_bitstrings": ["".join("1" if b else "0" for b in row) for row in unique]}
    if return_eigenvectors:
        vectors = np.asarray(vectors)[:, order]
        result["eigenvectors"] = {"real": vectors.real.tolist(), "imag": vectors.imag.tolist()}
    return {"solution": result}


class SQD(Technique):
    """Sample-based quantum diagonalization of the application's Hamiltonian.

    Options: the common ``shots``, ``seed``, ``optimization_level``,
    ``initial_layout`` and ``process_isolation``; ``num_eigenvalues``
    (default 1) and ``return_eigenvectors`` (default False).
    """

    name = "sqd"
    implementation = "llqm.sqd.qiskit_addon_sqd"

    def __init__(self, options: Mapping[str, JSONValue] | None = None) -> None:
        """Validate options; unknown option names are rejected."""
        options = dict(options or {})
        specific = {"num_eigenvalues": options.pop("num_eigenvalues", 1),
                    "return_eigenvectors": options.pop("return_eigenvectors", False)}
        self.options = {**parse_common_options(self.name, options, COMMON_OPTIONS), **specific}
        validate_positive_integer(specific["num_eigenvalues"], "num_eigenvalues")

    @property
    def configuration(self) -> JSONObject:
        """Return the options recorded as provenance."""
        return {**self.options, "mitigation": None, "solver_provider": "qiskit-addon-sqd"}

    def planned_shots(self, application: Application) -> int:
        """Return the single sampling task's shots."""
        return self.options["shots"]

    def admission_problems(self, application: Application, backend: BackendDescription) -> tuple[str, ...]:
        """Require one Hamiltonian observable on fewer than 64 qubits."""
        problems = circuit_problems(application, backend, layout=self.options["initial_layout"],
                                    seeded=self.options["seed"] is not None, needs_observables=True)
        if len(application.observables) != 1:
            problems.append("sqd diagonalizes one Hamiltonian; submit exactly one observable")
        if application.program.num_qubits > MAX_QUBITS:
            problems.append(f"sqd supports at most {MAX_QUBITS} qubits")
        if self.options["twirling"] is not None:
            problems.append("sqd does not support twirling")
        if application.constraints.fidelity_target is not None:
            problems.append("fidelity_target cannot be assessed for sqd: no reference metric for sampled energies")
        return tuple(problems)

    def start(self, job: JobContext, context: TechniqueContext) -> None:
        """Register the preparation task and its continuation."""
        plan = job.plan_version
        app = job.application
        layout = list(context.initial_layout) if context.initial_layout is not None else self.options["initial_layout"]
        cid = new_id()
        operation = partial(prepare_sampling_circuit, app.program, parameters=dict(app.parameters),
                            target=context.compilation_target, optimization_level=self.options["optimization_level"],
                            seed_transpiler=self.options["seed"], initial_layout=layout)
        task = self._task(job, plan_version=plan, task_type=PYTHON_CPU, operation=operation, stage="sqd_prepare",
                          continuation_id=cid, expected_outputs={"sampling_circuit": "sampling_circuit"},
                          resources=cpu_resources(self.options["process_isolation"]),
                          calibration_snapshot_ids=context.snapshot_ids)
        job.register(tasks=(task,), continuations=(self._continuation(
            job, continuation_id=cid, plan_version=plan, stage="sqd_prepare",
            handler=partial(self._on_prepared, job, cid, plan, context), required_task_ids=(task.task_id,)),))

    def _on_prepared(self, job, cid, plan, context, inputs: ContinuationInputs) -> None:
        """Create the sampling QPU task."""
        (artifact,), = inputs.values()
        circuit = artifact.data
        next_cid = new_id()
        seed = self.options["seed"]
        task = self._task(job, plan_version=plan, task_type=QISKIT_SAMPLER, stage="sqd_sample",
                          operation=QPUOperation(circuit=circuit, shots=self.options["shots"],
                                                 options={} if seed is None else {"seed_simulator": seed}),
                          continuation_id=next_cid, backend_id=context.backend.backend_id,
                          expected_outputs={reg.name: "counts" for reg in circuit.cregs},
                          input_refs={"circuit": artifact.artifact_id}, calibration_snapshot_ids=context.snapshot_ids)
        job.stage_continuation(cid, tasks=(task,), continuations=(self._continuation(
            job, continuation_id=next_cid, plan_version=plan, stage="sqd_sample",
            handler=partial(self._on_sampled, job, next_cid, plan, task.task_id),
            required_task_ids=(task.task_id,)),))

    def _on_sampled(self, job, cid, plan, task_id, inputs: ContinuationInputs) -> None:
        """Create the projection and diagonalization task."""
        (counts,) = inputs[task_id]
        next_cid = new_id()
        operation = partial(solve_sampled_subspace, hamiltonian=job.application.observables[0],
                            num_eigenvalues=self.options["num_eigenvalues"],
                            return_eigenvectors=self.options["return_eigenvectors"])
        solve = self._task(job, plan_version=plan, task_type=PYTHON_CPU, stage="sqd_solve", operation=operation,
                           continuation_id=next_cid, expected_outputs={"solution": "sqd_solution"},
                           input_refs={"counts": counts.artifact_id},
                           resources=cpu_resources(self.options["process_isolation"]))
        job.stage_continuation(cid, tasks=(solve,), continuations=(self._continuation(
            job, continuation_id=next_cid, plan_version=plan, stage="sqd_collect",
            handler=partial(self._on_solved, job, next_cid, plan, solve.task_id),
            required_task_ids=(solve.task_id,), expected_outputs={"solution": "sqd_energies"}),))

    def _on_solved(self, job, cid, plan, task_id, inputs: ContinuationInputs) -> None:
        """Submit the computed energies as the candidate."""
        (source,) = inputs[task_id]
        final = Artifact(kind=ArtifactKind.SQD_ENERGIES, output_name="solution", data=dict(source.data), job_id=job.job_id,
                         plan_version=plan, producer_continuation_id=cid, dependency_ids=(source.artifact_id,),
                         backend_id=source.backend_id, configuration=self.configuration,
                         metadata={"mitigation": None, "energy": source.data["energy"]})
        job.stage_continuation(cid, artifacts=(final,), candidate_artifact_id=final.artifact_id)
