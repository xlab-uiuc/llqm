"""
    
"""

from __future__ import annotations

import time

from typing import Callable

import numpy as np

from qiskit.circuit import ClassicalRegister
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2 as Sampler
from qiskit_addon_sqd.qubit import (
    solve_qubit,
    project_operator_to_subspace,
    sort_and_remove_duplicates,
)

from qem_profiler.backends.base import ExecutionResult
from qem_profiler.techniques.base import QEMTechniqueBase, MitigatedResult
from qem_profiler.utils.config import QEMTechnique, QEMProvider, ResultType
from qem_profiler.workloads.base import GeneratedProblem


def _complex_array_to_dict(arr: np.ndarray) -> dict:
    """Split a (possibly complex) numpy array into JSON-serializable parts.

    Returns ``{"real": [...], "imag": [...]}`` with nested lists matching the
    array's shape, so complex eigenvalues/eigenvectors survive json.dump.
    """
    arr = np.asarray(arr)
    return {"real": arr.real.tolist(), "imag": arr.imag.tolist()}


class SQD_IBM(QEMTechniqueBase):
    """SQD via IBM Runtime Estimator.
    """

    def run(
        self,
        problem: GeneratedProblem,
        pre_function: Callable | None = None,
        post_function: Callable | None = None,
    ) -> MitigatedResult:

        # Required Mitigation
        assert(self.config.technique == QEMTechnique.SQD)
        assert(self.config.provider == QEMProvider.Qiskit.SQD)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])

        # SQD samples computational-basis bitstrings, so the circuit must be
        # measured and run through the Sampler. We transpile the *unmeasured*
        # circuit and append the measurements afterward.s
        num_qubits = problem.circuit.num_qubits

        if num_qubits >= 64:
            raise ValueError(
                f"SQD/solve_qubit requires < 64 qubits, got {num_qubits}."
            )

        pm = generate_preset_pass_manager(
            backend=self.backend_info.backend,
            optimization_level=self.backend_info.config.optimization_level,
        )
        isa_circuit = pm.run(problem.circuit.copy())

        # Map each logical qubit to the physical qubit holding its state at the
        # end of the circuit. When transpilation applies no layout (e.g. a
        # noise-model AerSimulator with no coupling map), qubits map 1:1 and
        # layout is None, so fall back to the identity mapping.
        if isa_circuit.layout is not None:
            final_layout = isa_circuit.layout.final_index_layout()
        else:
            final_layout = list(range(num_qubits))

        creg = ClassicalRegister(num_qubits, "meas")
        isa_circuit.add_register(creg)
        for logical_index, physical_qubit in enumerate(final_layout):
            isa_circuit.measure(physical_qubit, creg[logical_index])

        time_milestones = []

        sampler = Sampler(mode=self.backend_info.backend)

        time_milestones.append(time.perf_counter())

        job = sampler.run([isa_circuit], shots=problem.config.shots)
        run_result = job.result()[0]

        time_milestones.append(time.perf_counter())

        # `.data.meas` is the Qiskit BitArray from the "meas" register added
        # above; solve_qubit needs a 2D bool matrix (one bitstring per row).
        bit_array = run_result.data.meas
        bitstring_matrix = bit_array.to_bool_array()

        pre_function() if pre_function else None

        time_milestones.append(time.perf_counter())

        # solve_qubit projects the Hamiltonian into the sampled subspace and
        # diagonalizes via the sparse solver eigsh; k=1 targets the ground
        # state (the default k=6 would fail on small subspaces). eigsh itself
        # cannot run when too few unique bitstrings were sampled (it requires
        # k < N-1), so for a degenerate subspace fall back to a dense solve.
        #
        # which="SA" (smallest algebraic) is required: solve_qubit forwards
        # kwargs straight to scipy's eigsh, whose default is "LM" (largest
        # *magnitude*). On a small, clean subspace the ground state happens to
        # also be the largest-magnitude eigenvalue, so the default silently
        # looks correct; on a noisy subspace containing high-energy
        # configurations it returns a large positive eigenvalue instead.
        num_unique = np.unique(bitstring_matrix, axis=0).shape[0]
        if num_unique > 2:
            values, vectors = solve_qubit(
                bitstring_matrix, problem.observable, k=1, which="SA"
            )
        else:
            print(f"Only {num_unique} unique bitstrings sampled; using dense solver fallback.")
            unique_bitstrings = sort_and_remove_duplicates(bitstring_matrix)
            ham_proj = project_operator_to_subspace(unique_bitstrings, problem.observable)
            values, vectors = np.linalg.eigh(ham_proj.toarray())

        time_milestones.append(time.perf_counter())

        post_function() if post_function else None

        eresult = ExecutionResult(
            job_id=job.job_id(),
            raw_result=run_result,
            result_type=ResultType.EIGEN,
            measurement_value=0,  # Ground-state eigenvalue
            fidelity=0,
            metadata={
                "eigenvalues": _complex_array_to_dict(values),
                "eigenvectors": _complex_array_to_dict(vectors),
            },
        )

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            results=[eresult],
            mitigated_value=eresult.measurement_value,
            raw_value=None,   # IBM doesn't easily expose unmitigated in same call
            std_error=0,
            num_circuits_executed=int(problem.config.shots),
            total_shots=int(problem.config.shots),
            metadata={
                "technique": "sqd",
                "provider": "ibm",
                "num_samples": int(problem.config.shots),
                "time_milestones": time_milestones,
            },
        )
