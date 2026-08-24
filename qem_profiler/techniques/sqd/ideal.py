"""
The ceiling for SQD: the same ansatz, sampled without any noise at all.

This arm runs the instance's circuit on a noiseless statevector simulator and
pushes the shots through the identical postselection, solver and metric code a
hardware run takes. Whatever it returns is what SQD achieves from a device that
contributed *everything* the prepared state has to give.

It is the counterpart to :mod:`qem_profiler.techniques.sqd.uniform`, and the two
only mean something together. The uniform control is the floor - what a sampler
carrying no information about the Hamiltonian achieves. This is the roof - what
the ansatz itself is worth, before a device touches it. A hardware arm sitting on
the floor is ambiguous on its own: it is equally consistent with "SQD's sampling
premise does not hold for this instance" and with "this circuit is too deep for
this device to transmit anything". Those are very different findings, and only
the ideal arm separates them, because it holds the instance, the budget, the
postselection and the solver fixed and removes exactly one thing.

On the 19 Aug ``ibm_fez`` sweep that separation was the missing measurement.
Survival sat at 0.06032 against a 0.06056 mixed-state baseline, the surviving
samples passed a direct 252-bin uniformity test, and the alpha string carrying
86% of the ground state was collected at the rate uniform sampling predicts. All
of that is consistent with the null - and also with a circuit whose expected
success probability was 8.7e-4, where roughly one shot in a thousand is
error-free. There was no arm in the design that could tell the two apart.

The prediction this arm exists to test is sharp. ``h10_local_r0.95_n20`` puts
96.9% of its weight on a single determinant (``state.max_amplitude`` 0.9847 in
the sidecar) and has support on 89 of 63,504, so a noiseless run should return
100% survival, collect the dominant determinant in essentially every shot, and
converge to the ansatz energy within a few hundred shots. Uniform sampling
reaches that determinant with probability 1/63,504 per draw. If the ideal arm
does *not* show that contrast, the finding is about instance generation rather
than about the device, and no amount of hardware time would have revealed it.

**This costs no QPU time and is not a simulation of the device.** There is no
noise model, no coupling map, no routing and no layout - the circuit is
transpiled only into a basis the simulator supports, at optimization level 0, so
nothing between the QASM artifact and the sampled bitstrings can degrade the
state. That is the point: the arm measures the instance, not a backend.
"""

from __future__ import annotations

import logging
import time

from typing import Callable

import numpy as np

from qiskit import ClassicalRegister, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler

from qem_profiler.backends.base import ExecutionResult
from qem_profiler.techniques.base import QEMTechniqueBase, MitigatedResult
from qem_profiler.techniques.sqd.ibm import (
    _complex_array_to_dict,
    postselect_and_solve,
)
from qem_profiler.utils.config import ResultType
from qem_profiler.workloads.base import GeneratedProblem


logger = logging.getLogger(__name__)

# Beyond this the statevector stops fitting in memory: 2^n complex128 amplitudes
# is 4 GB at 28 qubits and 64 GB at 32. Raised as an error rather than left to
# the allocator so a sweep that includes an oversized instance says so before it
# starts spending time on the arms that would have worked.
MAX_STATEVECTOR_QUBITS = 30


class SQD_Ideal(QEMTechniqueBase):
    """SQD driven by noiseless samples of the instance's own ansatz.

    Emits the same metadata schema as :class:`~...sqd.ibm.SQD_IBM` and
    :class:`~...sqd.uniform.SQD_Uniform`, so all three arms land in one summary
    table without special-casing. The device-describing fields are null rather
    than absent - there was no job, no layout and no calibration, and a reader
    should see that rather than infer it from a missing key.

    ``seed`` comes from the problem's ``extra_params["ideal_seed"]`` and is
    recorded in the metadata, so the ceiling is reproducible run to run in the
    same way the floor is.
    """

    def run(
        self,
        problem: GeneratedProblem,
        pre_function: Callable | None = None,
        post_function: Callable | None = None,
    ) -> MitigatedResult:

        params = problem.extra_params
        num_qubits = problem.circuit.num_qubits
        shots = int(problem.config.shots)

        if num_qubits > MAX_STATEVECTOR_QUBITS:
            raise ValueError(
                f"The ideal arm simulates a statevector and so is capped at "
                f"{MAX_STATEVECTOR_QUBITS} qubits; this instance has "
                f"{num_qubits}. Run the sweep without 'ideal' in --layouts, or "
                "pick a smaller instance."
            )

        seed = params.get("ideal_seed")

        # Same milestone shape as the other two arms - four stamps, sampling
        # then solving - so `execution_time_milestones` in the result JSON is
        # populated identically and the caller needs no branch.
        time_milestones = [time.perf_counter()]

        simulator = AerSimulator(method="statevector")

        # Optimization level 0, and against the *simulator*, not a device. The
        # simulator has no coupling map, so there is no routing and no layout;
        # this only rewrites gates the statevector backend cannot apply
        # directly. Anything more would let the transpiler make choices that
        # differ from instance to instance, which is exactly the variation this
        # arm is supposed to hold fixed.
        isa_circuit = transpile(problem.circuit.copy(), simulator,
                                optimization_level=0)

        # Measured the same way the hardware path measures: logical qubit i into
        # creg[i], read back MSB-first by `to_bool_array()`. `postselect_and_solve`
        # slices alpha and beta halves out of that positionally, so a different
        # convention here would silently swap the two spins and postselect
        # against the wrong occupations.
        creg = ClassicalRegister(num_qubits, "meas")
        isa_circuit.add_register(creg)
        for logical_index in range(num_qubits):
            isa_circuit.measure(logical_index, creg[logical_index])

        sampler = AerSampler(seed=seed)
        run_result = sampler.run([isa_circuit], shots=shots).result()[0]
        bitstring_matrix = run_result.data.meas.to_bool_array()

        time_milestones.append(time.perf_counter())

        pre_function() if pre_function else None

        time_milestones.append(time.perf_counter())

        solved = postselect_and_solve(bitstring_matrix, params)

        time_milestones.append(time.perf_counter())

        post_function() if post_function else None

        total_energy = solved["total_energy"]
        sci_state_summary = solved["sci_state_summary"]

        logger.info(
            "ideal reference (seed=%s): %d/%d shots survived (%.4f%%), "
            "subspace %d, energy %.6f",
            seed, solved["postselection"]["kept"], shots,
            100 * solved["postselection"]["survival_fraction"],
            solved["subspace_dimension"], total_energy,
        )

        eresult = ExecutionResult(
            job_id=None,
            raw_result=None,
            result_type=ResultType.EIGEN,
            measurement_value=total_energy,
            fidelity=1.0,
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
                # No device, so no layout to report - and, unlike the hardware
                # arms, no ESP either: a noiseless run succeeds with probability
                # 1 by construction. Null rather than omitted, because the
                # summary writer reads these keys on every arm.
                "layout": {
                    "requested": None,
                    "final": None,
                    "transpiled_against": "aer_statevector",
                    "scored_against": None,
                    "metrics": None,
                    "operation_counts": {str(k): int(v) for k, v
                                         in isa_circuit.count_ops().items()},
                    "depth": isa_circuit.depth(),
                },
                # What makes this arm what it is, recorded with the results it
                # produced rather than only in the run config.
                "ideal_reference": {
                    "seed": seed,
                    "method": "statevector",
                    "noise_model": None,
                    "distribution": (
                        "exact Born-rule sampling of the instance's ansatz"
                    ),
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
            # A circuit was executed, but not on a device. Counted as zero for
            # the same reason the uniform control is: a sweep's total quantum
            # cost should stay honest when the reference arms are included.
            num_circuits_executed=0,
            total_shots=shots,
            metadata={
                "technique": "sqd",
                "provider": "ideal_reference",
                "num_samples": shots,
                "time_milestones": time_milestones,
            },
        )
