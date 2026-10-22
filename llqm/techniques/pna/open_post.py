"""
Post-QPU-execution-heavy Propagated Noise Absorption (PNA).

PNA computes a noise-mitigating observable ``O~`` by propagating the inverse of a
sparse Pauli-Lindblad noise model through the circuit, and estimates ``<O~>`` on
the noisy hardware to recover the noise-free ``<O>``. Where that estimation sits
relative to the classical propagation is a free choice, and the two orderings
have very different resource profiles (arXiv:2606.20441):

  - Pre-QPU heavy (``pna/open.py``): propagate first, then hand ``O~`` to the
    Estimator. The quantum job cannot be submitted until the propagation has
    finished, and the job's cost grows with the number of terms kept, because the
    Estimator needs one measurement basis per qubit-wise-commuting group of
    ``O~``. Classical work sits on the critical path ahead of the QPU.

  - Post-QPU heavy (this module): execute first. The measurement bases are fixed
    by the *original* observable, so the quantum job is identical to the
    unmitigated run and can be submitted (or queued, or shared with the noise
    learner) before any propagation has happened. The raw per-shot bitstrings are
    kept, and only afterwards is the antinoise propagated, ``O~`` built, and its
    terms contracted against the already-collected data. All the classical work
    sits behind the QPU, and re-running it with different truncation settings
    costs no extra quantum time.

This is what the paper's 56-qubit hardware demonstration did: it read every qubit
out in the computational basis and used the noise model "in postprocessing",
measuring only the Paulis already present in ``O`` but with the coefficients that
PNA's propagation gave them.

The trade is coverage. A term of ``O~`` can only be estimated from data that was
measured in a basis compatible with it, so terms outside the measured bases are
dropped, and the dropped 1-norm is this variant's source of truncation bias. It
is reported in the result metadata, and ``measurement_plan="randomized"`` adds
random Pauli bases when the leading terms of ``O~`` are expected to stray outside
the observable's own bases.

One provider backend:
  - Open: Uses qiskit-addon-pna with the shared Pauli-Lindblad noise model
"""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any

import numpy as np
from qiskit.circuit import ClassicalRegister, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_addon_pna import generate_noise_mitigating_observable

from qem_profiler.src.utils.helpers import fidelity_calculation
from qem_profiler.src.workloads.base import GeneratedProblem
from qem_profiler.src.techniques.base import (
    QEMTechniqueBase,
    MitigatedResult,
    TwirlingTechniqueBase,
)
from qem_profiler.src.utils.noise import (
    PauliLindbladNoiseModel,
    build_pauli_lindblad_model,
)
from qem_profiler.src.techniques.pna.common import (
    check_sampling_overhead,
    sanitize_mitigating_observable,
)
from qem_profiler.src.backends.ibm import IBMBackendProvider
from qem_profiler.src.utils.config import QEMProvider, QEMTechnique, PNAPostConfig

logger = logging.getLogger(__name__)

# Per-qubit Pauli encoding, ``code = 2 * x + z`` over Qiskit's symplectic arrays.
_I, _Z, _X, _Y = 0, 1, 2, 3

# Terms processed at once when turning shot data into expectation values. Bounds
# the (shots x terms) parity array rather than the term count itself.
_TERM_CHUNK = 512


@dataclasses.dataclass
class _MeasurementBasis:
    """One measured Pauli basis, as a full-width per-qubit code array.

    A read-out qubit that no term of the observable acts on is measured in ``Z``
    rather than skipped, which costs nothing and lets every Z-type term that the
    propagation produces be estimated from the same shots. Qubits outside the
    readout carry ``_I``, so a term touching one of them is reported as not
    covered instead of being silently mis-estimated.
    """

    codes: np.ndarray
    origin: str

    @property
    def key(self) -> tuple[int, ...]:
        return tuple(int(c) for c in self.codes)

    def covers(self, term_codes: np.ndarray) -> np.ndarray:
        """Mask of the terms in ``term_codes`` this basis can estimate.

        A term is covered when it acts trivially on every qubit where it
        disagrees with the basis, which is exactly qubit-wise commutation with
        the basis Pauli, and rules out terms reaching outside the readout.
        """
        return np.all((term_codes == _I) | (term_codes == self.codes[None, :]), axis=1)

    def summary(self) -> dict:
        counts = np.bincount(self.codes, minlength=4)
        return {
            "origin": self.origin,
            "num_x": int(counts[_X]),
            "num_y": int(counts[_Y]),
            "num_z": int(counts[_Z]),
        }


def _pauli_codes(observable: SparsePauliOp) -> np.ndarray:
    """``(num_terms, num_qubits)`` array of per-qubit Pauli codes."""
    paulis = observable.paulis
    return 2 * paulis.x.astype(np.int8) + paulis.z.astype(np.int8)


class PNA_Open_Post(QEMTechniqueBase):
    """Post-QPU-heavy PNA via qiskit-addon-pna (works with local backends / simulators).

    Requires a Pauli-Lindblad noise model of the circuit's layers.

    NOTE: qiskit-addon-pna spawns worker processes, so the calling script
    must run this inside an ``if __name__ == "__main__":`` guard.
    """

    def run(
        self,
        problem: GeneratedProblem,
    ) -> MitigatedResult:

        # Required Mitigation
        assert(self.config.technique == QEMTechnique.PNA)
        assert(self.config.provider == QEMProvider.Qiskit.PNA_POST)
        assert(self.config.technique in self.backend_info.supported_qem_techniques)
        assert(self.config.provider in self.backend_info.supported_qem_techniques[self.config.technique])
        assert isinstance(self.config.technique_config, PNAPostConfig)

        time_milestones = {}

        pna_cfg = self.config.technique_config
        rem_cfg = self.config.rem_config
        twirl_cfg = self.config.twirling_config

        if rem_cfg.enabled:
            # TREX and the other REM backends here sit inside the Estimator, which
            # this variant does not use: it needs the raw shots, not a mitigated
            # expectation value. Readout mitigation would have to be applied to the
            # bitstrings instead, which is not implemented.
            logger.warning("REM is not supported on the post-QPU PNA path; ignoring it.")

        # qiskit-addon-pna only accepts real coefficients, and the shot data is
        # contracted against real ones too. Check before any quantum time is spent
        # rather than after the job has already run.
        if not np.allclose(np.asarray(problem.observable.coeffs).imag, 0.0):
            raise ValueError("PNA needs an observable with real coefficients.")

        time_milestones["start_transpilation"] = time.perf_counter()
        # -- Get transpiled circuit --
        transpiled_problem = IBMBackendProvider.transpiler(self.backend_info, problem)
        observable = transpiled_problem.observable
        time_milestones["end_transpilation"] = time.perf_counter()

        time_milestones["start_twirling"] = time.perf_counter()
        # -- Pauli twirl the executed circuit --
        # Twirling comes first because it fixes the circuits that are actually
        # executed, and the noise model has to describe those.
        twirled = TwirlingTechniqueBase.call_method(
            self.backend_info, twirl_cfg, transpiled_problem.circuit
        )
        circuits = twirled.circuits
        time_milestones["end_twirling"] = time.perf_counter()

        time_milestones["start_measurement_plan"] = time.perf_counter()
        # -- Fix the measurement bases from the *original* observable --
        # Nothing here depends on the propagation, which is the whole point: the
        # quantum job is decided before any classical work has been done.
        measured_qubits = self._measured_qubits(
            transpiled_problem.circuit, observable, pna_cfg
        )
        bases = self._build_bases(observable, measured_qubits, pna_cfg)
        measured_circuits = [
            self._measured_circuit(circuit, basis, measured_qubits)
            for circuit in circuits
            for basis in bases
        ]
        time_milestones["end_measurement_plan"] = time.perf_counter()

        shots_per_circuit = (
            pna_cfg.shots_per_basis
            if pna_cfg.shots_per_basis is not None
            else max(1, transpiled_problem.config.shots // len(circuits))
        )

        logger.info(
            f"Measuring {len(bases)} basis/bases over {len(circuits)} randomization(s) "
            f"at {shots_per_circuit} shots each ({len(measured_circuits)} circuits, "
            f"{len(measured_circuits) * shots_per_circuit} shots total)"
        )

        time_milestones["start_executions"] = time.perf_counter()
        # -- Execute before anything is propagated --
        execution = IBMBackendProvider.execute_sampler(
            self.backend_info,
            measured_circuits,
            shots=shots_per_circuit,
            ideal_bitstring=transpiled_problem.ideal_bitstring,
        )
        # shots[r][g] holds the per-shot outcomes of randomization r in basis g
        shots = self._collect_shots(execution.raw_result, len(circuits), len(bases))
        time_milestones["end_executions"] = time.perf_counter()

        time_milestones["start_raw_contraction"] = time.perf_counter()
        # -- Unmitigated value, from the very same shots --
        # It costs no extra quantum time here, and it is the paired comparison for
        # the mitigated value because both read the same randomizations.
        raw_value, _, raw_coverage = self._estimate(
            observable, bases, measured_qubits, shots
        )
        time_milestones["end_raw_contraction"] = time.perf_counter()

        time_milestones["start_noise_model"] = time.perf_counter()
        # -- Everything below this line happens after the QPU is done with --
        model = self._build_noise_model(transpiled_problem.circuit, pna_cfg)
        noise_model_summary = model.summary()
        # The inverse of this model scales the observable by exp(2*sum|lambda|),
        # which is unrepresentable past sum|lambda| ~ 354.
        overhead = check_sampling_overhead(model)
        time_milestones["end_noise_model"] = time.perf_counter()

        time_milestones["start_propagation"] = time.perf_counter()
        # -- Absorb the inverse noise into the observable --
        mitigating_observable = self._generate_mitigating_observable(
            model.to_noisy_circuit(), observable, pna_cfg
        )
        measured_observable, truncated_one_norm = self._truncate_observable(
            mitigating_observable, pna_cfg.num_terms_to_measure
        )
        time_milestones["end_propagation"] = time.perf_counter()

        time_milestones["start_contraction"] = time.perf_counter()
        # -- Contract the mitigating observable against the collected shots --
        mitigated_value, mitigated_variance, coverage = self._estimate(
            measured_observable, bases, measured_qubits, shots
        )
        time_milestones["end_contraction"] = time.perf_counter()

        uncovered_fraction = coverage["uncovered_one_norm_fraction"]
        if uncovered_fraction > pna_cfg.coverage_warning_threshold:
            logger.warning(
                f"{uncovered_fraction:.1%} of the mitigating observable's 1-norm falls "
                f"outside the {len(bases)} measured basis/bases and was dropped; this is "
                f"the truncation bias of the post-QPU variant. Raise num_random_bases or "
                f"switch to the pre-QPU variant if that is too much."
            )

        logger.info(f"Mitigating observable has {len(mitigating_observable)} terms, "
                    f"{coverage['num_covered_terms']} of {len(measured_observable)} estimable "
                    f"from the measured bases ({1 - uncovered_fraction:.1%} of the 1-norm)")
        logger.info(f"Unmitigated value: {raw_value}")
        logger.info(f"Mitigated value: {mitigated_value}")

        std_error = float(np.sqrt(mitigated_variance))

        # Calculate fidelity value compared to the ideal value
        result_fidelity = fidelity_calculation(
            transpiled_problem.ideal_measurement_value,
            mitigated_value
        )

        # The mitigated and the unmitigated value come out of one job, so unlike the
        # pre-QPU variant there is no second pass to charge for.
        execution.measurement_value = mitigated_value
        execution.fidelity = result_fidelity

        return MitigatedResult(
            technique_provider=self.config.provider,
            config=self.config,
            rem_technique=None,
            rem_config=rem_cfg,
            results=[execution],
            mitigated_value=mitigated_value,
            raw_value=raw_value,
            std_error=std_error,
            mitigated_fidelity=result_fidelity,
            num_circuits_executed=len(measured_circuits),
            total_shots=len(measured_circuits) * shots_per_circuit,
            metadata={
                "technique": "pna",
                "provider": "open_post",
                "execution_order": "post_qpu",
                "noise_model": "pauli_lindblad",
                "noise_model_source": noise_model_summary["source"],
                "noise_model_summary": noise_model_summary,
                "sampling_overhead": overhead,
                "num_boxed_layers": (
                    sum(1 for i in twirled.boxed_circuit.data if i.name == "box")
                    if twirled.boxed_circuit is not None else None
                ),
                "observable_terms": len(observable),
                "mitigating_observable_terms": len(mitigating_observable),
                "measured_terms": len(measured_observable),
                "measured_one_norm": float(np.abs(measured_observable.coeffs).sum()),
                "truncated_one_norm": truncated_one_norm,
                "num_terms_to_measure": pna_cfg.num_terms_to_measure,
                # The measurement plan, which is what makes this variant's quantum
                # cost independent of how large the mitigating observable turns out
                "measurement_plan": pna_cfg.measurement_plan,
                "measured_qubits": pna_cfg.measured_qubits,
                "num_measured_qubits": len(measured_qubits),
                "num_measurement_bases": len(bases),
                "measurement_bases": [basis.summary() for basis in bases],
                # Coverage of the mitigating observable by that plan: what could be
                # estimated from the collected shots and what had to be dropped
                "coverage": coverage,
                "raw_coverage": raw_coverage,
                "num_randomizations": len(circuits),
                "shots_per_basis": shots_per_circuit,
                "shots_per_randomization": shots_per_circuit * len(bases),
                "twirling": twirled.metadata,
                "time_milestones": time_milestones,
                "rem": False,
            },
        )

    # -- Measurement plan (before execution, independent of the propagation) --

    @staticmethod
    def _measured_qubits(
        circuit: QuantumCircuit,
        observable: SparsePauliOp,
        pna_cfg: PNAPostConfig,
    ) -> np.ndarray:
        """
        Choose the qubits every basis reads out.

        A transpiled circuit is as wide as the device, and most of those qubits are
        idle: they hold no propagated weight, and reading them out would only make
        a simulator materialise the full-width state instead of truncating the idle
        wires away. The observable's own support is always included, since without
        it not even the unmitigated value could be recovered.

        Args:
            circuit: The transpiled circuit that will be executed
            observable: Observable laid out on that circuit
            pna_cfg: PNA parameters, whose ``measured_qubits`` picks the policy

        Returns:
            The sorted qubit indices to read out.
        """
        support = np.flatnonzero(np.any(_pauli_codes(observable) != _I, axis=0))

        match pna_cfg.measured_qubits:
            case "observable":
                qubits = support
            case "all":
                qubits = np.arange(circuit.num_qubits)
            case "active":
                active = {
                    circuit.find_bit(qubit).index
                    for instruction in circuit.data
                    if instruction.operation.name not in ("barrier", "delay")
                    for qubit in instruction.qubits
                }
                qubits = np.union1d(np.array(sorted(active), dtype=int), support)
            case _:
                raise ValueError(
                    f"Unknown measured_qubits={pna_cfg.measured_qubits!r}; "
                    "expected 'active', 'all' or 'observable'."
                )

        return np.asarray(qubits, dtype=int)

    def _build_bases(
        self,
        observable: SparsePauliOp,
        measured_qubits: np.ndarray,
        pna_cfg: PNAPostConfig,
    ) -> list[_MeasurementBasis]:
        """
        Choose the Pauli bases to read out, knowing only the original observable.

        One basis per qubit-wise-commuting group of ``observable`` measures the
        unmitigated value exactly, and is the minimum an unmitigated run would have
        cost anyway. Read-out qubits that the group leaves idle are filled with
        ``Z``, which is free and widens the set of propagated terms the same shots
        can estimate.

        Args:
            observable: Observable laid out on the transpiled circuit
            measured_qubits: Qubits that are read out
            pna_cfg: PNA parameters, whose ``measurement_plan`` shapes the set

        Returns:
            The deduplicated bases, observable-derived ones first.
        """
        num_qubits = observable.num_qubits
        bases: list[_MeasurementBasis] = []
        seen: set[tuple[int, ...]] = set()

        def add(measured_codes: np.ndarray, origin: str) -> None:
            # Unmeasured qubits stay at _I so that covers() rejects any term
            # reaching outside the readout.
            codes = np.full(num_qubits, _I, dtype=np.int8)
            codes[measured_qubits] = measured_codes
            basis = _MeasurementBasis(codes=codes, origin=origin)
            if basis.key not in seen:
                seen.add(basis.key)
                bases.append(basis)

        for group in observable.group_commuting(qubit_wise=True):
            # Within a qubit-wise-commuting group every non-identity entry on a
            # given qubit is the same Pauli, so the max over terms picks it out,
            # and the remaining identities become Z.
            codes = _pauli_codes(group).max(axis=0)[measured_qubits]
            codes[codes == _I] = _Z
            add(codes, "observable")

        if pna_cfg.measurement_plan == "randomized":
            rng = np.random.default_rng(pna_cfg.basis_seed)
            for _ in range(pna_cfg.num_random_bases):
                add(rng.choice([_Z, _X, _Y], size=len(measured_qubits)).astype(np.int8), "random")
        elif pna_cfg.measurement_plan != "observable":
            raise ValueError(
                f"Unknown measurement_plan={pna_cfg.measurement_plan!r}; "
                "expected 'observable' or 'randomized'."
            )

        return bases

    def _measured_circuit(
        self,
        circuit: QuantumCircuit,
        basis: _MeasurementBasis,
        measured_qubits: np.ndarray,
    ) -> QuantumCircuit:
        """
        Append the basis rotation and the readout to a transpiled circuit.

        Clbit ``i`` is written by ``measured_qubits[i]``, and the rotation is
        re-translated to the backend's native gates under a trivial layout so that
        association survives; a non-identity layout would silently permute the bits
        the post-processing reads, so it is rejected rather than compensated.

        Args:
            circuit: Transpiled (and possibly twirled) circuit, without measurements
            basis: Full-width per-qubit Pauli basis to read out in
            measured_qubits: Qubits that are read out, in clbit order

        Returns:
            The ISA circuit to execute.
        """
        measured = circuit.copy()
        measured.add_register(ClassicalRegister(len(measured_qubits), "pna_meas"))
        measured.barrier(measured_qubits.tolist())
        for qubit in measured_qubits:
            code = basis.codes[qubit]
            if code == _X:
                measured.h(int(qubit))
            elif code == _Y:
                # Measuring Y is measuring Z after S-dagger then H
                measured.sdg(int(qubit))
                measured.h(int(qubit))
        measured.measure(measured_qubits.tolist(), range(len(measured_qubits)))

        return self._to_isa(measured)

    def _to_isa(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Translate the added rotations to the backend's gates, keeping qubit order."""
        pass_manager = generate_preset_pass_manager(
            backend=self.backend_info.backend,
            optimization_level=self.backend_info.config.optimization_level,
            initial_layout=list(range(circuit.num_qubits)),
        )
        isa = pass_manager.run(circuit)

        layout = isa.layout
        if layout is not None:
            final = layout.final_index_layout()
            if list(final) != list(range(circuit.num_qubits)):
                raise RuntimeError(
                    "Transpiling the measured circuit permuted its qubits, so the "
                    "clbits no longer read the qubits they were assigned. The "
                    "post-QPU PNA post-processing relies on that mapping."
                )
        return isa

    # -- Post-processing (after execution) --

    @staticmethod
    def _collect_shots(
        primitive_result: Any,
        num_randomizations: int,
        num_bases: int,
    ) -> list[list[np.ndarray]]:
        """
        Unpack the job into per-shot bit arrays, indexed ``[randomization][basis]``.

        Each entry is a ``(shots, num_measured_qubits)`` boolean array whose column
        ``i`` holds the outcome of the ``i``-th read-out qubit.

        Args:
            primitive_result: The sampler's result, one pub per executed circuit
            num_randomizations: Twirls the circuits were drawn from
            num_bases: Measurement bases per twirl

        Returns:
            The shot data, in the order the circuits were submitted.
        """
        expected = num_randomizations * num_bases
        if len(primitive_result) != expected:
            raise ValueError(
                f"Sampler returned {len(primitive_result)} results for {expected} circuits."
            )

        shots: list[list[np.ndarray]] = []
        for randomization in range(num_randomizations):
            per_basis = []
            for basis in range(num_bases):
                data = primitive_result[randomization * num_bases + basis].data
                bit_array = data[next(iter(data.keys()))]
                # order="little" puts clbit 0, and so qubit 0, at column 0
                per_basis.append(bit_array.to_bool_array(order="little"))
            shots.append(per_basis)
        return shots

    def _assign_terms(
        self,
        observable: SparsePauliOp,
        bases: list[_MeasurementBasis],
    ) -> tuple[np.ndarray, dict]:
        """
        Decide which measured basis estimates each term, and report what is lost.

        A term may be covered by several bases and is estimated from only one of
        them, so the terms are handed out in descending coefficient magnitude to
        whichever covering basis is carrying the least 1-norm so far. That keeps a
        single basis from absorbing every Z-type term (which the Z-filled idle
        qubits make very common) while the other bases sit unused, and since the
        bases are measured independently it is their variances that add.

        Args:
            observable: Observable whose terms are being placed
            bases: The measured bases

        Returns:
            ``(assignment, coverage)`` where ``assignment[k]`` is the basis index
            for term ``k`` or ``-1`` when no basis covers it, and ``coverage``
            summarises the 1-norm that survived.
        """
        codes = _pauli_codes(observable)
        coeffs = np.abs(np.asarray(observable.coeffs).real)
        covers = np.array([basis.covers(codes) for basis in bases])  # (bases, terms)

        assignment = np.full(len(observable), -1, dtype=int)
        load = np.zeros(len(bases))
        for term in np.argsort(coeffs)[::-1]:
            candidates = np.flatnonzero(covers[:, term])
            if candidates.size == 0:
                continue
            chosen = int(candidates[np.argmin(load[candidates])])
            assignment[term] = chosen
            load[chosen] += coeffs[term]

        covered = assignment >= 0
        total_one_norm = float(coeffs.sum())
        covered_one_norm = float(coeffs[covered].sum())
        coverage = {
            "num_terms": len(observable),
            "num_covered_terms": int(covered.sum()),
            "one_norm": total_one_norm,
            "covered_one_norm": covered_one_norm,
            "uncovered_one_norm": total_one_norm - covered_one_norm,
            "uncovered_one_norm_fraction": (
                1.0 - covered_one_norm / total_one_norm if total_one_norm > 0.0 else 0.0
            ),
            "one_norm_per_basis": [float(value) for value in load],
        }
        return assignment, coverage

    def _estimate(
        self,
        observable: SparsePauliOp,
        bases: list[_MeasurementBasis],
        measured_qubits: np.ndarray,
        shots: list[list[np.ndarray]],
    ) -> tuple[float, float, dict]:
        """
        Estimate an observable from shot data that was collected without knowing it.

        Every term is diagonal in the basis it was assigned to, so its value on a
        shot is the parity of the measured bits over its support. Summing the terms
        of one basis shot by shot keeps their correlations, the bases are separate
        circuits and so independent, and the randomizations are averaged.

        Args:
            observable: Observable to estimate (the original one, or the propagated one)
            bases: The measured bases
            measured_qubits: Qubits that were read out, in clbit order
            shots: Per-shot outcomes, indexed ``[randomization][basis]``

        Returns:
            ``(value, variance_of_the_mean, coverage)``.
        """
        assignment, coverage = self._assign_terms(observable, bases)
        # A covered term has no support outside the readout, so restricting the
        # codes to the measured qubits loses nothing and lines them up with the
        # columns of the shot data.
        codes = _pauli_codes(observable)[:, measured_qubits]
        coeffs = np.asarray(observable.coeffs).real

        per_randomization = []
        variance = 0.0
        for randomization in shots:
            total = 0.0
            for index in range(len(bases)):
                terms = np.flatnonzero(assignment == index)
                if terms.size == 0:
                    continue
                values = self._per_shot_values(
                    randomization[index], codes[terms], coeffs[terms]
                )
                total += float(values.mean())
                if values.size > 1:
                    # Variance of this basis's contribution to the mean; the bases
                    # are separate circuits, so their variances simply add.
                    variance += float(values.var(ddof=1)) / values.size
            per_randomization.append(total)

        # Averaging over randomizations divides the summed shot noise by R, exactly
        # as the pre-QPU variant's standard error over twirls does.
        value = float(np.mean(per_randomization))
        variance /= len(per_randomization) ** 2
        return value, variance, coverage

    @staticmethod
    def _per_shot_values(
        bits: np.ndarray,
        codes: np.ndarray,
        coeffs: np.ndarray,
    ) -> np.ndarray:
        """
        Value of ``sum_k coeffs[k] * P_k`` on each shot of one measured basis.

        Args:
            bits: ``(shots, num_measured_qubits)`` boolean outcomes in that basis
            codes: ``(terms, num_measured_qubits)`` Pauli codes of the assigned terms
            coeffs: Coefficient of each assigned term

        Returns:
            One value per shot.
        """
        outcomes = bits.astype(np.int16)
        values = np.zeros(bits.shape[0])
        for start in range(0, codes.shape[0], _TERM_CHUNK):
            support = (codes[start:start + _TERM_CHUNK] != _I).astype(np.int16)
            # (shots, chunk) parities; +1 for even, -1 for odd
            eigenvalues = 1 - 2 * ((outcomes @ support.T) & 1)
            values += eigenvalues @ coeffs[start:start + _TERM_CHUNK]
        return values

    # -- Classical propagation (identical to the pre-QPU variant, run afterwards) --

    def _build_noise_model(
        self,
        circuit: QuantumCircuit,
        pna_cfg: PNAPostConfig,
    ) -> PauliLindbladNoiseModel:
        """
        Build the sparse Pauli-Lindblad model whose inverse is absorbed into the
        observable.

        Args:
            circuit: Circuit transpiled to the backend's native gates
            pna_cfg: PNA parameters, whose ``noise_model_source`` picks the rates

        Returns:
            The noise model, ready for :meth:`to_noisy_circuit`.
        """
        return build_pauli_lindblad_model(
            self.backend_info,
            circuit,
            source=pna_cfg.noise_model_source,
        )

    def _generate_mitigating_observable(
        self,
        noisy_circuit: QuantumCircuit,
        observable: SparsePauliOp,
        pna_cfg: PNAPostConfig,
    ) -> SparsePauliOp:
        """
        Propagate the inverse of the noise model into the observable.

        Args:
            noisy_circuit: Circuit with PauliLindbladError instructions after each layer
            observable: Observable laid out on the transpiled circuit
            pna_cfg: PNA parameters passed to qiskit-addon-pna

        Returns:
            The noise-mitigating observable
        """
        # qiskit-addon-pna only accepts real coefficients
        coeffs = np.asarray(observable.coeffs)
        if not np.allclose(coeffs.imag, 0.0):
            raise ValueError("PNA needs an observable with real coefficients.")
        observable = SparsePauliOp(observable.paulis, coeffs.real)

        max_obs_terms = pna_cfg.max_obs_terms
        if max_obs_terms < len(observable):
            logger.warning(f"max_obs_terms={max_obs_terms} is smaller than the observable "
                           f"({len(observable)} terms), raising it.")
            max_obs_terms = len(observable)

        mitigating_observable = generate_noise_mitigating_observable(
            noisy_circuit,
            observable,
            max_err_terms=pna_cfg.max_err_terms,
            max_obs_terms=max_obs_terms,
            search_step=pna_cfg.search_step,
            num_processes=pna_cfg.num_processes,
            print_progress=pna_cfg.print_progress,
            atol=pna_cfg.atol,
            batch_size=pna_cfg.batch_size,
            mp_start_method=pna_cfg.mp_start_method,
        )

        # The propagation accumulates in a complex array, and a large 1-norm can push
        # its imaginary rounding past the Estimator's absolute 100*eps tolerance.
        return sanitize_mitigating_observable(mitigating_observable)

    def _truncate_observable(
        self,
        observable: SparsePauliOp,
        num_terms: int | None,
    ) -> tuple[SparsePauliOp, float]:
        """
        Keep the largest-magnitude terms of the observable.

        Args:
            observable: Observable to truncate
            num_terms: Number of terms to keep, None keeps all of them

        Returns:
            ``(truncated_observable, truncated_one_norm)`` where the second value
            is the 1-norm of the dropped coefficients.
        """
        if num_terms is None or len(observable) <= num_terms:
            return observable, 0.0

        order = np.argsort(np.abs(observable.coeffs))[::-1]
        kept, dropped = order[:num_terms], order[num_terms:]
        return observable[kept], float(np.abs(observable.coeffs[dropped]).sum())
