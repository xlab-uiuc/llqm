"""
Generate SQD problem instances (circuit + Hamiltonian) as QASM 2.0 + JSON sidecars.

SQD diagonalizes a Hamiltonian inside the subspace spanned by sampled
computational-basis states, so a problem is a *pair*: the state-preparation
circuit and the Hamiltonian it is paired with. A ``.qasm`` file carries only
the circuit, so each one written here is accompanied by a ``.ham.json``
sidecar holding the qubit Hamiltonian and the classical reference energies
that fidelity is measured against.

Which systems get generated is *not* hardcoded here: the suite is read from
``experiments/sqd/catalogue.json`` (override with ``--catalogue``), so adding
a molecule needs no code change. Each entry gives a geometry - either a
literal PySCF ``atom`` string or a ``chain``/``ring`` builder - plus optional
basis, charge, spin and active space, and may declare a ``sweep`` that expands
one entry into an instance per parameter value. ``--atom`` and friends define
a single system on the command line without touching the file at all. The
schema is documented in ``experiments/sqd/README.md``.

The shipped catalogue follows Kanno et al., "Quantum-selected configuration
interaction", Phys. Rev. Research 8, 023268 (2026), and spans 6-12 qubits:
H4 chain and square, H3+, OH, LiH, BeH2, H2O, H6, N2 and O2.

The state-preparation ansatz is the particle-number-conserving "A-gate"
brickwork of Gard et al., npj Quantum Inf. 6, 10 (2020), initialized in the
Hartree-Fock configuration and variationally optimized against the exact
Hamiltonian. Particle-number conservation matters here: the current
``solve_qubit`` path applies no symmetry postselection, so a
non-conserving ansatz (e.g. plain Ry) would let the solver return an
eigenvalue from a different electron-number sector, which is *below* the
CASCI reference and unusable as a fidelity target.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.optimize import minimize

from pyscf import ao2mo, fci, gto, mcscf, scf

from qiskit_algorithms.gradients import ReverseEstimatorGradient
from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
from qiskit_nature.second_q.mappers import JordanWignerMapper

OUT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "sqd"

ANSATZ_DEPTH = 8  # matches the depth-8 ansatz used in the QSCI experiment

# Optimizer budget. Earlier runs converged in roughly 400 L-BFGS iterations, so
# the budget is better spent on more restarts than on a longer single run.
RESTARTS = 6
MAXITER = 400

# The reference solve is no longer the constraint - it runs in the determinant
# basis via PySCF and never forms a 2^n matrix. What remains exponential is
# `optimize`, which builds a dense 2^n x 2^n Hamiltonian (16*4^n bytes: 268 MB
# at n=12, 4.3 GB at n=14, 69 GB at n=16) and runs a statevector simulation per
# energy evaluation. Generation refuses to start above this rather than dying
# halfway through, or swapping to death. Lifting it further means giving the
# optimizer a sparse or sector-native Hamiltonian.
MAX_QUBITS = 14


# -- Particle-number-conserving ansatz --

def _a_gate(circuit: QuantumCircuit, q0: int, q1: int, theta, phi) -> None:
    """Append a Gard et al. "A gate" - a two-qubit Hamming-weight-preserving
    rotation that mixes |01> and |10> and acts as identity on |00>, |11>."""
    circuit.cx(q1, q0)
    circuit.rz(phi + np.pi, q1)
    circuit.ry(theta + np.pi / 2, q1)
    circuit.cx(q0, q1)
    circuit.ry(-(theta + np.pi / 2), q1)
    circuit.rz(-(phi + np.pi), q1)
    circuit.cx(q1, q0)


def build_ansatz(num_qubits: int, occupied: list[int], depth: int) -> QuantumCircuit:
    """Hartree-Fock reference followed by a brickwork of A gates.

    ``occupied`` lists the qubits set to |1> in the HF configuration; because
    every A gate preserves Hamming weight, every basis state the circuit can
    reach has exactly ``len(occupied)`` electrons.
    """
    qc = QuantumCircuit(num_qubits, name=f"a_brickwork_d{depth}")
    for q in occupied:
        qc.x(q)

    idx = 0
    for layer in range(depth):
        start = layer % 2
        for q in range(start, num_qubits - 1, 2):
            _a_gate(qc, q, q + 1, Parameter(f"t{idx}"), Parameter(f"p{idx}"))
            idx += 1
    return qc


# -- Geometry helpers --
#
# Geometries are plain PySCF strings ("Sym x y z; ..." in Angstrom), so any
# molecule can be written literally. These two just spare the common cases
# from hand-typed coordinates.

def chain(symbol: str, count: int, spacing: float) -> str:
    """``count`` atoms evenly spaced along z, starting at the origin."""
    return "; ".join(f"{symbol} 0 0 {i * spacing:.6f}" for i in range(count))


def ring(symbol: str, count: int, radius: float | None = None,
         edge: float | None = None) -> str:
    """``count`` atoms on a regular polygon in the xy-plane.

    Takes either the circumradius or the ``edge`` length, whichever is the
    natural way to describe the system - give exactly one. The two are related
    by ``radius = edge / (2*sin(pi/count))``, so a square of side ``s`` has
    ``radius = s/sqrt(2)`` and an equilateral triangle ``s/sqrt(3)``.
    """
    if (radius is None) == (edge is None):
        raise ValueError("ring() takes exactly one of 'radius' or 'edge'")
    if radius is None:
        radius = edge / (2 * np.sin(np.pi / count))

    angles = 2 * np.pi * np.arange(count) / count
    return "; ".join(
        f"{symbol} {radius * np.cos(a):.6f} {radius * np.sin(a):.6f} 0"
        for a in angles
    )


# -- Problem construction --

@dataclass
class Spec:
    """One benchmark instance, before any chemistry is run.

    ``active`` is ``(electrons, spatial_orbitals)``; ``electrons`` may be an
    ``(alpha, beta)`` pair, which is how an open-shell active space is pinned
    to a particular Sz (passing a bare int lets PySCF split it, which is only
    unambiguous when ``spin == 0``).

    ``spin`` is PySCF's convention, ``2S = n_alpha - n_beta``, so 0 is a
    singlet, 1 a doublet, 2 a triplet. A non-zero value switches the driver
    from RHF to ROHF, since RHF cannot represent an open shell.
    """
    name: str
    atom: str
    basis: str = "sto3g"
    active: tuple[int | tuple[int, int], int] | None = None
    charge: int = 0
    spin: int = 0
    restarts: int = RESTARTS
    maxiter: int = MAXITER
    extra: dict = field(default_factory=dict)


@dataclass
class ActiveSpace:
    """The PySCF active space a Problem was built from.

    Kept alongside the qubit operator so the reference solve can work in the
    determinant basis instead of rebuilding a 2^n matrix.
    """
    ncas: int                    # active spatial orbitals
    nelecas: tuple[int, int]     # active (alpha, beta) electrons
    h1: np.ndarray               # one-body integrals, active MO basis
    h2: np.ndarray               # two-body integrals, chemist notation (ij|kl)
    ecore: float                 # nuclear repulsion + inactive (frozen-core) energy
    e_scf: float                 # total SCF energy of the whole molecule


@dataclass
class Problem:
    name: str
    hamiltonian: SparsePauliOp   # energy constants folded in as an identity term
    num_qubits: int
    num_electrons: int
    occupied: list[int]
    metadata: dict
    active_space: ActiveSpace


def _build(spec: Spec) -> Problem:
    # RHF doubly-occupies every orbital and so cannot describe an open shell;
    # ROHF is the restricted open-shell equivalent and keeps the spatial
    # orbitals spin-independent, which is what the JW mapping below assumes.
    mol = gto.M(atom=spec.atom, basis=spec.basis, charge=spec.charge,
                spin=spec.spin, unit="Angstrom", verbose=0)
    mf = (scf.RHF(mol) if spec.spin == 0 else scf.ROHF(mol)).run()

    # A spec with no active space is just CASCI over every orbital, so both
    # cases take the same path and the "full space" branch disappears.
    if spec.active is None:
        ncas, nelecas = mol.nao_nr(), mol.nelectron
    else:
        num_elec, ncas = spec.active
        nelecas = tuple(num_elec) if isinstance(num_elec, tuple) else num_elec
    cas = mcscf.CASCI(mf, ncas, nelecas)

    # ``get_h1eff`` folds the inactive orbitals into an effective one-body term
    # and returns their energy together with nuclear repulsion as ``ecore``.
    # Taking the operator and the reference from this one object is what keeps
    # them consistent: a reference computed from a separately-chosen active
    # space could silently describe a different system.
    h1, ecore = cas.get_h1eff()
    h2 = ao2mo.restore(1, cas.get_h2eff(), ncas)
    ecore = float(ecore)

    hamiltonian = JordanWignerMapper().map(
        ElectronicEnergy.from_raw_integrals(h1, h2).second_q_op()
    )
    n = hamiltonian.num_qubits
    # Fold the constant in so the eigenvalues SQD reports are directly
    # comparable to total FCI energies rather than active-space-only ones.
    hamiltonian = (hamiltonian + SparsePauliOp("I" * n, ecore)).simplify()

    num_alpha, num_beta = (int(x) for x in cas.nelecas)
    # Jordan-Wigner ordering: alpha spin-orbitals occupy qubits [0, ncas),
    # beta occupy [ncas, 2*ncas). Verified by <HF|H|HF> reproducing the SCF
    # energy exactly for every catalogue entry.
    occupied = list(range(num_alpha)) + [ncas + i for i in range(num_beta)]

    return Problem(
        name=spec.name,
        hamiltonian=hamiltonian,
        num_qubits=n,
        num_electrons=num_alpha + num_beta,
        occupied=occupied,
        metadata={
            "atom": spec.atom,
            "basis": spec.basis,
            "charge": spec.charge,
            "spin": spec.spin,
            "scf_method": "rhf" if spec.spin == 0 else "rohf",
            "active_space": _active_to_json(spec.active),
            "num_spatial_orbitals": int(ncas),
            "num_alpha": num_alpha,
            "num_beta": num_beta,
            "nuclear_repulsion_energy": float(mol.energy_nuc()),
            # The constant folded into the identity term: nuclear repulsion
            # plus, for an active-space spec, the inactive core energy. Kept
            # so the absolute energy scale is reconstructible from the sidecar.
            "energy_shift": ecore,
            **spec.extra,
        },
        active_space=ActiveSpace(int(ncas), (num_alpha, num_beta), h1, h2,
                                 ecore, float(mf.e_tot)),
    )


def _active_to_json(active) -> list | None:
    """``(electrons, orbitals)`` with electrons possibly an (a, b) pair."""
    if active is None:
        return None
    num_elec, num_orb = active
    return [list(num_elec) if isinstance(num_elec, tuple) else num_elec, num_orb]


def _sector_projector(num_qubits: int, num_electrons: int) -> np.ndarray:
    """Indices of computational basis states with the right electron count."""
    states = np.arange(2 ** num_qubits, dtype=np.uint64)
    popcount = np.zeros_like(states, dtype=np.int64)
    for bit in range(num_qubits):
        popcount += ((states >> np.uint64(bit)) & np.uint64(1)).astype(np.int64)
    return np.flatnonzero(popcount == num_electrons)


def _fci_in_sector(space: ActiveSpace, num_alpha: int, num_beta: int) -> float:
    """Lowest total energy with exactly ``(num_alpha, num_beta)`` electrons."""
    if num_alpha + num_beta == 0:
        return space.ecore
    energy, _ = fci.direct_spin1.kernel(space.h1, space.h2, space.ncas,
                                        (num_alpha, num_beta))
    return float(energy) + space.ecore


def reference_energies(problem: Problem) -> dict:
    """Exact references, solved in the determinant basis by PySCF.

    Every quantity here used to come from a dense 2^n x 2^n matrix, which cost
    16*4^n bytes and an O(8^n) diagonalization - the sole reason instances were
    capped at 14 qubits. PySCF's FCI works in the determinant basis instead,
    where the N-electron sector has dimension C(2*ncas, N) rather than 2^n
    (924 vs 4096 at 12 qubits), and never forms the full matrix.

    ``fci_energy`` is the lowest state of the N-electron sector across *every*
    Sz, computed as a minimum over the (alpha, beta) splits of N. That is
    deliberate rather than the textbook fixed-Sz CASCI number: the A gate
    spanning the alpha/beta boundary under Jordan-Wigner ordering moves an
    electron between spin blocks, so the ansatz conserves N but not Sz, and it
    can reach any of those splits. Taking the minimum keeps the target
    reachable, so a converged VQE can never dip below it. ``casci_energy``
    records the fixed-Sz value alongside; the two coincide for a closed-shell
    singlet and can differ when ``spin != 0``.

    ``global_ground_energy`` is the minimum over *all* electron numbers, not
    just N. SQD is variational inside the sampled subspace, so a solve whose
    samples all sit in the right sector cannot return less than
    ``fci_energy``; a lower value means noise leaked samples into a different
    electron-number sector, and this is the floor such a solve can reach. It
    costs (ncas+1)^2 small FCI solves - seconds at the sizes here, and still
    no 2^n matrix.
    """
    space = problem.active_space
    n_elec = problem.num_electrons
    ncas = space.ncas

    splits = [(a, n_elec - a) for a in range(max(0, n_elec - ncas),
                                             min(n_elec, ncas) + 1)
              if n_elec - a <= ncas]
    e_sector = min(_fci_in_sector(space, a, b) for a, b in splits)

    e_global = min(_fci_in_sector(space, a, b)
                   for a in range(ncas + 1) for b in range(ncas + 1))

    return {
        "fci_energy": e_sector,
        "casci_energy": _fci_in_sector(space, *space.nelecas),
        "global_ground_energy": e_global,
        "hartree_fock_energy": space.e_scf,
        # Dimension of the N-electron sector, C(2*ncas, N) - equivalently the
        # sum of C(ncas, a)*C(ncas, b) over the splits above.
        "sector_dimension": comb(2 * ncas, n_elec),
    }


# Per-process state for the restart workers, populated by `_restart_init`.
# Restarts are independent, so they are farmed out to separate processes; this
# holds the pieces each one needs so they are shipped once per worker rather
# than once per restart.
_RESTART: dict = {}


def _restart_init(ansatz: QuantumCircuit, hamiltonian: SparsePauliOp,
                  idx: np.ndarray, sector: np.ndarray, maxiter: int) -> None:
    _RESTART.update(ansatz=ansatz, hamiltonian=hamiltonian, idx=idx,
                    sector=sector, maxiter=maxiter,
                    params=list(ansatz.parameters),
                    gradient=ReverseEstimatorGradient())


def _restart_run(x0: list[float]) -> tuple[float, list[float]]:
    """One L-BFGS-B descent from ``x0``. Returns (energy, parameters)."""
    ansatz = _RESTART["ansatz"]
    params = _RESTART["params"]
    idx, sector = _RESTART["idx"], _RESTART["sector"]
    hamiltonian, gradient = _RESTART["hamiltonian"], _RESTART["gradient"]
    maxiter = _RESTART["maxiter"]

    def energy(x: np.ndarray) -> float:
        bound = ansatz.assign_parameters(dict(zip(params, x)))
        psi = Statevector(bound).data[idx]
        return float((psi.conj() @ sector @ psi).real)

    # Exact gradients by reverse-mode (adjoint) differentiation of the
    # statevector, rather than the finite differences scipy falls back on.
    #
    # Cost is what matters: a finite-difference gradient needs one energy
    # evaluation per parameter, and the parameter count grows with the qubit
    # count, so it was 57 simulations per step at 8 qubits and 89 at 12.
    # Reverse mode returns every partial from a constant number of passes,
    # measured at 10x faster for a 12-qubit instance.
    #
    # Accuracy matters too. Finite differences have a noise floor around
    # 1e-8, which is *above* the `gtol` below - so the convergence test was
    # partly measuring differencing noise. With exact gradients it means what
    # it says. Verified against central differences to ~1e-10.
    #
    # ReverseEstimatorGradient orders its output by `circuit.parameters`,
    # which is the same order `params` and therefore `x` use.
    def jacobian(x: np.ndarray) -> np.ndarray:
        result = gradient.run([ansatz], [hamiltonian], [list(x)]).result()
        return np.asarray(result.gradients[0], dtype=float)

    # `maxfun` is set explicitly because its default (15000) silently overrode
    # `maxiter`: under finite differences one iteration cost p+1 evaluations,
    # so runs stopped at ~250 of the 400 iterations asked for, reporting
    # "TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT". With an analytic jacobian
    # an iteration costs ~1 evaluation, but the limit is pinned to the
    # iteration budget so the two cannot drift apart again.
    res = minimize(energy, np.asarray(x0), jac=jacobian, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxfun": 10 * maxiter,
                            "ftol": 1e-14, "gtol": 1e-10})
    return float(res.fun), [float(v) for v in res.x]


def optimize(problem: Problem, ansatz: QuantumCircuit, restarts: int = RESTARTS,
             maxiter: int = MAXITER, seed: int = 7,
             workers: int | None = None) -> tuple[np.ndarray, float]:
    """Variationally optimize the ansatz against the exact Hamiltonian.

    Runs on a dense matrix rather than a simulator: at 8-12 qubits this is
    trivially cheap and keeps the generated circuits free of shot noise, which
    is the point - the noise being studied should come from the *backend*, not
    from a poorly converged input state.

    Restarts run in parallel. They are independent and the result is their
    minimum, which is order-independent, so the answer is identical to running
    them in sequence - only faster (46s -> 6.5s per restart on 16 cores).
    """
    # The Hamiltonian is contracted inside the electron-number sector rather
    # than over the full 2^n space. Every A gate preserves Hamming weight, so
    # the ansatz has exactly zero amplitude outside the sector and the two
    # give bitwise-comparable energies (agreement ~1e-16), but the quadratic
    # form shrinks from 2^n to C(n, k) - at 12 qubits, 4096 -> 924, which is
    # most of the per-evaluation cost. `write_problem` re-checks the
    # zero-leakage premise on the final state.
    #
    # Only the sector block is handed to the workers. Letting each build its
    # own 2^n x 2^n matrix would cost 268 MB *per worker* at 12 qubits, and
    # `del` releases the parent's copy before any of them start.
    dense = problem.hamiltonian.to_matrix()
    idx = _sector_projector(problem.num_qubits, problem.num_electrons)
    sector = dense[np.ix_(idx, idx)]
    del dense

    # Starting points are drawn up front, in the order a sequential loop would
    # have drawn them, so a given seed gives the same set however many workers
    # run it. Wide draws over [-pi, pi] rather than near zero: near zero the
    # ansatz sits on the Hartree-Fock determinant, which is a stationary point
    # with one-dimensional support, leaving SQD a one-state subspace and
    # nothing to diagonalize. Taking the minimum discards any that fell back.
    rng = np.random.default_rng(seed)
    n_params = len(ansatz.parameters)
    starts = [list(rng.uniform(-np.pi, np.pi, size=n_params))
              for _ in range(restarts)]

    init_args = (ansatz, problem.hamiltonian, idx, sector, maxiter)
    n_workers = min(restarts, workers or len(os.sched_getaffinity(0)))

    # Never start a pool from inside a pool. A spawned child re-imports the
    # caller's __main__ module, so a caller that invokes optimize() at import
    # time - no `if __name__ == "__main__"` guard - would have every child
    # start its own pool, recursively. That is a fork bomb, and it is an easy
    # mistake to make from a throwaway script; degrading to sequential in a
    # worker makes it impossible instead of merely documented.
    if mp.parent_process() is not None:
        n_workers = 1

    if n_workers <= 1:
        _restart_init(*init_args)
        results = [_restart_run(x0) for x0 in starts]
    else:
        # "spawn", not the "fork" default: PySCF and BLAS have already started
        # threads in this process by the time we get here, and forking a
        # threaded process deadlocks - the workers sit at 0% CPU forever.
        # Spawned children re-import instead, costing well under a second.
        #
        # Threading is pinned off in the children because the arrays are small
        # (a 924x924 sector block at 12 qubits): BLAS threads bought nothing
        # even single-process, and 16 workers x 16 threads only thrashes.
        # Children inherit this environment, so it is set before they spawn.
        with _single_threaded_env():
            ctx = mp.get_context("spawn")
            with ctx.Pool(n_workers, initializer=_restart_init,
                          initargs=init_args) as pool:
                results = pool.map(_restart_run, starts, chunksize=1)

    best_e, best_x = min(results, key=lambda r: r[0])
    return np.asarray(best_x), best_e


@contextmanager
def _single_threaded_env():
    """Pin BLAS/OpenMP to one thread for processes spawned inside the block."""
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    saved = {k: os.environ.get(k) for k in keys}
    os.environ.update({k: "1" for k in keys})
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# -- Emission --

def write_problem(problem: Problem, ansatz: QuantumCircuit, x: np.ndarray,
                  vqe_energy: float, refs: dict, out_dir: Path = OUT_DIR) -> dict:
    params = list(ansatz.parameters)
    bound = ansatz.assign_parameters(dict(zip(params, x)))
    bound.name = problem.name

    # Sanity check: every reachable basis state must sit in the right sector,
    # otherwise the fidelity reference below is meaningless.
    probs = np.abs(Statevector(bound).data) ** 2
    leaked = probs[np.setdiff1d(np.arange(len(probs)),
                                _sector_projector(problem.num_qubits,
                                                  problem.num_electrons))].sum()
    assert leaked < 1e-9, f"{problem.name}: ansatz leaks {leaked:.2e} out of sector"

    # How spread the prepared state is. A single-configuration state gives SQD
    # a one-dimensional subspace and nothing to diagonalize, so it is a
    # generation failure rather than a hard instance.
    support = int((probs > 1e-6).sum())
    assert support > 1, (
        f"{problem.name}: prepared state has support 1 (collapsed onto a single "
        "configuration); SQD cannot do anything with it."
    )

    qasm_path = out_dir / f"{problem.name}.qasm"
    qasm_path.write_text(qasm2.dumps(bound))

    ham = problem.hamiltonian
    entry = {
        "name": problem.name,
        "num_qubits": problem.num_qubits,
        "num_electrons": problem.num_electrons,
        "occupied_qubits": problem.occupied,
        "qasm_file": qasm_path.name,
        "hamiltonian": {
            "paulis": [str(p) for p in ham.paulis],
            "coeffs_real": ham.coeffs.real.tolist(),
            "coeffs_imag": ham.coeffs.imag.tolist(),
        },
        "reference": {**refs, "vqe_energy": vqe_energy},
        # Characterizes how multi-reference the prepared state is: max_amplitude
        # near 1 means SQD keeps re-sampling one configuration (the
        # concentrated-distribution regime of arXiv:2501.07231), near 0 means a
        # genuinely spread state that SQD has room to improve.
        "state": {
            "support": support,
            "max_amplitude": float(probs.max()),
        },
        "ansatz": {
            "type": "a_gate_brickwork",
            "depth": ANSATZ_DEPTH,
            "num_parameters": len(params),
            "two_qubit_gates": sum(1 for i in bound.data if i.operation.num_qubits == 2),
            "depth_compiled": bound.depth(),
        },
        "metadata": problem.metadata,
    }
    (out_dir / f"{problem.name}.ham.json").write_text(json.dumps(entry, indent=2))
    return entry


# -- The instance catalogue --
#
# The suite lives in a JSON file, not in this module, so systems can be added
# without touching code. See ``CATALOGUE`` for the default location and the
# README for the schema.

CATALOGUE = OUT_DIR / "catalogue.json"

GEOMETRY_BUILDERS = {"chain": chain, "ring": ring}

# Recognized keys, checked strictly. A hand-edited catalogue is exactly where
# a silent typo does the most damage: an ignored "spin" or "actve" key would
# produce a plausible-looking instance for the wrong system.
_PROBLEM_KEYS = {
    "name", "note", "atom", "geometry", "sweep", "basis", "active",
    "charge", "spin", "restarts", "maxiter", "extra",
}
_DEFAULT_KEYS = {"basis", "charge", "spin", "restarts", "maxiter"}


def _substitute(node, values: dict):
    """Resolve ``$var`` and ``{var}`` references against one sweep point.

    A string that is exactly ``"$r"`` becomes the raw value, so numbers stay
    numbers; ``$r`` embedded in a longer string is interpolated textually, and
    ``{r:.2f}`` is applied via ``str.format`` so names can be given a fixed
    number of decimals independent of the value's repr.
    """
    if isinstance(node, dict):
        return {k: _substitute(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute(v, values) for v in node]
    if not isinstance(node, str) or not values:
        return node

    if node.strip().startswith("$") and node.strip()[1:] in values:
        return values[node.strip()[1:]]
    for key, value in values.items():
        node = node.replace(f"${key}", str(value))
    if "{" in node:
        try:
            node = node.format(**values)
        except KeyError as exc:
            raise ValueError(
                f"{node!r} references unknown sweep variable {exc}"
            ) from None
    return node


def _as_active(value):
    """JSON lists -> the tuples PySCF's CASCI expects.

    ``[6, 5]`` is (electrons, orbitals); ``[[3, 2], 4]`` pins Sz by giving
    (alpha, beta) explicitly.
    """
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(
            f"'active' must be [electrons, orbitals], got {value!r}"
        )
    num_elec, num_orb = value
    if isinstance(num_elec, list):
        if len(num_elec) != 2:
            raise ValueError(
                f"'active' electron pair must be [alpha, beta], got {num_elec!r}"
            )
        num_elec = tuple(num_elec)
    return (num_elec, num_orb)


def _build_geometry(entry: dict, name: str) -> str:
    """Resolve one problem's geometry to a PySCF ``atom`` string."""
    has_atom, has_geom = "atom" in entry, "geometry" in entry
    if has_atom == has_geom:
        raise ValueError(
            f"{name}: give exactly one of 'atom' (a literal geometry string) "
            "or 'geometry' (a builder)"
        )
    if has_atom:
        return entry["atom"]

    geometry = dict(entry["geometry"])
    kind = geometry.pop("type", None)
    if kind not in GEOMETRY_BUILDERS:
        raise ValueError(
            f"{name}: unknown geometry type {kind!r}; "
            f"expected one of {sorted(GEOMETRY_BUILDERS)}"
        )
    try:
        return GEOMETRY_BUILDERS[kind](**geometry)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: bad arguments for '{kind}' geometry - {exc}") from None


def load_catalogue(path: Path = CATALOGUE) -> list[Spec]:
    """Read the problem catalogue, expanding any sweeps into one Spec each."""
    if not path.exists():
        raise SystemExit(f"catalogue not found: {path}")
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path}: invalid JSON - {exc}") from None

    defaults = doc.get("defaults", {})
    if unknown := set(defaults) - _DEFAULT_KEYS:
        raise SystemExit(f"{path}: unknown key(s) in 'defaults': {sorted(unknown)}")
    if "problems" not in doc:
        raise SystemExit(f"{path}: no 'problems' list")

    specs: list[Spec] = []
    seen: set[str] = set()
    for entry in doc["problems"]:
        name = entry.get("name", "<unnamed>")
        if unknown := set(entry) - _PROBLEM_KEYS:
            raise SystemExit(
                f"{path}: {name}: unknown key(s) {sorted(unknown)}; "
                f"expected some of {sorted(_PROBLEM_KEYS)}"
            )
        if "name" not in entry:
            raise SystemExit(f"{path}: a problem entry is missing 'name'")

        # A sweep expands to the cartesian product of its variables; no sweep
        # is the single empty assignment, so both paths run the same code.
        sweep = entry.get("sweep", {})
        if not isinstance(sweep, dict):
            raise SystemExit(f"{path}: {name}: 'sweep' must be a mapping of name -> values")
        keys = list(sweep)
        points = [dict(zip(keys, combo)) for combo in product(*(sweep[k] for k in keys))] \
            if keys else [{}]

        for values in points:
            resolved = _substitute({k: v for k, v in entry.items()
                                    if k not in ("sweep", "note")}, values)
            try:
                spec = Spec(
                    name=resolved["name"],
                    atom=_build_geometry(resolved, resolved["name"]),
                    basis=resolved.get("basis", defaults.get("basis", "sto3g")),
                    active=_as_active(resolved.get("active")),
                    charge=resolved.get("charge", defaults.get("charge", 0)),
                    spin=resolved.get("spin", defaults.get("spin", 0)),
                    restarts=resolved.get("restarts", defaults.get("restarts", RESTARTS)),
                    maxiter=resolved.get("maxiter", defaults.get("maxiter", MAXITER)),
                    extra=resolved.get("extra", {}),
                )
            except ValueError as exc:
                raise SystemExit(f"{path}: {exc}") from None

            if spec.name in seen:
                raise SystemExit(
                    f"{path}: duplicate instance name {spec.name!r}; names become "
                    "filenames, so a duplicate would silently overwrite."
                )
            seen.add(spec.name)
            specs.append(spec)

    return specs


def _parse_active(text: str):
    """``"6,5"`` -> ``(6, 5)``; ``"3,2,4"`` -> ``((3, 2), 4)``."""
    parts = [int(p) for p in text.split(",")]
    if len(parts) == 2:
        return (parts[0], parts[1])
    if len(parts) == 3:
        return ((parts[0], parts[1]), parts[2])
    raise argparse.ArgumentTypeError(
        "--active takes 'electrons,orbitals' or 'alpha,beta,orbitals'"
    )


def generate(specs: list[Spec], out_dir: Path = OUT_DIR,
             max_qubits: int = MAX_QUBITS, workers: int | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        problem = _build(spec)
        if problem.num_qubits > max_qubits:
            raise SystemExit(
                f"{spec.name}: {problem.num_qubits} qubits exceeds the "
                f"--max-qubits limit of {max_qubits}. The reference solve "
                f"would need {16 * 4.0 ** problem.num_qubits / 1e9:.1f} GB for "
                "a dense matrix. Shrink the active space or raise the limit."
            )

        refs = reference_energies(problem)
        ansatz = build_ansatz(problem.num_qubits, problem.occupied, ANSATZ_DEPTH)
        x, vqe_energy = optimize(problem, ansatz, restarts=spec.restarts,
                                 maxiter=spec.maxiter, workers=workers)
        entry = write_problem(problem, ansatz, x, vqe_energy, refs, out_dir)

        err = vqe_energy - refs["fci_energy"]
        print(f"{spec.name:>22}  n={problem.num_qubits:2d}  "
              f"FCI={refs['fci_energy']:+.6f}  VQE={vqe_energy:+.6f}  "
              f"err={err:+.2e}  support={entry['state']['support']:3d}  "
              f"terms={len(problem.hamiltonian)}", flush=True)

    # Rebuilt from whatever is on disk, so a partial regeneration still leaves
    # the manifest describing the full instance set.
    manifest = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.ham.json"))]
    (out_dir / "manifest.json").write_text(json.dumps(
        [{k: v for k, v in e.items() if k != "hamiltonian"} for e in manifest],
        indent=2))
    print(f"\n{len(specs)} generated; manifest lists {len(manifest)} instances "
          f"in {out_dir}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate SQD problem instances (circuit + Hamiltonian).",
        epilog=(
            "Examples:\n"
            "  %(prog)s                          # regenerate the whole catalogue\n"
            "  %(prog)s h4 h2o                   # only names containing h4 or h2o\n"
            "  %(prog)s --list                   # show the catalogue, build nothing\n"
            "  %(prog)s --name hf_n4 --atom 'H 0 0 0; F 0 0 0.917'\n"
            "  %(prog)s --name h2o_tri --atom \"$(cat geom.xyz)\" --active 6,5\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("filters", nargs="*",
                        help="only build catalogue entries whose name contains one of these")
    parser.add_argument("--list", action="store_true",
                        help="list the catalogue and exit")
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE,
                        help=f"problem definitions (default {CATALOGUE.name})")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=None,
                        help="parallel optimizer restarts (default: all cores; "
                             "1 runs in-process, which is easier to debug)")
    parser.add_argument("--max-qubits", type=int, default=MAX_QUBITS,
                        help=f"refuse anything wider (default {MAX_QUBITS})")

    ad_hoc = parser.add_argument_group(
        "ad-hoc system",
        "define one system on the command line instead of using the catalogue")
    ad_hoc.add_argument("--atom", help="PySCF geometry, 'Sym x y z; Sym x y z; ...' in Angstrom")
    ad_hoc.add_argument("--name", help="instance name (default derived from the formula)")
    ad_hoc.add_argument("--basis", default="sto3g")
    ad_hoc.add_argument("--charge", type=int, default=0)
    ad_hoc.add_argument("--spin", type=int, default=0,
                        help="2S = n_alpha - n_beta; non-zero switches RHF -> ROHF")
    ad_hoc.add_argument("--active", type=_parse_active, default=None,
                        metavar="ELEC,ORB",
                        help="active space: 'electrons,orbitals' or 'alpha,beta,orbitals'")
    ad_hoc.add_argument("--restarts", type=int, default=RESTARTS)
    ad_hoc.add_argument("--maxiter", type=int, default=MAXITER)

    args = parser.parse_args(argv)

    if args.atom:
        specs = [Spec(
            name=args.name or "".join(args.atom.split()[0::4]).lower() or "ad_hoc",
            atom=args.atom,
            basis=args.basis,
            active=args.active,
            charge=args.charge,
            spin=args.spin,
            restarts=args.restarts,
            maxiter=args.maxiter,
            extra={"family": "ad_hoc"},
        )]
    else:
        specs = load_catalogue(args.catalogue)
        if args.filters:
            specs = [s for s in specs if any(k in s.name for k in args.filters)]
            if not specs:
                raise SystemExit(f"no catalogue entry matches {args.filters}")

    if args.list:
        for s in specs:
            print(f"{s.name:>22}  charge={s.charge:+d} spin={s.spin} "
                  f"basis={s.basis} active={_active_to_json(s.active)}")
        return

    generate(specs, out_dir=args.out_dir, max_qubits=args.max_qubits,
             workers=args.workers)


if __name__ == "__main__":
    main()
