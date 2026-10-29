"""
Generate SQD problem instances (circuit + Hamiltonian) as QASM 2.0 + JSON sidecars.

**The Hamiltonian is stored as integrals, not as Pauli strings.** Every real
entry point in ``qiskit-addon-sqd`` - ``solve_fermion``,
``diagonalize_fermionic_hamiltonian``, ``recover_configurations`` - takes
``(hcore, eri)`` in the active MO basis and a ``(n_alpha, n_beta)`` electron
count. A Pauli list cannot be turned back into those, so the previous sidecar
format locked the suite out of the entire fermionic path, configuration
recovery included. Integrals are also smaller (norb^2 + norb^4 floats against
O(norb^4) Pauli *strings*) and mapper-agnostic, so a qubit operator under any
mapping is a derived artifact. One is still emitted, for the existing
``solve_qubit`` consumer, unless ``--no-paulis``.

**The ansatz is LUCJ seeded from CCSD, not a VQE.** The previous A-gate
brickwork was optimized from random restarts against a dense 2^n x 2^n matrix.
That capped instances at 14 qubits, made generation the slowest part of the
pipeline, and - because the brickwork straddled the alpha/beta boundary - broke
Sz. Two shipped instances converged into a spin sector with *zero* overlap on
the target sector, which no amount of postselection can recover.

The local unitary cluster Jastrow ansatz (Motta et al., arXiv:2104.08957; used
for SQD in Robledo-Moreno et al.) is built directly from CCSD t1/t2 amplitudes
with no optimization loop at all, and it conserves particle number *and* Sz by
construction, so the sector purity that the old script could only assert after
the fact is now structural.

**The CCSD seed is used as-is by default; ``--polish`` is opt-in and usually
wrong for a benchmark.** ``polish`` re-optimizes the LUCJ parameters against
the true Hamiltonian with ffsim's linear method - one descent from the CCSD
starting point, inside the ``(n_alpha, n_beta)`` sector, with no restarts.
It works, and that is the problem: at these sizes LUCJ is wildly
over-parameterized relative to the sector it acts on (160 parameters against a
36-dimensional sector for H4 at n_reps 4), so the polish reaches the exact FCI
ground state to 0.000 mHa at every geometry, even n_reps 2. An SQD run on such
an input returns the right answer by construction and measures nothing.

Leaving the seed alone gives a difficulty axis that is *physical* rather than
an artifact of how hard the optimizer tried. The error is CCSD's own
approximation error, which grows with multireference character - across the H4
sweep it runs 2.2, 5.8, 37, 114, 253, 413 mHa with overlap against the FCI
ground state falling monotonically 0.9997 -> 0.7684, while support stays at
16-20 configurations. That is a state SQD has real room to improve, and it is
reproducible because nothing random went into it.

Use ``--polish`` when the input state should be a near-exact baseline so that
any deviation in the result is attributable to backend noise alone; leave it
off when the suite is meant to exercise SQD's ability to improve on its input.

Which systems get generated is *not* hardcoded here: the suite is read from
``experiments/sqd/catalogue.json`` (override with ``--catalogue``). Each entry
gives a geometry - either a literal PySCF ``atom`` string or a ``chain``/``ring``
builder - plus optional basis, charge, spin and active space, and may declare a
``sweep`` that expands one entry into an instance per parameter value.
``--atom`` and friends define a single system on the command line.

An entry may instead name an ``fcidump`` file of precomputed integrals, for
published active spaces (iron-sulfur clusters and the like) whose orbitals
cannot be rebuilt from a geometry. The file fixes the orbitals, electron count
and spin, so ``basis``, ``charge``, ``spin`` and ``active`` are refused beside
it. ``--fcidump`` is the command-line equivalent.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
from dataclasses import dataclass, field
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

import ffsim
from ffsim.optimize import minimize_linear_method

# Determinism guard. An open-shell instance regenerates differently on every
# run: o2_triplet measured 50.47, 54.48 and 90.15 mHa of seed error across
# three invocations of the same command, with support 11/9/9 and 672/640/672
# two-qubit gates. h2o, closed-shell, was bit-identical. That breaks the
# reproducibility this suite claims, and it silently invalidates any stored
# result compared against a regenerated instance.
#
# The cause is orbital degeneracy, not anything downstream. O2's pi orbitals
# are exactly degenerate, so any basis of that subspace is a valid SCF
# solution; threaded LAPACK picks a different one per process. The SCF energy
# is invariant and so is `fci_energy`, which is why nothing downstream flagged
# it - but `mo_coeff` is not, and the integrals, the CCSD amplitudes and hence
# the LUCJ parameters all inherit the arbitrary choice. Confirmed by hashing:
# with threads free, `mo_coeff` hashes differ every process while
# `ccsd_energy` agrees to 1e-12.
#
# There are two SCF solves to pin, not one. The obvious one is `scf.ROHF`
# here; the second is inside `run_ccsd`, which calls `.run()` on the SCF that
# ffsim reconstructs from the active-space FCIDUMP. Pinning only the first
# leaves `mo_coeff` stable but t1/t2 still varying. ffsim's `tol` does not
# help (tried 1e-8, 1e-5, 1e-3), and limiting only the ansatz build does not
# either - by then the arbitrary choice has already been made.
#
# Cost is negligible: SCF and CCSD run on active-space-sized arrays. The FCI
# solves, which dominate the large instances, keep every core.
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - depends on the environment
    threadpool_limits = None


def _deterministic():
    """Single-threaded BLAS/LAPACK, so degenerate orbitals resolve the same way."""
    if threadpool_limits is None:
        return contextlib.nullcontext()
    return threadpool_limits(limits=1)
from qiskit import QuantumCircuit, qasm2, transpile

from pyscf import ao2mo, cc, fci, gto, mp, scf
from pyscf.tools import fcidump as pyscf_fcidump

OUT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "sqd"

# Bumped whenever a change alters the generated artifacts. Recorded in every
# sidecar: the previous generator stamped nothing, so instances on disk could
# not be told apart from ones the current code would produce, and stale files
# silently entered the manifest.
GENERATOR_VERSION = 3

# LUCJ repetitions. The ansatz interpolates towards exactness with n_reps, and
# measured on this suite the knee is at 4: n_reps 1-2 sit near 50 mHa, 4 drops
# to 1-6 mHa, and 6 buys a further factor of 2 for ~50% more two-qubit gates.
DEFAULT_N_REPS = 4

# Iterations for the optional variational polish. The CCSD seed is already
# close, so this is a refinement budget, not a search budget.
DEFAULT_MAXITER = 60

# The FCI reference and the polish both work in the (n_alpha, n_beta)
# determinant sector, so the cost driver is that sector's dimension, not 2^n.
# Generation refuses to start above this rather than dying halfway through.
# The old 14-qubit ceiling came from a dense 2^n x 2^n matrix that no longer
# exists; at 12 qubits the sector is 400 determinants against 4096 amplitudes.
MAX_SECTOR_DIM = 5_000_000

# `global_ground_energy` costs (norb+1)^2 FCI solves. That is seconds at
# norb<=6 and minutes by norb=10, so it is skipped above this and the sidecar
# records null rather than silently reporting a different quantity.
MAX_NORB_FOR_GLOBAL_SCAN = 8

# The FCI ground-state *vector*, written to `<name>.fciref.npz`, is what lets a
# consumer score a sampled subspace by the ground-state weight it spans rather
# than by its dimension. That distinction is the whole point of the file: on
# h6 a 361-determinant subspace out of 400 is "90% covered" dimensionally while
# missing 92% of the wavefunction, because one determinant carries 90.3% of it.
#
# It costs 8 bytes per determinant - 500 KB at h10's 63,504, 6.8 MB at the
# 853,776 of h12/cr2 - so it is written below this bound and skipped above,
# where the sidecar records a null `reference_ci_file` and captured weight is
# simply unavailable. This is deliberately well below MAX_SECTOR_DIM: an FCI
# *energy* is affordable at sizes where shipping the vector beside every
# instance is not.
MAX_REF_VECTOR_DIM = 2_000_000

# Amplitude-squared below which a determinant counts as absent from the
# prepared state. Used for `state.support` and, with it, for the ceiling on
# what a run sampling this state can span. It is a practical cutoff rather than
# a mathematical one: LUCJ puts a nonzero amplitude on nearly every determinant
# in the sector, so an exact "support" would be the whole sector and would say
# nothing about what a finite shot budget can reach.
SUPPORT_THRESHOLD = 1e-6

# Slack for the hf >= ccsd >= fci ordering check. CCSD lands a hair below FCI
# from numerical noise in a small active space - oh_doublet agrees to 1e-14 -
# so the check needs some. The failures it exists to catch are 17-171 mHa,
# five orders of magnitude larger, so the exact value here is not delicate.
ENERGY_ORDER_TOL = 1e-6

# Basis for the emitted QASM. ffsim builds its circuit from custom gate
# objects, so it has to be lowered before serializing.
#
# Every gate here is in qelib1, which is the real constraint: `qasm2.dumps`
# will happily *write* `cp`/`p`, but `qasm2.load` then refuses to read the file
# back ("'cp' is not defined in this scope"), so the instance is write-only.
# Lowering the controlled-phases into cx/cz costs roughly 40% more two-qubit
# gates (272 -> 384 on H4) and buys a file the consumer can actually parse.
QASM_BASIS = ["rz", "ry", "rx", "h", "x", "cx", "cz", "swap"]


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
    from RHF to ROHF, since RHF cannot represent an open shell - and switches
    the ansatz from spin-balanced to spin-unbalanced LUCJ, since the alpha and
    beta amplitudes are no longer equal.

    ``interaction_pairs`` is ``"all"`` or ``"local"``. ``"local"`` restricts the
    diagonal-Coulomb layers to nearest-neighbour same-spin pairs and matched
    alpha/beta pairs - the "L" in LUCJ, and what makes the circuit mappable to
    a heavy-hex device without SWAP networks. It costs accuracy: on H2O at
    n_reps 4, 19.7 mHa local against 1.7 mHa all-to-all.

    Exactly one of ``atom`` and ``fcidump`` is set. With ``fcidump`` the
    integrals are read from the file and ``basis``, ``charge``, ``spin`` and
    ``active`` are unused - the file already fixes all four.
    """
    name: str
    atom: str | None = None
    basis: str = "sto3g"
    active: tuple[int | tuple[int, int], int] | None = None
    charge: int = 0
    spin: int = 0
    n_reps: int = DEFAULT_N_REPS
    interaction_pairs: str = "all"
    polish: bool = False
    maxiter: int = DEFAULT_MAXITER
    extra: dict = field(default_factory=dict)

    # An externally supplied ground-state energy, in Hartree, for instances
    # whose sector is too large to diagonalize here. Required above
    # `MAX_SECTOR_DIM`, ignored below it (where the exact FCI is cheap and
    # always preferable). `reference_method` and `reference_source` are
    # recorded beside it so a sidecar never carries an unattributed number -
    # a DMRG energy and an AFQMC energy with a stochastic error bar are not
    # interchangeable, and a reader cannot tell them apart from the value.
    reference_energy: float | None = None
    reference_method: str | None = None
    reference_source: str | None = None

    fcidump: Path | None = None


@dataclass
class Problem:
    """A built instance: the chemistry, before any circuit is made.

    ``data`` carries the integrals, the active space and the classical
    reference energies together, which is what keeps the operator and the
    reference describing the same system.
    """
    name: str
    data: ffsim.MolecularData
    metadata: dict

    @property
    def norb(self) -> int:
        return self.data.norb

    @property
    def nelec(self) -> tuple[int, int]:
        return tuple(int(x) for x in self.data.nelec)

    @property
    def num_qubits(self) -> int:
        return 2 * self.data.norb

    @property
    def num_electrons(self) -> int:
        return sum(self.nelec)

    @property
    def occupied(self) -> list[int]:
        """Qubits set to |1> in the Hartree-Fock configuration.

        Jordan-Wigner ordering: alpha spin-orbitals occupy qubits [0, norb),
        beta occupy [norb, 2*norb). ``_build`` asserts that this reproduces the
        SCF energy, which is the cheap check that catches an ordering slip.
        """
        na, nb = self.nelec
        return list(range(na)) + [self.norb + i for i in range(nb)]

    @property
    def sector_dimension(self) -> int:
        """Determinants in the ``(n_alpha, n_beta)`` sector.

        The size of every dense object this script would otherwise build: the
        FCI solve, the prepared state vector, the polish. Instances above
        ``MAX_SECTOR_DIM`` skip all three and take an external reference
        instead - see ``Spec.reference_energy``.
        """
        na, nb = self.nelec
        return comb(self.norb, na) * comb(self.norb, nb)


def _active_orbitals(mol, spec: Spec) -> tuple[range, int, tuple[int, int] | int]:
    """The orbital window PySCF's CASCI would pick, as explicit indices.

    ``MolecularData.from_scf`` takes orbital *indices* rather than a
    (ncas, nelecas) pair, which is strictly more expressive - it is the hook a
    dissociation sweep needs when the canonical orbital ordering changes
    between points. This reproduces CASCI's default window so the two
    generators describe the same active space; verified against
    ``CASCI.get_h1eff``/``get_h2eff`` to within 1e-12.
    """
    if spec.active is None:
        ncas, nelecas = mol.nao_nr(), mol.nelectron
        return range(ncas), ncas, nelecas

    num_elec, ncas = spec.active
    nelecas = tuple(num_elec) if isinstance(num_elec, tuple) else num_elec
    total = sum(nelecas) if isinstance(nelecas, tuple) else nelecas
    ncore = (mol.nelectron - total) // 2

    # Validated here because the failure downstream is unreadable: an orbital
    # window running past the basis surfaces as "index 6 is out of bounds for
    # axis 0 with size 6" from inside ffsim's integral transform, which says
    # nothing about the active space that caused it.
    nao = mol.nao_nr()
    if total > mol.nelectron:
        raise ValueError(
            f"active space asks for {total} electrons but the molecule has "
            f"only {mol.nelectron}")
    if (mol.nelectron - total) % 2:
        raise ValueError(
            f"active space leaves {mol.nelectron - total} inactive electrons, "
            "which is odd; the inactive shell must be doubly occupied")
    if ncore < 0 or ncore + ncas > nao:
        raise ValueError(
            f"active space [{ncore}, {ncore + ncas}) falls outside the "
            f"{nao} orbitals of basis {spec.basis!r}. With {mol.nelectron} "
            f"electrons, {total} of them active leaves {ncore} core orbitals, "
            f"so at most {nao - ncore} active orbitals are available.")
    return range(ncore, ncore + ncas), ncas, nelecas


def _build(spec: Spec) -> Problem:
    data, metadata = (_build_from_fcidump(spec) if spec.fcidump is not None
                      else _build_from_geometry(spec))
    problem = Problem(name=spec.name, data=data,
                      metadata={**metadata, **spec.extra})

    # <HF|H|HF> must reproduce the SCF energy. This is the invariant that
    # silently breaks if the orbital window, the spin split or the JW ordering
    # is wrong, and every one of those produces a plausible-looking instance
    # for the wrong system. For an FCIDUMP it also catches an integral
    # rotation that does not match the orbitals CCSD ran in.
    #
    # Evaluated from the integrals in closed form rather than as a sector-space
    # matvec, so it costs norb^2 and runs at every size - including the
    # instances above `MAX_SECTOR_DIM`, where a matvec would need a vector of
    # `sector_dimension` amplitudes (2.4e16 for H30 in a minimal basis).
    e_hf = _determinant_energy(problem)
    if not np.isclose(e_hf, data.hf_energy, atol=1e-8):
        raise ValueError(
            f"{spec.name}: <HF|H|HF> = {e_hf:.10f} does not match the SCF "
            f"energy {data.hf_energy:.10f}. The active space or the electron "
            "count is inconsistent with the integrals."
        )
    return problem


def _determinant_energy(problem: Problem) -> float:
    """``<HF|H|HF>`` for the configuration `Problem.occupied` describes.

    Slater-Condon for a single determinant: one-body diagonal, plus Coulomb
    minus exchange within each spin, plus Coulomb only between the two.
    ``two_body_tensor`` is in chemists' order, ``(pq|rs)``.
    """
    ham = problem.data.hamiltonian
    h1, eri = ham.one_body_tensor, ham.two_body_tensor
    num_alpha, num_beta = problem.nelec
    diag = np.arange(problem.norb)
    coulomb = eri[diag[:, None], diag[:, None], diag[None, :], diag[None, :]]
    exchange = eri[diag[:, None], diag[None, :], diag[None, :], diag[:, None]]

    def same_spin(n: int) -> float:
        occ = slice(0, n)
        return (np.trace(h1[occ, occ])
                + 0.5 * (coulomb[occ, occ] - exchange[occ, occ]).sum())

    return float(ham.constant + same_spin(num_alpha) + same_spin(num_beta)
                 + coulomb[:num_alpha, :num_beta].sum())


def _build_from_fcidump(spec: Spec) -> tuple[ffsim.MolecularData, dict]:
    """Integrals from a file, re-expressed in canonical SCF orbitals.

    The rotation is the point of this function. A published active space -
    the [Fe4S4(SCH3)4]2- (54e, 36o) model, say - is usually written in
    localized or natural orbitals, not canonical ones, so its first
    ``n_alpha`` orbitals are not a Hartree-Fock determinant. CCSD has to run
    from a converged SCF, and its t1/t2 come out in that SCF's canonical
    orbitals; LUCJ then applies them in whatever basis the integrals are in.
    Left in the file's basis, the circuit would be built from amplitudes for
    a different orbital set - silently, since nothing downstream checks.

    ``MolecularData.from_fcidump`` followed by ``run_ccsd`` has exactly that
    defect: ``run_ccsd`` solves a fresh SCF and never rotates the integrals.
    Here the SCF is solved once, its ``mo_coeff`` (orthogonal, since an
    FCIDUMP's overlap is the identity) rotates the integrals, and CCSD runs on
    that same SCF object - so integrals, HF determinant and amplitudes share
    one basis, and there is no second SCF solve to drift.
    """
    raw = ffsim.MolecularData.from_fcidump(spec.fcidump)
    num_alpha, num_beta = (int(x) for x in raw.nelec)
    norb = int(raw.norb)

    with _deterministic():
        # RHF for MS2 = 0, ROHF otherwise; `to_scf` picks via `mol.RHF`.
        mf = pyscf_fcidump.to_scf(str(spec.fcidump))
        mf.verbose = 0
        mf.run()
        # Transition-metal clusters are where first-order SCF stalls. Newton
        # from the stalled point is the standard rescue and costs little at
        # active-space size.
        if not mf.converged:
            mf = mf.newton().run(mf.mo_coeff, mf.mo_occ)
        if not mf.converged:
            raise ValueError(
                f"{spec.name}: SCF on {spec.fcidump.name} did not converge, "
                "even with the second-order solver. The CCSD amplitudes that "
                "seed LUCJ need a converged reference.")

        # The Jordan-Wigner HF state occupies the lowest orbitals, so the SCF
        # must be aufbau. An excited-determinant solution would put the
        # amplitudes and `Problem.occupied` on different configurations.
        aufbau = np.array([2.0] * num_beta + [1.0] * (num_alpha - num_beta)
                          + [0.0] * (norb - num_alpha))
        if not np.array_equal(np.asarray(mf.mo_occ), aufbau):
            raise ValueError(
                f"{spec.name}: the SCF solution for {spec.fcidump.name} is "
                "not aufbau-ordered (occupations "
                f"{np.asarray(mf.mo_occ).tolist()}), so its occupied orbitals "
                "are not the first n_alpha/n_beta.")

        rotation = np.asarray(mf.mo_coeff)
        one_body = rotation.T @ raw.one_body_integrals @ rotation
        two_body = ao2mo.restore(1, ao2mo.full(raw.two_body_integrals,
                                               rotation), norb)

        ccsd = cc.CCSD(mf)
        ccsd.verbose = 0
        ccsd.kernel()

        # A non-converged CCSD leaves an arbitrary iterate, not a seed: on
        # [4Fe-4S] the closed-shell CCSD wanders rather than settling (|t2|max
        # 0.12 at 50 cycles, 0.20 at 200), and no level shift, damping or DIIS
        # setting tried gave it a fixed point. MP2 is non-iterative, so its t2
        # is well defined wherever the SCF is. No t1: MP2 has none, and with
        # canonical orbitals there is no orbital-relaxation term to stand in.
        mp2 = None
        if not ccsd.converged:
            mp2 = mp.MP2(mf)
            mp2.verbose = 0
            mp2.kernel()

    if mp2 is not None:
        print(f"warning: {spec.name}: CCSD did not converge; seeding LUCJ "
              "from MP2 amplitudes instead.", file=sys.stderr)

    data = ffsim.MolecularData(
        core_energy=float(raw.core_energy),
        one_body_integrals=one_body,
        two_body_integrals=two_body,
        norb=norb,
        nelec=(num_alpha, num_beta),
        spin=num_alpha - num_beta,
        hf_energy=float(mf.e_tot),
    )
    # `build_ansatz` reads `ccsd_t1`/`ccsd_t2`, so the MP2 fallback goes in
    # the same slots. The CCSD energy is withheld in that case: an iterate's
    # energy is not a CCSD energy, and `_check_energy_ordering` would
    # otherwise judge the instance by it.
    if mp2 is None:
        data.ccsd_energy = float(ccsd.e_tot)
        data.ccsd_t1 = ccsd.t1
        data.ccsd_t2 = ccsd.t2
    else:
        data.ccsd_t2 = mp2.t2

    spin = num_alpha - num_beta
    return data, {
        "fcidump": spec.fcidump.name,
        "fcidump_sha256": hashlib.sha256(spec.fcidump.read_bytes()).hexdigest(),
        # The integrals in the sidecar are NOT the file's; they are rotated
        # into these orbitals. Same Hamiltonian, so every energy agrees, but
        # an orbital-resolved comparison against the file needs the rotation.
        "orbital_basis": "scf_canonical",
        "basis": None,
        "charge": None,
        "spin": spin,
        "scf_method": "rhf" if spin == 0 else "rohf",
        "active_space": None,
        "active_orbitals": list(range(norb)),
        "num_spatial_orbitals": norb,
        "num_alpha": num_alpha,
        "num_beta": num_beta,
        # An FCIDUMP folds nuclear repulsion and the frozen core into a single
        # constant, and the two cannot be separated again.
        "nuclear_repulsion_energy": None,
        "energy_shift": float(raw.core_energy),
        "ccsd_converged": bool(ccsd.converged),
        "amplitude_source": ("ccsd_t_amplitudes" if mp2 is None
                             else "mp2_t2_amplitudes"),
        "mp2_energy": float(mp2.e_tot) if mp2 is not None else None,
    }


def _build_from_geometry(spec: Spec) -> tuple[ffsim.MolecularData, dict]:
    # RHF doubly-occupies every orbital and so cannot describe an open shell;
    # ROHF is the restricted open-shell equivalent and keeps the spatial
    # orbitals spin-independent, which is what the JW mapping below assumes.
    # (UHF is not an option here: ffsim's active-space reduction expects one
    # mo_coeff array, and a UHF object carries two.)
    mol = gto.M(atom=spec.atom, basis=spec.basis, charge=spec.charge,
                spin=spec.spin, unit="Angstrom", verbose=0)
    # Both SCF solves live inside this block - see `_deterministic`. Degenerate
    # orbitals otherwise resolve differently per process and every downstream
    # artifact inherits the arbitrary choice.
    with _deterministic():
        mf = (scf.RHF(mol) if spec.spin == 0 else scf.ROHF(mol)).run()

        active, ncas, _ = _active_orbitals(mol, spec)
        data = ffsim.MolecularData.from_scf(mf, active_space=active)

        # CCSD supplies the ansatz parameters; FCI is the fidelity target. Both
        # are taken from this one object, so neither can drift onto a different
        # active space. t1/t2 are stored because `build_ansatz` needs them.
        # This is the second of the two SCF solves `_deterministic` covers: it
        # re-runs SCF on the FCIDUMP-reconstructed object, with its own
        # degenerate-orbital choice to make.
        data.run_ccsd(store_t1=True, store_t2=True)

    # `MolecularData.scf` is a cached_property that round-trips the active-space
    # Hamiltonian through an FCIDUMP file and rebuilds an SCF object from it -
    # those "Parsing /tmp/..." lines - and `run_ccsd` calls `.run()` on that
    # object rather than on `mf`. Normally it re-converges to the same solution
    # and the distinction is invisible. When it does not, CCSD is solved against
    # a different reference than the one the stored integrals came from, and the
    # t1/t2 seeding LUCJ describe a state that has nothing to do with this
    # Hamiltonian - silently, because `hf_energy` still comes from `mf` and so
    # still looks right. Measured on FeS (12e,12o)/def2-SVP, where the ROHF
    # converges to -1659.617407 and the inner SCF does not converge at all.
    if not getattr(data.scf, "converged", True):
        raise ValueError(
            f"{spec.name}: the SCF that ffsim reconstructs from the "
            "active-space FCIDUMP did not converge, so the CCSD amplitudes "
            "describe a different reference than the stored integrals. The "
            "outer SCF converged fine; this is the inner one. Usually means a "
            "hard SCF landscape (transition metals) or an active space that "
            "does not enclose a sensible reference determinant."
        )

    num_alpha, num_beta = (int(x) for x in data.nelec)
    return data, {
        "atom": spec.atom,
        "basis": spec.basis,
        "charge": spec.charge,
        "spin": spec.spin,
        "scf_method": "rhf" if spec.spin == 0 else "rohf",
        "active_space": _active_to_json(spec.active),
        "active_orbitals": list(active),
        "num_spatial_orbitals": int(ncas),
        "num_alpha": num_alpha,
        "num_beta": num_beta,
        "nuclear_repulsion_energy": float(mol.energy_nuc()),
        # The constant folded into the Hamiltonian: nuclear repulsion plus,
        # for an active-space spec, the inactive core energy. Kept so the
        # absolute energy scale is reconstructible from the sidecar.
        "energy_shift": float(data.core_energy),
    }


def _active_to_json(active) -> list | None:
    """``(electrons, orbitals)`` with electrons possibly an (a, b) pair."""
    if active is None:
        return None
    num_elec, num_orb = active
    return [list(num_elec) if isinstance(num_elec, tuple) else num_elec, num_orb]


# -- Reference energies --

def _fci_in_sector(problem: Problem, num_alpha: int, num_beta: int
                   ) -> tuple[float, np.ndarray | None]:
    """Lowest total energy with exactly ``(num_alpha, num_beta)`` electrons.

    Returns the energy and the CI vector that achieves it, shaped
    ``(C(norb, num_alpha), C(norb, num_beta))``. The vector is what
    ``captured_weight`` is measured against downstream, and PySCF has already
    computed it by the time the energy is available - discarding it here and
    re-solving later would be the same work twice.

    The vector is None only for the empty sector, which has no determinants.
    """
    ham = problem.data.hamiltonian
    if num_alpha + num_beta == 0:
        return float(ham.constant), None
    energy, civec = fci.direct_spin1.kernel(
        ham.one_body_tensor, ham.two_body_tensor, problem.norb,
        (num_alpha, num_beta))
    return float(energy) + float(ham.constant), np.asarray(civec)


def _check_energy_ordering(name: str, hf: float, ccsd: float | None,
                           fci: float, expect_bad: bool = False) -> float | None:
    """Check the seed's sanity and return how far CCSD sits below FCI, in mHa.

    Only one condition here is a hard error. ``ccsd > hf`` is arithmetically
    impossible for a correct CCSD and means the two numbers were computed
    against different references - the failure mode that a non-converging inner
    SCF produces, and the one worth refusing to ship.

    ``ccsd < fci`` is deliberately *not* an error. CCSD is not variational, so
    overshooting is its normal behaviour on multireference systems, and
    multireference character is the thing this suite exists to sweep over.
    Gating on it rejects the instances that are the point: measured across the
    catalogue, five of the eight H4 geometries overshoot, by 0.06 mHa at 1.20 A
    rising to 31.05 mHa at 2.50 A, and h4_square - which is in the suite
    precisely because its degenerate frontier orbitals make it multireference
    at equilibrium - overshoots by 3.57 mHa.

    What matters is the magnitude, which separates ordinary non-variationality
    from genuine breakdown (h10 at 3.6 bohr overshoots by 111 mHa with CCSD not
    converged at all). So the gap is returned, recorded in the sidecar as
    ``ccsd_fci_gap_mha``, and warned about once - it becomes a filterable
    number rather than a gate. Set ``extra.ccsd_seed_below_fci`` on an entry
    where the overshoot is known and intended to silence the warning.
    """
    if ccsd is None:
        return None

    if ccsd > hf + ENERGY_ORDER_TOL:
        raise ValueError(
            f"{name}: ccsd ({ccsd:.8f}) is ABOVE hf ({hf:.8f}) by "
            f"{(ccsd - hf) * 1000:.2f} mHa. That is impossible for a correct "
            "CCSD and means the two were computed against different "
            "references - usually an inner SCF that converged somewhere else."
        )

    gap = (fci - ccsd) * 1000.0
    if gap <= ENERGY_ORDER_TOL * 1000.0:
        if expect_bad:
            print(f"note: {name}: extra.ccsd_seed_below_fci is set, but CCSD "
                  f"sits above FCI. The declaration is stale - drop it.",
                  file=sys.stderr)
        return gap

    if not expect_bad:
        print(f"note: {name}: CCSD is {gap:.2f} mHa BELOW FCI. Expected for a "
              "multireference system - CCSD is not variational - but the seed "
              "is that much less of a controlled approximation. Recorded as "
              "ccsd_fci_gap_mha; compare across the family before putting this "
              "geometry on a difficulty axis.", file=sys.stderr)
    return gap


def external_reference_energies(problem: Problem,
                                spec: Spec) -> tuple[dict, None]:
    """References for an instance whose sector is too large to diagonalize.

    Returns the same ``(references, ci_vector)`` pair as `reference_energies`,
    with the vector always None: nothing was diagonalized here, so there is no
    eigenvector to hand back and `captured_weight` is unavailable downstream.

    Same keys as `reference_energies`, so every consumer keeps working, but
    ``fci_energy`` is the value the catalogue supplied rather than one solved
    here, and the fields that need a sector-space solve are null:
    ``global_ground_energy`` (which would cost (norb+1)^2 more solves) and
    ``casci_energy`` (which would be the same solve again).

    ``reference_method`` and ``reference_source`` travel with the number. A
    DMRG energy converged to sub-mHa and an AFQMC energy with a stochastic
    error bar are both legitimate targets and are not interchangeable; an
    accuracy claim that does not say which one it was measured against is not
    checkable.
    """
    e_hf = float(problem.data.hf_energy)
    e_ccsd = (float(problem.data.ccsd_energy)
              if problem.data.ccsd_energy is not None else None)
    e_ref = float(spec.reference_energy)
    ccsd_gap = _check_energy_ordering(
        problem.name, e_hf, e_ccsd, e_ref,
        expect_bad=bool(problem.metadata.get("ccsd_seed_below_fci")))

    num_alpha, num_beta = problem.nelec
    return {
        "fci_energy": e_ref,
        "casci_energy": None,
        # -- keep in step with `reference_energies` --
        "global_ground_energy": None,
        "hartree_fock_energy": e_hf,
        "ccsd_energy": e_ccsd,
        "ccsd_fci_gap_mha": ccsd_gap,
        "sector_dimension": problem.sector_dimension,
        "particle_sector_dimension": comb(2 * problem.norb,
                                          num_alpha + num_beta),
        # Set only on this path. Their presence is how a consumer tells a
        # solved reference from a quoted one.
        "reference_method": spec.reference_method,
        "reference_source": spec.reference_source,
        "reference_is_external": True,
    }, None


def reference_energies(problem: Problem,
                       global_scan: bool = True) -> tuple[dict, np.ndarray]:
    """Exact references, solved in the determinant basis by PySCF.

    Returns ``(references, ci_vector)``. The vector is the ground state of the
    ``(n_alpha, n_beta)`` sector, shaped ``(n_alpha_strings, n_beta_strings)``;
    `write_problem` ships it beside the instance so a sampled subspace can be
    scored by the ground-state weight it spans.

    ``fci_energy`` is the ground state of the ``(n_alpha, n_beta)`` sector -
    the textbook CASCI number, and the value fidelity is measured against.

    The previous generator could not use it. Its ansatz straddled the
    alpha/beta boundary and so conserved N but not Sz, which forced
    ``fci_energy`` to be a *minimum over every Sz split of N* to keep the
    target reachable. That definition converted the defect into the
    specification and removed the check that would have caught it: two shipped
    instances converged into a spin sector with no overlap on the target
    sector at all, and were scored against a target they could not reach.
    LUCJ conserves Sz by construction, so the honest fixed-Sz number is
    correct here and ``casci_energy`` is kept only as an alias for continuity.

    ``global_ground_energy`` is the minimum over *all* electron numbers. SQD is
    variational inside the sampled subspace, so a solve whose samples all sit
    in the right sector cannot return less than ``fci_energy``; a lower value
    means noise leaked samples into another sector, and this is the floor such
    a solve can reach. It costs (norb+1)^2 small FCI solves, so it is skipped
    above ``MAX_NORB_FOR_GLOBAL_SCAN`` and reported as null.
    """
    norb = problem.norb
    num_alpha, num_beta = problem.nelec
    e_sector, civec = _fci_in_sector(problem, num_alpha, num_beta)

    e_global = None
    if global_scan and norb <= MAX_NORB_FOR_GLOBAL_SCAN:
        e_global = min(_fci_in_sector(problem, a, b)[0]
                       for a in range(norb + 1) for b in range(norb + 1))

    e_hf = float(problem.data.hf_energy)
    e_ccsd = (float(problem.data.ccsd_energy)
              if problem.data.ccsd_energy is not None else None)
    # Checked here rather than in `_build` because it needs `fci_energy`, and
    # this is the first point at which all three numbers exist together.
    ccsd_gap = _check_energy_ordering(
        problem.name, e_hf, e_ccsd, e_sector,
        expect_bad=bool(problem.metadata.get("ccsd_seed_below_fci")))

    return {
        "fci_energy": e_sector,
        # Retained under its old name; with an Sz-conserving ansatz the two
        # are the same quantity by construction rather than by coincidence.
        "casci_energy": e_sector,
        "global_ground_energy": e_global,
        "hartree_fock_energy": e_hf,
        "ccsd_energy": e_ccsd,
        # How far CCSD sits below FCI, in mHa. Positive means it overshot.
        # CCSD is not variational, so this is a measure of how multireference
        # the system is and of how much the LUCJ seed can be trusted as a
        # controlled approximation - not an error flag. See
        # `_check_energy_ordering`.
        "ccsd_fci_gap_mha": ccsd_gap,
        # Dimension of the (n_alpha, n_beta) sector - what the FCI solve and
        # the polish actually work in, and the number that bounds instance
        # size now that no 2^n object is ever built.
        "sector_dimension": comb(norb, num_alpha) * comb(norb, num_beta),
        # The N-electron sector across every Sz, which is the space a solve
        # with particle-number-only postselection would see.
        "particle_sector_dimension": comb(2 * norb, num_alpha + num_beta),
        # Solved here, so no attribution is needed and none is given. The key
        # exists on both paths so a consumer can branch on it without having
        # to test for a missing field.
        "reference_method": "fci",
        "reference_source": None,
        "reference_is_external": False,
    }, civec


# -- Ansatz --

def _local_pairs(norb: int, spin_balanced: bool):
    """Nearest-neighbour same-spin pairs plus matched alpha/beta pairs.

    This is the interaction pattern that makes LUCJ "local": on a device with a
    linear or heavy-hex coupling map it maps without a SWAP network, because
    same-spin terms only ever connect adjacent orbitals and the alpha/beta
    terms only connect an orbital to its own counterpart.
    """
    same = [(p, p + 1) for p in range(norb - 1)]
    across = [(p, p) for p in range(norb)]
    if spin_balanced:
        return (same, across)
    return (same, same, across)


def build_ansatz(problem: Problem, n_reps: int = DEFAULT_N_REPS,
                 interaction_pairs: str = "all"):
    """LUCJ operator built from the CCSD amplitudes. No optimization.

    Closed-shell systems use the spin-balanced ansatz, which shares one set of
    parameters between the alpha and beta orbital rotations; open-shell systems
    need the spin-unbalanced form, since ROHF-based CCSD gives distinct
    (t2aa, t2ab, t2bb) amplitudes.
    """
    data = problem.data
    if data.ccsd_t2 is None:
        raise ValueError(f"{problem.name}: CCSD amplitudes were not stored")

    balanced = problem.metadata["spin"] == 0
    pairs = (_local_pairs(problem.norb, balanced)
             if interaction_pairs == "local" else None)

    cls = ffsim.UCJOpSpinBalanced if balanced else ffsim.UCJOpSpinUnbalanced

    if threadpool_limits is None and not balanced:
        print(f"warning: {problem.name}: threadpoolctl is not installed, so the "
              "SCF solves ran on threaded LAPACK. For an open-shell system "
              "with degenerate orbitals that makes this instance "
              "NON-REPRODUCIBLE - parameters, gate count and seed energy all "
              "vary between runs. Install threadpoolctl (it is in "
              "requirements.txt), or re-run with OMP_NUM_THREADS=1.",
              file=sys.stderr)

    with _deterministic():
        return cls.from_t_amplitudes(data.ccsd_t2, t1=data.ccsd_t1,
                                     n_reps=n_reps, interaction_pairs=pairs)


def _params_to_vec(problem: Problem, n_reps: int, pairs, balanced: bool):
    """Closure mapping a flat LUCJ parameter vector to a sector state vector.

    ``from_t_amplitudes`` supplies a final orbital rotation whenever t1 is
    given, so ``from_parameters`` has to be told to expect one - otherwise the
    parameter counts disagree and the round-trip fails.
    """
    norb, nelec = problem.norb, problem.nelec
    hf = ffsim.hartree_fock_state(norb, nelec)
    cls = ffsim.UCJOpSpinBalanced if balanced else ffsim.UCJOpSpinUnbalanced

    def to_vec(x: np.ndarray) -> np.ndarray:
        op = cls.from_parameters(x, norb=norb, n_reps=n_reps,
                                 interaction_pairs=pairs,
                                 with_final_orbital_rotation=True)
        return ffsim.apply_unitary(hf, op, norb=norb, nelec=nelec)

    return to_vec, cls


def polish_ansatz(problem: Problem, op, n_reps: int, interaction_pairs: str,
                  maxiter: int = DEFAULT_MAXITER):
    """Re-optimize the LUCJ parameters against the true Hamiltonian.

    Off by default. It is a variational optimization but not a rerun of the old
    VQE: it starts from the CCSD parameters rather than random restarts, so
    there is one descent instead of six; it works on a state vector of
    dimension C(norb,na)*C(norb,nb) rather than 2^n; and every point it can
    reach is in the correct sector, so the objective and the fidelity target
    always refer to the same space.

    The reason it is not the default is that it works too well. LUCJ carries
    far more parameters than these sectors have dimensions - 160 against 36 for
    H4 at n_reps 4, and still 88 against 36 at n_reps 2 - so the optimizer
    reaches the exact FCI ground state (0.000 mHa) at every geometry in the
    sweep. The prepared state becomes the answer, and an SQD run on it cannot
    demonstrate anything. Reach for this only when the input state is meant to
    be an exact baseline isolating backend noise.
    """
    balanced = problem.metadata["spin"] == 0
    pairs = (_local_pairs(problem.norb, balanced)
             if interaction_pairs == "local" else None)
    to_vec, cls = _params_to_vec(problem, n_reps, pairs, balanced)

    ham = ffsim.linear_operator(problem.data.hamiltonian, norb=problem.norb,
                                nelec=problem.nelec)
    x0 = op.to_parameters(interaction_pairs=pairs) if pairs else op.to_parameters()
    result = minimize_linear_method(to_vec, ham, x0=x0, maxiter=maxiter)

    polished = cls.from_parameters(result.x, norb=problem.norb, n_reps=n_reps,
                                   interaction_pairs=pairs,
                                   with_final_orbital_rotation=True)
    return polished, float(result.fun)


def ansatz_energy(problem: Problem, op) -> tuple[float, np.ndarray]:
    """Energy and sector state vector of the prepared state."""
    vec = ffsim.apply_unitary(
        ffsim.hartree_fock_state(problem.norb, problem.nelec), op,
        norb=problem.norb, nelec=problem.nelec)
    ham = ffsim.linear_operator(problem.data.hamiltonian, norb=problem.norb,
                                nelec=problem.nelec)
    return float(np.vdot(vec, ham @ vec).real), vec


def build_circuit(problem: Problem, op) -> QuantumCircuit:
    """Hartree-Fock preparation followed by the LUCJ operator, as QASM2 gates.

    ffsim emits its own gate objects, which ``qasm2.dumps`` cannot serialize,
    so the circuit is lowered to qelib1 here rather than at write time.
    """
    gate = (ffsim.qiskit.UCJOpSpinBalancedJW if problem.metadata["spin"] == 0
            else ffsim.qiskit.UCJOpSpinUnbalancedJW)
    qc = QuantumCircuit(problem.num_qubits)
    qc.append(ffsim.qiskit.PrepareHartreeFockJW(problem.norb, problem.nelec),
              qc.qubits)
    qc.append(gate(op), qc.qubits)
    return transpile(qc, basis_gates=QASM_BASIS, optimization_level=1)


# -- State statistics --

def state_statistics(problem: Problem, vec: np.ndarray,
                     civec: np.ndarray | None = None) -> dict:
    """How spread the prepared state is, computed in the sector.

    The old generator formed a 2^n statevector to get these. The LUCJ state
    already lives in the sector, so ``support`` and ``max_amplitude`` are read
    straight off it - which is why nothing here scales as 2^n.

    ``civec`` is the exact ground state of the same sector, when one was
    solved. It buys two distinct numbers, which are easy to confuse:

    ``fci_overlap``
        |<FCI | ansatz>|^2 - how well the prepared state reproduces the true
        ground state *as a wavefunction*, amplitudes included. This is the
        usual measure of ansatz quality and it is what ``ansatz_energy``
        tracks.

    ``support_captured_weight``
        Roughly how much FCI weight a run sampling this *ideal* state reaches:
        the reference weight inside the outer product of the alpha and beta
        strings the ansatz emits above ``SUPPORT_THRESHOLD``.

        The outer product, not the set of determinant pairs the ansatz has
        amplitude on, because that is what SQD builds. The subspace is
        spin-symmetrised - sampled alpha and beta strings go into two pools and
        every (a, b) combination joins the subspace - so 206 kept samples on
        h10 spanned 186 x 186 = 20,736 determinant pairs, the vast majority
        never drawn.

        Treat it as a scale, **not as a bound**. Two things let a real run
        exceed it, and h10_local_nr1 does (0.970 here against 0.997 measured on
        `fake_fez`): noise scatters samples onto determinants the ideal state
        would never emit, and the threshold discards strings whose marginal is
        tiny but which one lucky draw recruits into the pool for good. So
        ``captured_weight`` above this is a sign of *broadened support* - which
        on a small sector helps coverage while saying nothing good about
        fidelity - rather than of a better run.

    Neither number is a quality score on its own. The uniform control reaches
    ``captured_weight`` near 1.0 on these instances whenever it happens to
    catch the dominant determinant; what separates a working arm from the null
    is ``survival_enrichment`` and the energy.
    """
    probs = np.abs(vec.reshape(-1)) ** 2
    support = int((probs > SUPPORT_THRESHOLD).sum())

    fci_overlap = None
    support_captured = None
    if civec is not None:
        # Both vectors are indexed by PySCF's determinant addressing - ffsim
        # builds on `pyscf.fci.cistring`, so the two orderings agree exactly
        # and neither the inner product nor the index masks need relabelling.
        ref = np.asarray(civec)
        fci_overlap = float(abs(np.vdot(ref.reshape(-1), vec.reshape(-1))) ** 2)

        # Marginals: a string is reachable if the ansatz puts weight anywhere
        # on a determinant containing it, since one draw of that determinant
        # puts the string into the pool for good.
        ansatz = probs.reshape(ref.shape)
        rows = ansatz.sum(axis=1) > SUPPORT_THRESHOLD
        cols = ansatz.sum(axis=0) > SUPPORT_THRESHOLD

        ref_probs = np.abs(ref) ** 2
        total = float(ref_probs.sum())
        support_captured = (
            float(ref_probs[np.ix_(rows, cols)].sum() / total) if total else None
        )

    return {
        "support": support,
        "max_amplitude": float(probs.max()),
        # |<FCI | ansatz>|^2 in the sector: ansatz quality as a wavefunction.
        # None above MAX_REF_VECTOR_DIM or on an externally referenced
        # instance, where no exact vector exists here.
        "fci_overlap": fci_overlap,
        # The ceiling on a run's `captured_weight`: the share of the exact
        # ground state carried by determinants this ansatz can emit at all.
        # Compare a run against this, not against `fci_overlap`.
        "support_captured_weight": support_captured,
        "support_threshold": SUPPORT_THRESHOLD,
        # Characterizes how multi-reference the state is: max_amplitude near 1
        # is the concentrated-distribution regime of arXiv:2501.07231, where
        # extra shots keep re-finding configurations already in the subspace.
        "sector_dimension": int(probs.size),
        "spin_squared": float(np.real(ffsim.spin_square(
            vec.reshape(ffsim.dims(problem.norb, problem.nelec)),
            norb=problem.norb, nelec=problem.nelec))),
    }


def verify_circuit(problem: Problem, qasm: str, vec: np.ndarray) -> float:
    """Overlap between the *reparsed* QASM and the ffsim state vector.

    This deliberately takes the serialized text rather than the in-memory
    circuit, and parses it back. Checking the circuit object would pass on a
    file that ``qasm2.load`` cannot read - which is exactly what happened with
    a ``cp``-containing basis: the state was right, the transpile was lossless,
    and the emitted file still raised on load. Round-tripping the text tests
    the artifact that consumers actually receive.

    It builds a 2^n statevector, so it is size-gated by the caller.
    """
    from qiskit.quantum_info import Statevector

    full = np.asarray(Statevector(qasm2.loads(qasm)).data)
    strings = ffsim.addresses_to_strings(
        np.arange(vec.size), norb=problem.norb, nelec=problem.nelec,
        bitstring_type=ffsim.BitstringType.INT)
    embedded = np.zeros_like(full)
    embedded[np.asarray(strings, dtype=np.int64)] = vec.reshape(-1)
    return float(abs(np.vdot(embedded, full)))


# -- Emission --

def _qubit_hamiltonian(problem: Problem) -> dict:
    """Jordan-Wigner Pauli list, for the existing ``solve_qubit`` consumer.

    Derived, not canonical: the integrals in the sidecar are the source of
    truth and this can be regenerated from them under any mapping. Imported
    lazily so qiskit-nature is only needed when Paulis are actually wanted.
    """
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
    from qiskit_nature.second_q.mappers import JordanWignerMapper

    ham = problem.data.hamiltonian
    op = JordanWignerMapper().map(
        ElectronicEnergy.from_raw_integrals(
            ham.one_body_tensor, ham.two_body_tensor).second_q_op())
    op = (op + SparsePauliOp("I" * op.num_qubits, ham.constant)).simplify()
    return {
        "paulis": [str(p) for p in op.paulis],
        "coeffs_real": op.coeffs.real.tolist(),
        "coeffs_imag": op.coeffs.imag.tolist(),
    }


def _write_reference_vector(problem: Problem, civec: np.ndarray,
                            out_dir: Path) -> Path:
    """Write ``<name>.fciref.npz``: the exact ground state, with its labels.

    The amplitudes alone are not usable by a consumer. A run reports which
    determinants it sampled as *occupation bitmasks* (``SCIState.ci_strs_a``),
    while ``civec`` is indexed by PySCF address, so scoring a subspace means
    matching strings by value. Both label arrays are therefore written next to
    the vector and the alignment never depends on two libraries agreeing about
    determinant ordering at some later date.
    """
    num_alpha, num_beta = problem.nelec
    civec = np.asarray(civec)

    strs_a = fci.cistring.addrs2str(problem.norb, num_alpha,
                                    np.arange(civec.shape[0]))
    strs_b = fci.cistring.addrs2str(problem.norb, num_beta,
                                    np.arange(civec.shape[1]))

    path = out_dir / f"{problem.name}.fciref.npz"
    np.savez_compressed(
        path,
        ci_vector=civec,
        ci_strs_a=np.asarray(strs_a, dtype=np.int64),
        ci_strs_b=np.asarray(strs_b, dtype=np.int64),
        norb=np.array(problem.norb),
        nelec=np.array([num_alpha, num_beta]),
    )
    return path


def write_problem(problem: Problem, circuit: QuantumCircuit, qasm: str, op,
                  energy: float, vec: np.ndarray, refs: dict, stats: dict,
                  spec: Spec, out_dir: Path = OUT_DIR,
                  emit_paulis: bool = True,
                  fidelity: float | None = None,
                  civec: np.ndarray | None = None) -> dict:
    """Write ``<name>.qasm``, ``<name>.integrals.npz`` and ``<name>.ham.json``.

    With ``civec``, also ``<name>.fciref.npz`` - the exact ground state of the
    sector, which is what lets a consumer score a sampled subspace by the
    ground-state weight it spans instead of by its dimension.

    ``energy``, ``vec`` and ``stats`` are None for an instance above
    ``MAX_SECTOR_DIM``, where no sector-space state vector can be formed. The
    sidecar then carries nulls in ``reference.ansatz_energy`` and ``state``
    rather than omitting the keys, so a reader can tell "not measurable at this
    size" from "not present in this schema version".
    """
    if stats is not None and stats["support"] <= 1:
        raise ValueError(
            f"{problem.name}: prepared state has support 1 (collapsed onto a "
            "single configuration); SQD would get a one-state subspace and "
            "could do nothing with it."
        )

    qasm_path = out_dir / f"{problem.name}.qasm"
    qasm_path.write_text(qasm)

    # The integrals are the canonical Hamiltonian. npz rather than JSON so the
    # float64 values round-trip exactly and so the two-body tensor - norb^4
    # entries - does not turn into megabytes of decimal text.
    ham = problem.data.hamiltonian
    npz_path = out_dir / f"{problem.name}.integrals.npz"
    np.savez_compressed(npz_path,
                        one_body_tensor=ham.one_body_tensor,
                        two_body_tensor=ham.two_body_tensor,
                        constant=np.array(ham.constant))

    # The exact ground state, when one was solved and is small enough to ship.
    # Null in the sidecar rather than absent, so a consumer can tell "this
    # instance is too big for weight-based scoring" from "this sidecar predates
    # the field".
    ref_ci_path = (_write_reference_vector(problem, civec, out_dir)
                   if civec is not None else None)

    num_alpha, num_beta = problem.nelec
    entry = {
        "name": problem.name,
        "generator_version": GENERATOR_VERSION,
        "num_qubits": problem.num_qubits,
        "num_electrons": problem.num_electrons,
        # Both spin counts, not just the total. `recover_configurations` and
        # `solve_fermion` postselect on the pair, and the total alone cannot
        # tell a correctly-prepared state from one in the wrong Sz sector.
        "num_alpha": num_alpha,
        "num_beta": num_beta,
        "num_spatial_orbitals": problem.norb,
        "occupied_qubits": problem.occupied,
        "qasm_file": qasm_path.name,
        "integrals_file": npz_path.name,
        # The exact ground-state vector of the sector. Its consumer is
        # `captured_weight`: the share of the true ground state a run's sampled
        # subspace spans, which predicts energy error where the dimensional
        # `subspace_coverage` does not.
        "reference_ci_file": ref_ci_path.name if ref_ci_path else None,
        "reference": {**refs, "ansatz_energy": energy},
        # Null above MAX_SECTOR_DIM: support and max_amplitude are read off the
        # prepared state vector, which cannot be formed at that size. Estimate
        # them by sampling the circuit if they are needed there.
        "state": stats,
        "ansatz": {
            "type": ("lucj_spin_balanced" if problem.metadata["spin"] == 0
                     else "lucj_spin_unbalanced"),
            # Only an FCIDUMP instance can fall back to MP2 and so set this;
            # geometry instances are always CCSD-seeded.
            "source": problem.metadata.get("amplitude_source",
                                           "ccsd_t_amplitudes"),
            "n_reps": spec.n_reps,
            "interaction_pairs": spec.interaction_pairs,
            "polished": spec.polish,
            "polish_maxiter": spec.maxiter if spec.polish else None,
            "num_parameters": int(len(op.to_parameters())),
            "two_qubit_gates": sum(1 for i in circuit.data
                                   if i.operation.num_qubits == 2),
            "depth_compiled": circuit.depth(),
            # None when the instance was too wide to build a 2^n statevector
            # for; 1.0 means the emitted QASM reproduces the ffsim state.
            "circuit_fidelity": fidelity,
        },
        "metadata": problem.metadata,
    }
    if emit_paulis:
        entry["hamiltonian"] = _qubit_hamiltonian(problem)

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
#
# "restarts" is accepted and ignored so catalogues written for the VQE
# generator still load; LUCJ is seeded from CCSD and has nothing to restart.
_PROBLEM_KEYS = {
    "name", "note", "atom", "geometry", "sweep", "basis", "active",
    "charge", "spin", "restarts", "maxiter", "extra",
    "n_reps", "interaction_pairs", "polish",
    "reference_energy", "reference_method", "reference_source",
    "fcidump",
}
# An FCIDUMP already fixes the orbitals, electron count and spin. Any of these
# beside it would be ignored, and an ignored key is a wrong instance.
_FCIDUMP_EXCLUSIVE = {"atom", "geometry", "basis", "charge", "spin", "active"}
_DEFAULT_KEYS = {"basis", "charge", "spin", "restarts", "maxiter",
                 "n_reps", "interaction_pairs", "polish"}
_IGNORED_KEYS = {"restarts"}

_INTERACTION_PAIRS = {"all", "local"}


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
    # Longest key first: with sweep variables `r` and `r2`, substituting `r`
    # first rewrites the `$r` inside `$r2` and leaves a stray digit, so `$r2`
    # renders as "1.02" instead of "2.0".
    for key in sorted(values, key=len, reverse=True):
        node = node.replace(f"${key}", str(values[key]))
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
            f"{name}: give exactly one of 'atom' (a literal geometry string), "
            "'geometry' (a builder) or 'fcidump' (precomputed integrals)"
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

    ignored = (set(defaults) & _IGNORED_KEYS) | {
        k for e in doc["problems"] for k in set(e) & _IGNORED_KEYS}
    if ignored:
        print(f"note: ignoring {sorted(ignored)} - LUCJ is seeded from CCSD "
              "and has no random restarts to budget for.", file=sys.stderr)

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

            def pick(key, fallback):
                return resolved.get(key, defaults.get(key, fallback))

            pairs = pick("interaction_pairs", "all")
            if pairs not in _INTERACTION_PAIRS:
                raise SystemExit(
                    f"{path}: {name}: 'interaction_pairs' must be one of "
                    f"{sorted(_INTERACTION_PAIRS)}, got {pairs!r}")
            # A quoted energy without its provenance is not checkable later,
            # and the two available sources differ in kind - DMRG converged to
            # sub-mHa versus AFQMC with a stochastic error bar - so the
            # attribution is required rather than optional.
            ref_e = resolved.get("reference_energy")
            if ref_e is not None and not resolved.get("reference_method"):
                raise SystemExit(
                    f"{path}: {name}: 'reference_energy' needs a "
                    "'reference_method' (e.g. \"dmrg\", \"afqmc\", \"shci\") "
                    "so the sidecar records what the number is.")
            if ref_e is None and (resolved.get("reference_method")
                                  or resolved.get("reference_source")):
                raise SystemExit(
                    f"{path}: {name}: 'reference_method'/'reference_source' "
                    "given without a 'reference_energy'.")

            # Relative to the catalogue, not the working directory, so the
            # same catalogue builds the same instances wherever it is run from.
            fcidump = resolved.get("fcidump")
            if fcidump is not None:
                if clash := set(resolved) & _FCIDUMP_EXCLUSIVE:
                    raise SystemExit(
                        f"{path}: {name}: 'fcidump' fixes the orbitals, "
                        "electron count and spin, so it cannot be combined "
                        f"with {sorted(clash)}.")
                fcidump = (path.parent / fcidump).resolve()
                if not fcidump.is_file():
                    raise SystemExit(f"{path}: {name}: fcidump not found: {fcidump}")

            try:
                spec = Spec(
                    name=resolved["name"],
                    atom=(None if fcidump is not None
                          else _build_geometry(resolved, resolved["name"])),
                    fcidump=fcidump,
                    basis=pick("basis", "sto3g"),
                    active=_as_active(resolved.get("active")),
                    charge=pick("charge", 0),
                    spin=pick("spin", 0),
                    n_reps=pick("n_reps", DEFAULT_N_REPS),
                    interaction_pairs=pairs,
                    polish=pick("polish", False),
                    maxiter=pick("maxiter", DEFAULT_MAXITER),
                    extra=resolved.get("extra", {}),
                    reference_energy=(float(ref_e) if ref_e is not None
                                      else None),
                    reference_method=resolved.get("reference_method"),
                    reference_source=resolved.get("reference_source"),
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
             max_sector_dim: int = MAX_SECTOR_DIM,
             emit_paulis: bool = True, verify_below: int = 16,
             keep_going: bool = False) -> int:
    """Build every spec. Returns the number that failed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[str, Exception]] = []

    for spec in specs:
        try:
            problem = _build(spec)
            dim = problem.sector_dimension

            # Above the cutoff nothing that needs a sector-space vector can
            # run: not the FCI reference, not the prepared state, not the
            # polish, not the QASM verification. The instance is still fully
            # defined - integrals plus circuit - so it is built on a reduced
            # path and takes its target energy from the catalogue instead.
            # Refusing outright would rule out exactly the sizes where SQD's
            # resource profile becomes interesting; H30 in a minimal basis is
            # 2.4e16 determinants, against the 4e6 of the largest instance
            # that can be solved here.
            external = dim > max_sector_dim
            if external and spec.reference_energy is None:
                raise ValueError(
                    f"sector dimension {dim:,} exceeds the --max-sector-dim "
                    f"limit of {max_sector_dim:,}, so no FCI reference can be "
                    "computed and the instance would have nothing to be "
                    "scored against. Either shrink the active space, or give "
                    "the entry a \"reference_energy\" (with "
                    "\"reference_method\" and \"reference_source\") from DMRG, "
                    "AFQMC, SHCI or the literature."
                )
            if spec.polish and external:
                raise ValueError(
                    f"{spec.name}: 'polish' optimizes against a sector-space "
                    f"state vector, which is {dim:,} amplitudes here. It is "
                    "only available below --max-sector-dim."
                )

            refs, civec = (external_reference_energies(problem, spec) if external
                           else reference_energies(problem))

            # Solved but too large to ship beside the instance. The energy
            # reference stands; only weight-based scoring is given up.
            if civec is not None and dim > MAX_REF_VECTOR_DIM:
                print(f"note: {spec.name}: sector is {dim:,} determinants, "
                      f"above the {MAX_REF_VECTOR_DIM:,} limit for shipping a "
                      "reference CI vector; captured_weight will be "
                      "unavailable for this instance.", file=sys.stderr)
                civec = None

            op = build_ansatz(problem, spec.n_reps, spec.interaction_pairs)

            if external:
                # Every diagnostic below is read off the prepared state vector,
                # so all of them are unavailable here. `support` and
                # `max_amplitude` in particular are the concentration measures
                # the suite uses to predict SQD sampling behaviour - at these
                # sizes they have to be estimated by sampling the circuit
                # rather than computed.
                energy = seeded = vec = stats = fidelity = None
            else:
                energy, vec = ansatz_energy(problem, op)
                seeded = energy
                if spec.polish:
                    op, energy = polish_ansatz(problem, op, spec.n_reps,
                                               spec.interaction_pairs,
                                               spec.maxiter)
                    energy, vec = ansatz_energy(problem, op)

            circuit = build_circuit(problem, op)
            circuit.name = problem.name
            qasm = qasm2.dumps(circuit)
            if not external:
                fidelity = (verify_circuit(problem, qasm, vec)
                            if problem.num_qubits <= verify_below else None)
                if fidelity is not None and fidelity < 1 - 1e-6:
                    raise ValueError(
                        f"emitted QASM does not reproduce the ffsim state "
                        f"(overlap {fidelity:.9f}); the lowering is lossy."
                    )

                stats = state_statistics(problem, vec, civec)
            # The Pauli list is a convenience for the legacy `solve_qubit`
            # consumer, and it costs O(norb^4) strings of 2*norb characters -
            # 234k terms at norb=22, 810k at norb=30, tens of megabytes of
            # JSON. `solve_qubit` cannot run at those widths anyway (it
            # projects a dense operator and applies no symmetry
            # postselection), so above the cutoff it is dead weight and is
            # skipped. The integrals, which are the canonical form, are always
            # written.
            entry = write_problem(problem, circuit, qasm, op, energy, vec, refs,
                                  stats, spec, out_dir,
                                  emit_paulis and not external, fidelity,
                                  civec)

            if external:
                print(f"{spec.name:>22}  n={problem.num_qubits:2d}  "
                      f"ref={refs['fci_energy']:+.6f} "
                      f"({refs['reference_method']})  "
                      f"E=n/a  sector={dim:.3e}  "
                      f"2q={entry['ansatz']['two_qubit_gates']:4d}  "
                      f"[no state vector at this size]", flush=True)
            else:
                err = energy - refs["fci_energy"]
                # The ceiling on any weight-based score of a run on this
                # instance, and the quantity an n_reps ladder trades against
                # circuit fidelity - so it belongs in the generation log next
                # to the gate count it was traded for.
                overlap = stats.get("fci_overlap")
                reachable = stats.get("support_captured_weight")
                overlap_text = ("" if overlap is None
                                else f"  overlap={overlap:.4f}"
                                     f"  reachable={reachable:.4f}")
                print(f"{spec.name:>22}  n={problem.num_qubits:2d}  "
                      f"FCI={refs['fci_energy']:+.6f}  E={energy:+.6f}  "
                      f"err={err * 1000:+8.2f} mHa  "
                      f"(seed {(seeded - refs['fci_energy']) * 1000:+8.2f})  "
                      f"support={stats['support']:4d}/{stats['sector_dimension']:<5d}  "
                      f"2q={entry['ansatz']['two_qubit_gates']:4d}"
                      f"{overlap_text}", flush=True)
        except Exception as exc:  # noqa: BLE001 - reported and re-raised below
            failures.append((spec.name, exc))
            print(f"{spec.name:>22}  FAILED: {exc}", flush=True)
            if not keep_going:
                break

    # Rebuilt from whatever is on disk, so a partial regeneration still leaves
    # the manifest describing the full instance set. Entries written by an
    # older generator are flagged rather than silently mixed in: the previous
    # script stamped no version, so stale instances were indistinguishable.
    manifest = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.ham.json"))]
    stale = [e["name"] for e in manifest
             if e.get("generator_version") != GENERATOR_VERSION]
    (out_dir / "manifest.json").write_text(json.dumps(
        [{k: v for k, v in e.items() if k != "hamiltonian"} for e in manifest],
        indent=2))

    print(f"\n{len(specs) - len(failures)}/{len(specs)} generated; manifest "
          f"lists {len(manifest)} instances in {out_dir}")
    if stale:
        print(f"warning: {len(stale)} manifest entries were not written by "
              f"generator v{GENERATOR_VERSION} and may be stale: "
              f"{', '.join(stale[:6])}{' ...' if len(stale) > 6 else ''}",
              file=sys.stderr)
    if failures:
        print(f"warning: {len(failures)} failed: "
              f"{', '.join(n for n, _ in failures)}", file=sys.stderr)
    return len(failures)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate SQD problem instances (circuit + Hamiltonian) "
                    "with an ffsim LUCJ ansatz.",
        epilog=(
            "Examples:\n"
            "  %(prog)s                          # regenerate the whole catalogue\n"
            "  %(prog)s h4 h2o                   # only names containing h4 or h2o\n"
            "  %(prog)s --list                   # show the catalogue, build nothing\n"
            "  %(prog)s --name hf_n4 --atom 'H 0 0 0; F 0 0 0.917'\n"
            "  %(prog)s --name h2o_tri --atom \"$(cat geom.xyz)\" --active 6,5\n"
            "  %(prog)s --interaction-pairs local --n-reps 6   # hardware-mappable\n"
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
    parser.add_argument("--max-sector-dim", type=int, default=MAX_SECTOR_DIM,
                        help=f"refuse anything whose (na,nb) sector is bigger "
                             f"(default {MAX_SECTOR_DIM:,})")
    parser.add_argument("--no-paulis", action="store_true",
                        help="skip the derived Jordan-Wigner Pauli list; the "
                             "integrals in the .npz are the canonical form")
    parser.add_argument("--verify-below", type=int, default=16, metavar="N",
                        help="check the emitted QASM against the ffsim state "
                             "for instances up to N qubits (default 16); the "
                             "check builds a 2^N statevector")
    parser.add_argument("--keep-going", action="store_true",
                        help="continue after a failed instance instead of stopping")

    ansatz = parser.add_argument_group("ansatz")
    ansatz.add_argument("--n-reps", type=int, default=None,
                        help=f"LUCJ repetitions (default {DEFAULT_N_REPS}); "
                             "more is more accurate and more gates")
    ansatz.add_argument("--interaction-pairs", choices=sorted(_INTERACTION_PAIRS),
                        default=None,
                        help="'local' restricts diagonal-Coulomb terms to "
                             "nearest-neighbour and matched alpha/beta pairs, "
                             "which maps to hardware without SWAPs but costs "
                             "accuracy (default all)")
    ansatz.add_argument("--polish", action="store_true",
                        help="re-optimize the LUCJ parameters against the true "
                             "Hamiltonian. At these sizes the ansatz is "
                             "over-parameterized for its sector, so this "
                             "converges to the exact FCI state and leaves SQD "
                             "nothing to improve; use it only when the input "
                             "should be a near-exact noise baseline")
    ansatz.add_argument("--maxiter", type=int, default=None,
                        help=f"polish iterations (default {DEFAULT_MAXITER})")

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
    ad_hoc.add_argument("--fcidump", type=Path, default=None,
                        help="precomputed integrals instead of --atom; the file "
                             "fixes basis, charge, spin and active space")
    ad_hoc.add_argument("--reference-energy", type=float, default=None,
                        help="external ground-state energy (Hartree), required "
                             "above --max-sector-dim")
    ad_hoc.add_argument("--reference-method", default=None,
                        help="what produced --reference-energy, e.g. dmrg")
    ad_hoc.add_argument("--reference-source", default=None,
                        help="citation for --reference-energy")

    args = parser.parse_args(argv)

    if args.atom and args.fcidump:
        parser.error("--atom and --fcidump are alternatives; give one")
    if args.reference_energy is not None and not args.reference_method:
        parser.error("--reference-energy needs --reference-method")

    if args.fcidump:
        if not args.fcidump.is_file():
            parser.error(f"fcidump not found: {args.fcidump}")
        specs = [Spec(
            name=args.name or args.fcidump.stem,
            fcidump=args.fcidump.resolve(),
            n_reps=args.n_reps or DEFAULT_N_REPS,
            interaction_pairs=args.interaction_pairs or "all",
            polish=args.polish,
            maxiter=args.maxiter or DEFAULT_MAXITER,
            extra={"family": "ad_hoc"},
            reference_energy=args.reference_energy,
            reference_method=args.reference_method,
            reference_source=args.reference_source,
        )]
    elif args.atom:
        specs = [Spec(
            name=args.name or "".join(args.atom.split()[0::4]).lower() or "ad_hoc",
            atom=args.atom,
            basis=args.basis,
            active=args.active,
            charge=args.charge,
            spin=args.spin,
            n_reps=args.n_reps or DEFAULT_N_REPS,
            interaction_pairs=args.interaction_pairs or "all",
            polish=args.polish,
            maxiter=args.maxiter or DEFAULT_MAXITER,
            extra={"family": "ad_hoc"},
        )]
    else:
        specs = load_catalogue(args.catalogue)
        if args.filters:
            specs = [s for s in specs if any(k in s.name for k in args.filters)]
            if not specs:
                raise SystemExit(f"no catalogue entry matches {args.filters}")

    # Command-line ansatz flags override the catalogue when given, so a whole
    # suite can be rebuilt at a different depth without editing the JSON.
    for spec in specs:
        if args.n_reps is not None:
            spec.n_reps = args.n_reps
        if args.interaction_pairs is not None:
            spec.interaction_pairs = args.interaction_pairs
        if args.maxiter is not None:
            spec.maxiter = args.maxiter
        if args.polish:
            spec.polish = True

    if args.list:
        for s in specs:
            system = (f"fcidump={s.fcidump.name}" if s.fcidump is not None
                      else f"charge={s.charge:+d} spin={s.spin} "
                           f"basis={s.basis} active={_active_to_json(s.active)}")
            print(f"{s.name:>22}  {system} "
                  f"n_reps={s.n_reps} pairs={s.interaction_pairs} "
                  f"polish={s.polish}")
        return

    failed = generate(specs, out_dir=args.out_dir,
                      max_sector_dim=args.max_sector_dim,
                      emit_paulis=not args.no_paulis,
                      verify_below=args.verify_below,
                      keep_going=args.keep_going)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
