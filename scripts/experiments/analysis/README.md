# SQD sweep analysis

The code behind the **"400 of 4096"** analysis of `out/sweep_20260819_123222` —
the finding that, for that sweep, the measured distribution is statistically
indistinguishable from a maximally mixed state, and SQD's exact energies follow
from the sector being small enough to enumerate by random sampling.

Report: <https://claude.ai/code/artifact/8b84095c-01a9-4b98-b3df-96d4e6abd2f3>

The report states the conclusions; this directory is how they were derived, so a
new sweep can be checked against the same null rather than re-argued from
scratch.

```bash
python scripts/experiments/analysis/sqd_null_tests.py \
    scripts/experiments/out/sweep_20260819_123222
```

Needs `numpy`, `pandas` and `scipy`. Both scripts take a sweep directory — the
thing `sqd_shot_sweep.sh` writes, with one batch per shot budget.

---

## Files

| File | What it does |
|---|---|
| `sweep_data.py` | Loads a sweep into one DataFrame and attaches what the summary CSV omits — chiefly `captured_weight`, the share of the reference ground state each run's subspace spans. |
| `sqd_null_tests.py` | Runs the seven checks below and prints them. This is the one to run against a new sweep. |
| `sqd_report_data.py` | Reshapes the sweep into the plot geometry the report page embeds (`chart.json`, `chart2.json`). No statistics of its own. |

## The seven checks

Each depends on the one before it, so read them in order. Values in brackets are
what `sweep_20260819_123222` returned.

1. **Does the qubit patch move survival?** ANOVA across arms plus the hardware
   gap the patches were selected for. *[70× gap in 2-qubit error, 1.06× in
   survival, p = 0.42]*
2. **Is there coherence left to preserve?** Expected success probability is the
   ceiling on any coherent signal. *[1.2e-4 on the best patch — the layout
   comparison is a comparison of two zeroes]*
3. **Does survival sit at the mixed baseline?** Exact binomial test against
   `|sector| / 2**n_qubits`, and the enrichment ratio over it. *[9.449% vs a
   9.766% baseline; enrichment 0.968×]*
4. **Are the survivors uniform within the sector?** Distinct-determinant counts
   against the parameter-free coupon-collector curve. *[r² = 0.992, MAPE 3.9%]*
5. **Does importance predict sampling?** Collection rate of each alpha string
   against the weight it carries in the reference ground state. *[Spearman
   +0.012, p = 0.96 — none]*
6. **Do the exact energies come from the sector being small?** The coupon
   threshold, saturation by budget, and what happens to runs that miss the
   dominant determinant. *[all 20 strings by ~368 shots; 3 misses observed
   against 4.17 expected]*
7. **Confounds.** Batch order against shot count. *[fully confounded in this
   sweep — batches ran in ascending order]*

Check 5 is the sharpest of the six, because it uses all 20 strings rather than
the handful of runs that happened to miss one.

## Which figure comes from where

`sqd_report_data.py` writes two JSON files:

- **`chart.json`** — figure 2 (survival vs budget), 4 (coupon collection),
  8 (error vs both subspace-quality measures), and the sweep table.
- **`chart2.json`** — figure 1 (worst/best spread collapse), 3 (per-run
  deviation from the null), 5 (importance vs collection), 6 (ground-state
  concentration, including the 20×20 amplitude heatmap), 7 (alpha-string
  collection).

## Assumptions worth knowing

- **A reference state has to exist.** `reference_weights` now reads
  `experiments/sqd/<instance>.fciref.npz`, shipped with every generator-v3
  instance whose sector is under `MAX_REF_VECTOR_DIM`. It falls back to lifting
  the eigenvector out of a saturated run for older instances, and raises only
  when neither is available — regenerating the instance is the fix.
- **The subspace is spin-symmetrised.** Each kept sample donates one alpha and
  one beta string to a shared pool, so the dimension is the square of how many
  distinct strings have been seen. Checks 5 and 6 count `2 * kept` draws for
  that reason; a non-symmetrised pipeline would need the factor removed.
- **Uniformity is tested indirectly** *in sweeps taken before this was fixed*.
  Checks 4 and 5 work from `kept`, `unique_kept` and the recovered `ci_strs`
  rather than a direct goodness-of-fit. Sweeps from now on retain every shot in
  `samples.npz`, so the stronger test is available:

  ```python
  d = np.load(run_dir / "samples.npz")
  bits = np.unpackbits(d["packed_bits"], axis=1,
                       count=int(d["num_qubits"])).astype(bool)
  ```
- **The `state` block in each result JSON describes the reference wavefunction,
  not the run.** It is byte-identical across all 72 files in this sweep. It
  looks like a per-run diagnostic and is not one.

## Open items from the report

All five recommendations are now implemented, and acting on the second one
turned up an error in how it was stated. Status:

1. **Raise circuit ESP off the floor** — done, via an `n_reps` ladder in the
   catalogue (`h6_nr{1,2,4}_r1.00_n12`, `h10_local_nr{1,2,4}_r0.95_n20`) plus
   `--optimization-level`. Measured against `fake_fez` on the best patch:

   | config | ESP |
   |---|---|
   | `h6_nr4`, opt 0 — *the 19 Aug sweep* | 1.4e-4 |
   | `h6_nr1`, opt 3 | 0.127 |
   | `h10_local_nr1`, opt 3 | 0.019 |
   | `h10_local_nr2` / `nr4`, opt 3 | underflows to 0 |

   The depth cut is close to free: `state.fci_overlap` — the ceiling on
   captured weight — moves only 0.890 → 0.869 across the h10 ladder while
   two-qubit gates fall 1760 → 576.

2. **Move to a sector random sampling cannot enumerate** — done, but *h10 does
   not achieve this and neither does cr2*. The report's criterion is the sector
   dimension; the right one is the **alpha-string count** `C(norb, n_alpha)`.
   The subspace is spin-symmetrised, so its dimension is the square of the
   strings collected, and the coupon problem runs over strings. h10 has 63,504
   determinants and only 252 strings, which uniform draws exhaust in ~770 kept
   samples ≈ **12,700 shots** — verified directly by running the control arm,
   which reaches 99.2% coverage and exact FCI at 10,000 shots. Picking by
   sector dimension overestimates resistance by a square root.

   | instance | sector | strings | shots to exhaust |
   |---|---|---|---|
   | h6 | 400 | 20 | 368 |
   | h10 | 63,504 | 252 | 12,700 |
   | h12 / cr2 | 853,776 | 924 | 67,000 |
   | h2o_8e12o_631g_n24 | 245,025 | 495 | 115,000 |
   | n2_10e14o_631g_n28 | 4,008,004 | 2,002 | 548,000 |

   Practically this makes `h10_local_nr1` the instance to run: it is the only
   point with both a non-floor ESP and a usable window, and the window is
   "stay under ~12,700 shots", which the control arm reports per sweep.

3. **Enrichment over `|sector| / 2**n`** — done. `random_baseline` and
   `survival_enrichment` are columns in the summary CSV, computed in
   `postselect_and_solve` so every arm gets them, and the per-instance log
   prints enrichment next to survival.

4. **Spanned ground-state weight instead of `subspace_coverage`** — done.
   Generator v3 ships `<name>.fciref.npz`, the exact ground state of the
   sector, and `captured_weight` / `unspanned_weight` /
   `dominant_determinant_captured` are per-run columns.
   `state.fci_overlap` records the ceiling they are read against.
   `reference_weights` above now prefers the shipped vector and only falls back
   to bootstrapping from a saturated run — which matters because a
   well-designed sweep no longer saturates, and the fallback raised in exactly
   that case. `subspace_coverage` is retained for continuity with older sweeps.

5. **Classical uniform-sampling arm** — done, as
   `qem_profiler.techniques.sqd.uniform`, selected with `--layouts uniform`.
   It runs no circuit and shares postselection, solver, spin constraint and
   every metric with the hardware path, so a null is a null by construction.
   Two modes: `full` (uniform over 2^n, reproduces survival too) and `sector`
   (in-sector only, for matched-`kept` comparisons).

Also from the report's caveats:

- **Batch order** is randomised by `sqd_shot_sweep.sh` (`ORDER`, `SEED`,
  recorded in `sweep_order.json`), and every run records `started_at`, so the
  shot/wall-clock confound can be both broken and tested.
- **Per-shot bitstrings are retained** as `samples.npz` (packed, a few KB per
  run), so uniformity gets a direct goodness-of-fit test rather than the
  indirect argument through `kept` / `unique_kept` / `ci_strs`.
