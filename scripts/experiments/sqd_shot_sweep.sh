#!/usr/bin/env bash
#
# SQD shot-budget sweep: run sqd_layout_exp.py once per sampling budget.
#
# The experiment answers "which qubits" at a fixed budget. This wraps it to
# answer the other question - how much of the surviving-sample problem is just
# undersampling - by holding everything else constant and moving only
# --sqd-shots. The batches land side by side under one sweep directory so
# scripts/plot_sqd_shots.py can trace each metric up the budget axis.
#
# Every argument is forwarded verbatim to sqd_layout_exp.py, so this is a drop
# in replacement for calling it directly:
#
#     scripts/experiments/sqd_shot_sweep.sh --fake --backend-name fake_torino
#     scripts/experiments/sqd_shot_sweep.sh --repeats 3 --layouts best worst
#
# Knobs that belong to the sweep itself, not to a run, come from the
# environment so they cannot collide with the experiment's own flags:
#
#     SHOTS="100 500 2000"   the budgets to sweep (default: the eight below)
#     OUT=out                where the sweep directory is created
#     PYTHON=.venv/bin/python  interpreter to run the experiment with
#     SEED=42                shuffle seed for the batch order (see below)
#     ORDER=shuffled         "shuffled" (default) or "ascending"
#
# --sqd-shots is appended after your arguments and therefore always wins; pass
# your own --output-dir to override where batches are written.
#
# Batch order is randomised by default, and this matters more than it looks.
# The 19 Aug 2026 sweep ran its budgets in ascending order over 20 minutes,
# which left shot count perfectly confounded with wall-clock time: the one
# apparent shot effect in the data - a -0.55 pt per batch drift in the `best`
# arm, p = 0.0002 - is equally consistent with calibration drift on the device,
# and nothing in that dataset can separate the two. Shuffling costs nothing and
# makes the shot axis interpretable. The realised order and its seed are
# written to `sweep_order.json` so a sweep can be replayed exactly.

set -u -o pipefail

SHOTS="${SHOTS:-100 200 500 750 1000 1500 2000 3000}"
OUT="${OUT:-out}"
PYTHON="${PYTHON:-python}"
SEED="${SEED:-$RANDOM}"
ORDER="${ORDER:-shuffled}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/sqd_layout_exp.py"

if [[ ! -f "$exp" ]]; then
    echo "error: cannot find $exp" >&2
    exit 1
fi

# One directory per sweep, so a second sweep does not silently merge into the
# first one's budgets when the plotting script scans the tree.
sweep_dir="$OUT/sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$sweep_dir"

read -r -a budgets <<< "$SHOTS"

case "$ORDER" in
    shuffled)
        # Seeded through awk rather than `shuf --random-source`, whose seeding
        # behaviour differs between coreutils versions - a sweep that cannot be
        # replayed on another machine is not much of a record.
        read -r -a budgets <<< "$(
            printf '%s\n' "${budgets[@]}" \
            | awk -v seed="$SEED" 'BEGIN{srand(seed)} {printf "%.17f %s\n", rand(), $0}' \
            | sort -k1,1n | cut -d" " -f2- | tr "\n" " "
        )"
        ;;
    ascending)
        ;;
    *)
        echo "error: ORDER must be 'shuffled' or 'ascending', got '$ORDER'" >&2
        exit 2
        ;;
esac

echo "Sweeping ${#budgets[@]} budget(s): ${budgets[*]}"
echo "Order:   $ORDER (seed $SEED)"
echo "Output:  $sweep_dir"
echo

# Written before the first batch, so an interrupted sweep still records what it
# intended to do and in which order.
{
    printf '{\n'
    printf '  "order": "%s",\n' "$ORDER"
    printf '  "seed": %s,\n' "$SEED"
    printf '  "requested_budgets": [%s],\n' "$(printf '%s, ' "${budgets[@]}" | sed 's/, $//')"
    printf '  "started_at": "%s"\n' "$(date -Is)"
    printf '}\n'
} > "$sweep_dir/sweep_order.json"

failed=()
started=$(date +%s)

for shots in "${budgets[@]}"; do
    echo "==> $shots shots"

    # --output-dir first so a user-supplied one overrides it; --sqd-shots last
    # so the sweep's budget always beats a stray --sqd-shots in "$@".
    if "$PYTHON" "$exp" --output-dir "$sweep_dir" "$@" --sqd-shots "$shots"; then
        echo "    ok"
    else
        status=$?
        echo "    FAILED (exit $status) - continuing with the next budget" >&2
        failed+=("$shots")
    fi

    echo
done

elapsed=$(( $(date +%s) - started ))
printf 'Sweep finished in %dm%02ds.\n' $(( elapsed / 60 )) $(( elapsed % 60 ))

if (( ${#failed[@]} )); then
    echo "Budgets that failed: ${failed[*]}" >&2
fi

echo
echo "Plot it with:"
echo "    $PYTHON scripts/plot_sqd_shots.py $sweep_dir -o figures/"

# A partial sweep is still plottable, but the caller should know it was partial.
(( ${#failed[@]} )) && exit 1
exit 0
