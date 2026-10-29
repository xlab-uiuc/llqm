#!/usr/bin/env bash
#
# SQD classical sweep: replay cached executions over shot budgets and
# configuration-recovery batch sizes, one fresh Python process per run.
#
# The quantum half is run once, by sqd_gen_cache.py. This sweeps the classical
# half over it: each (shots, batch size, repeat) is a separate invocation of
#
#     motivational_exp.py --load-sqd-execution <cache> --sqd-shots <shots> \
#         --config-recovery --recovery-samples-per-batch <batch>
#
# so no run inherits another's warm caches, JIT state or heap. --sqd-shots
# replays the first N shots of each cache, so the budgets are nested subsets of
# one execution and device drift stays off the shot axis.
#
# Every argument is forwarded to motivational_exp.py; the cache directory is the
# one required one:
#
#     scripts/experiments/sqd_replay_sweep.sh \
#         --load-sqd-execution out/sqd_cache/20261029_120000 --instances h10_r0.95
#
# Sweep knobs come from the environment:
#
#     SHOTS="1000 2000 4096"   budgets to replay (each must fit in the caches)
#     BATCHES="100 300 all"    --recovery-samples-per-batch values; "all" leaves
#                              it unset, so every recovered configuration is solved
#     LAYOUTS="best worst default"  one process per layout; "all" replays every
#                              cache in one process (needed for caches from
#                              --save-sqd-execution, which record no layout)
#     REPEATS=3                processes per (shots, batch, layout) point
#     OUT=out                  where the sweep directory is created
#     PYTHON=python            interpreter to run the experiment with
#     SEED=42                  shuffle seed for the run order
#     ORDER=shuffled           "shuffled" (default) or "ascending"
#
# The order is shuffled for the same reason as in sqd_shot_sweep.sh: running
# budgets in ascending order confounds them with wall-clock time - here with the
# machine's thermal and frequency state rather than device calibration. The
# realised order is written to sweep_order.json.

set -u -o pipefail

SHOTS="${SHOTS:-1000 2000 4096}"
BATCHES="${BATCHES:-100 300 all}"
LAYOUTS="${LAYOUTS:-best worst default}"
REPEATS="${REPEATS:-3}"
OUT="${OUT:-out}"
PYTHON="${PYTHON:-python}"
SEED="${SEED:-$RANDOM}"
ORDER="${ORDER:-shuffled}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exp="$here/motivational_exp.py"

if [[ " $* " != *" --load-sqd-execution "* ]]; then
    echo "error: pass --load-sqd-execution <cache dir> (made by sqd_gen_cache.py)" >&2
    exit 2
fi

sweep_dir="$OUT/replay_sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$sweep_dir"

# Every (shots, batch, layout, repeat) point, one per line.
points=()
for shots in $SHOTS; do
    for batch in $BATCHES; do
        for layout in $LAYOUTS; do
            for r in $(seq 1 "$REPEATS"); do
                points+=("$shots $batch $layout $r")
            done
        done
    done
done

case "$ORDER" in
    shuffled)
        # Seeded through awk, as in sqd_shot_sweep.sh, so the order replays
        # across coreutils versions.
        mapfile -t points < <(
            printf '%s\n' "${points[@]}" \
            | awk -v seed="$SEED" 'BEGIN{srand(seed)} {printf "%.17f %s\n", rand(), $0}' \
            | sort -k1,1n | cut -d" " -f2-
        )
        ;;
    ascending)
        ;;
    *)
        echo "error: ORDER must be 'shuffled' or 'ascending', got '$ORDER'" >&2
        exit 2
        ;;
esac

echo "Replaying ${#points[@]} run(s): shots {$SHOTS} x batch {$BATCHES} x layout {$LAYOUTS} x $REPEATS repeat(s)"
echo "Order:   $ORDER (seed $SEED)"
echo "Output:  $sweep_dir"
echo

{
    printf '{\n'
    printf '  "order": "%s",\n' "$ORDER"
    printf '  "seed": %s,\n' "$SEED"
    printf '  "args": "%s",\n' "$*"
    printf '  "points": [%s],\n' "$(printf '"%s", ' "${points[@]}" | sed 's/, $//')"
    printf '  "started_at": "%s"\n' "$(date -Is)"
    printf '}\n'
} > "$sweep_dir/sweep_order.json"

failed=()
started=$(date +%s)

for point in "${points[@]}"; do
    read -r shots batch layout r <<< "$point"
    echo "==> $shots shots, batch $batch, layout $layout, repeat $r"

    batch_args=()
    [[ $batch != all ]] && batch_args=(--recovery-samples-per-batch "$batch")
    layout_args=()
    [[ $layout != all ]] && layout_args=(--sqd-layouts "$layout")

    # Sweep flags last, so they beat any stray copy in "$@".
    if "$PYTHON" "$exp" --path-file "" --output-dir "$sweep_dir/shots${shots}_batch${batch}_${layout}/r${r}" \
            "$@" --sqd-shots "$shots" --config-recovery "${batch_args[@]}" "${layout_args[@]}"; then
        echo "    ok"
    else
        status=$?
        echo "    FAILED (exit $status) - continuing" >&2
        failed+=("$point")
    fi
done

elapsed=$(( $(date +%s) - started ))
printf 'Sweep finished in %dm%02ds.\n' $(( elapsed / 60 )) $(( elapsed % 60 ))

if (( ${#failed[@]} )); then
    printf 'Points that failed: %s\n' "${failed[@]}" >&2
    exit 1
fi
exit 0
