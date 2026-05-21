#!/usr/bin/env python3
"""
Join py-spy speedscope output with a ResourceProfiler CSV.

Bins py-spy's per-sample stack data into the same time windows as the
resource CSV and emits two files:

  1. merged CSV — one row per resource window, with extra columns:
        pyspy_samples, top1_func, top1_share, top2_func, top2_share, ...
     so you can see which functions dominated each row's resource metrics.

  2. per-function CSV — for each attributed function: total samples,
     sample-share, and a sample-count-weighted mean of every resource
     metric. This is the "averaged across the time this function ran,
     what was the bandwidth/IPC/etc." view.

Recording py-spy
----------------
Start py-spy in speedscope mode against the same PID the resource
profiler is sampling:

    py-spy record --pid <PID> --rate 100 --native --idle \\
        --format speedscope -o trace.json

`--format raw` will NOT work here — it's pre-aggregated and has no
timestamps. `--native` is recommended so numpy / C-extension hot paths
aren't hidden behind a Python wrapper. `--idle` keeps sleeping threads
in the trace so I/O-bound windows aren't misattributed.

Alignment
---------
--offset is (py-spy start time) - (resource profiler start time), in
seconds. Leave it at 0 if you started both within the same script /
roughly together. If most windows come back with 0 samples, your
offset is probably wrong — the script will warn and print both time
ranges so you can fix it.

Example
-------
    python join_pyspy.py \\
        --resource profiles/pna_run0_err100_obs100.csv \\
        --speedscope trace.json \\
        --exclude-pattern 'site-packages|/usr/lib' \\
        --merged-out  merged.csv \\
        --per-func-out per_func.csv
"""

import argparse
import bisect
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


SPEEDSCOPE_UNIT_SCALE = {
    "seconds":      1.0,
    "milliseconds": 1e-3,
    "microseconds": 1e-6,
    "nanoseconds":  1e-9,
}


def parse_speedscope(path: Path):
    """Return (samples, frames) where samples is a list of (t_seconds, stack)."""
    data = json.loads(path.read_text())
    frames = data["shared"]["frames"]
    profile = data["profiles"][0]
    unit = profile.get("unit", "seconds")
    scale = SPEEDSCOPE_UNIT_SCALE.get(unit)
    if scale is None:
        raise ValueError(f"unknown speedscope time unit: {unit!r}")

    stacks  = profile["samples"]
    weights = profile["weights"]
    if len(stacks) != len(weights):
        raise ValueError("speedscope samples/weights length mismatch")

    out, cum = [], 0.0
    for stack, w in zip(stacks, weights):
        cum += w * scale
        out.append((cum, stack))
    return out, frames


def format_frame(f: dict) -> str:
    name = f.get("name", "?")
    file = f.get("file") or ""
    line = f.get("line")
    if not file:
        return name
    short = Path(file).name
    return f"{name} ({short}:{line})" if line else f"{name} ({short})"


def attribute(stack, frames, exclude_re) -> str:
    """Pick the function to charge this sample to.

    Speedscope stacks are root-first, so the leaf is the last element.
    Walk leaf -> root and return the first frame whose file path does
    NOT match exclude_re. If everything is filtered, fall back to the
    raw leaf so the sample isn't dropped.
    """
    if not stack:
        return "<empty>"
    if exclude_re is None:
        return format_frame(frames[stack[-1]])
    for idx in reversed(stack):
        f = frames[idx]
        if not exclude_re.search(f.get("file") or ""):
            return format_frame(f)
    return format_frame(frames[stack[-1]])


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--resource", required=True, type=Path,
                    help="ResourceProfiler CSV (must have an elapsed_s column)")
    ap.add_argument("--speedscope", required=True, type=Path,
                    help="py-spy --format speedscope output (JSON)")
    ap.add_argument("--offset", type=float, default=0.0,
                    help="(py-spy start) - (resource start), in seconds")
    ap.add_argument("--top-n", type=int, default=3,
                    help="number of dominant functions to record per window")
    ap.add_argument("--exclude-pattern", default=None,
                    help="regex on frame file path; matching frames are walked "
                         "past during attribution (e.g. 'site-packages|/usr/lib')")
    ap.add_argument("--min-share", type=float, default=0.0,
                    help="drop per-function rows whose sample_share is below this")
    ap.add_argument("--merged-out",   type=Path, default=Path("merged.csv"))
    ap.add_argument("--per-func-out", type=Path, default=Path("per_func.csv"))
    return ap.parse_args()


def main():
    args = parse_args()

    df = pd.read_csv(args.resource)
    if "elapsed_s" not in df.columns:
        sys.exit("resource CSV is missing the elapsed_s column")
    if len(df) < 2:
        sys.exit("need at least 2 rows in resource CSV to infer window width")

    dt = float(df["elapsed_s"].diff().dropna().median())
    if dt <= 0:
        sys.exit(f"non-positive inferred window width: dt={dt}")

    samples, frames = parse_speedscope(args.speedscope)
    if not samples:
        sys.exit("speedscope file contained no samples")

    exclude_re = re.compile(args.exclude_pattern) if args.exclude_pattern else None
    attributed = [(t - args.offset, attribute(stack, frames, exclude_re))
                  for t, stack in samples]
    attributed.sort(key=lambda x: x[0])
    times = [t for t, _ in attributed]
    funcs = [f for _, f in attributed]

    metric_cols = [c for c in df.columns if c not in ("timestamp", "elapsed_s")]

    func_counts: Counter = Counter()
    func_sum: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    func_w:   dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    rows_out = []
    for _, row in df.iterrows():
        t0 = float(row["elapsed_s"])
        t1 = t0 + dt
        lo = bisect.bisect_left(times, t0)
        hi = bisect.bisect_left(times, t1)
        counts = Counter(funcs[lo:hi])
        total  = sum(counts.values())

        rec = row.to_dict()
        rec["pyspy_samples"] = total
        for k in range(1, args.top_n + 1):
            rec[f"top{k}_func"]  = ""
            rec[f"top{k}_share"] = 0.0
        for k, (fname, c) in enumerate(counts.most_common(args.top_n), start=1):
            rec[f"top{k}_func"]  = fname
            rec[f"top{k}_share"] = c / total
        rows_out.append(rec)

        if total == 0:
            continue
        for fname, c in counts.items():
            func_counts[fname] += c
            for m in metric_cols:
                v = row[m]
                if pd.isna(v):
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                func_sum[fname][m] += fv * c
                func_w[fname][m]   += c

    pd.DataFrame(rows_out).to_csv(args.merged_out, index=False)

    total_samples = sum(func_counts.values())
    per_func = []
    for fname, n in func_counts.most_common():
        share = n / total_samples if total_samples else 0.0
        if share < args.min_share:
            continue
        row = {"function": fname, "samples": n, "sample_share": share}
        for m in metric_cols:
            w = func_w[fname][m]
            if w > 0:
                row[m] = func_sum[fname][m] / w
        per_func.append(row)
    pd.DataFrame(per_func).to_csv(args.per_func_out, index=False)

    # Diagnostics
    zero = sum(1 for r in rows_out if r["pyspy_samples"] == 0)
    print(
        f"window dt={dt:.3f}s  resource_rows={len(df)}  "
        f"pyspy_samples={len(samples)}  unique_funcs={len(func_counts)}",
        file=sys.stderr,
    )
    print(
        f"py-spy range: [{times[0]:.2f}, {times[-1]:.2f}]s  "
        f"resource range: [{df['elapsed_s'].min():.2f}, {df['elapsed_s'].max():.2f}]s",
        file=sys.stderr,
    )
    if zero and zero / len(rows_out) > 0.5:
        print(
            f"WARNING: {zero}/{len(rows_out)} windows had 0 py-spy samples — "
            f"check --offset (currently {args.offset})",
            file=sys.stderr,
        )
    print(f"wrote {args.merged_out} and {args.per_func_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
