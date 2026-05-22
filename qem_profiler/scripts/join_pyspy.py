#!/usr/bin/env python3
"""
Join py-spy speedscope output with one or many ResourceProfiler CSVs.

Each ResourceProfiler CSV records absolute wall-clock times in its
'timestamp' column. py-spy buffers samples in memory and writes the
speedscope JSON in one shot at shutdown, so the file's mtime is
approximately the end of the last sample — subtracting the trace's
total duration gives py-spy's absolute start time. From there, each
CSV's correct offset into the trace is just
(csv_first_timestamp - pyspy_start). This means a single py-spy run
that spans many sub-experiments can be sliced against every CSV
without any manual alignment.

Recording py-spy
----------------
    py-spy record --pid <PID> --rate 100 --native --idle \\
        --format speedscope -o trace.json

`--format raw` won't work — it's pre-aggregated and timestampless.
`--native` is recommended so numpy / C-extension hot paths aren't
hidden under a Python wrapper. `--idle` keeps sleeping threads in the
trace so I/O-bound windows aren't misattributed.

Single CSV
----------
    python join_pyspy.py \\
        --resource pdata/<ts>/pna_run0_err100_obs100.csv \\
        --speedscope trace.json \\
        --exclude-pattern 'site-packages|/usr/lib'

Outputs go alongside the CSV as <name>.merged.csv and
<name>.per_func.csv unless --merged-out / --per-func-out override.

Batch (one trace, many sub-experiment CSVs)
-------------------------------------------
    python join_pyspy.py \\
        --resource-dir pdata/<ts>/ \\
        --speedscope trace.json \\
        --exclude-pattern 'site-packages|/usr/lib'

Every *.csv in the directory containing a 'timestamp' + 'elapsed_s'
column is processed. Outputs are written alongside each input.

Pinning py-spy's start time
---------------------------
By default the start is derived from the speedscope file's mtime minus
the trace duration. If you moved the JSON, ran py-spy in a container
with a skewed clock, or just want certainty, pass
--pyspy-start <ISO timestamp> to override.
"""

import argparse
import bisect
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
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


def derive_pyspy_start(speedscope_path: Path, total_duration: float) -> datetime:
    """py-spy writes the full speedscope JSON at shutdown, so file mtime
    ≈ end of the last sample. Start ≈ mtime - duration."""
    end = datetime.fromtimestamp(speedscope_path.stat().st_mtime)
    return end - timedelta(seconds=total_duration)


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--resource", type=Path,
                     help="single ResourceProfiler CSV (must have elapsed_s + timestamp)")
    src.add_argument("--resource-dir", type=Path,
                     help="directory of ResourceProfiler CSVs; all are processed")
    ap.add_argument("--speedscope", required=True, type=Path,
                    help="py-spy --format speedscope output (JSON)")
    ap.add_argument("--pyspy-start", default=None,
                    help="override py-spy's absolute start time (ISO 8601). "
                         "If omitted, derived from the speedscope file's mtime "
                         "minus its total duration.")
    ap.add_argument("--offset", type=float, default=None,
                    help="(single-CSV mode only) force a fixed offset in seconds; "
                         "skips auto-derivation from absolute timestamps")
    ap.add_argument("--top-n", type=int, default=3,
                    help="number of dominant functions to record per window")
    ap.add_argument("--exclude-pattern", default=None,
                    help="regex on frame file path; matching frames are walked "
                         "past during attribution (e.g. 'site-packages|/usr/lib')")
    ap.add_argument("--min-share", type=float, default=0.0,
                    help="drop per-function rows whose sample_share is below this")
    ap.add_argument("--merged-out",   type=Path, default=None,
                    help="(single-CSV mode) output path for merged CSV; "
                         "defaults to <input>.merged.csv alongside the source")
    ap.add_argument("--per-func-out", type=Path, default=None,
                    help="(single-CSV mode) output path for per-function CSV; "
                         "defaults to <input>.per_func.csv alongside the source")
    return ap.parse_args()


def process_csv(
    resource_path: Path,
    df: pd.DataFrame,
    *,
    times: list[float],
    funcs: list[str],
    offset: float,
    top_n: int,
    min_share: float,
    merged_out: Path,
    per_func_out: Path,
):
    """Slice the (already attributed + sorted) py-spy samples against one CSV.

    `offset` is the py-spy-relative time at which the CSV's elapsed_s=0
    occurs, i.e. (csv_first_timestamp - pyspy_start) in seconds.
    """
    dt = float(df["elapsed_s"].diff().dropna().median())
    if dt <= 0:
        print(f"[{resource_path.name}] skipping: non-positive window width dt={dt}",
              file=sys.stderr)
        return

    metric_cols = [c for c in df.columns if c not in ("timestamp", "elapsed_s")]

    func_counts: Counter = Counter()
    func_sum: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    func_w:   dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    rows_out = []
    for _, row in df.iterrows():
        t0 = float(row["elapsed_s"]) + offset
        t1 = t0 + dt
        lo = bisect.bisect_left(times, t0)
        hi = bisect.bisect_left(times, t1)
        counts = Counter(funcs[lo:hi])
        total  = sum(counts.values())

        rec = row.to_dict()
        rec["pyspy_samples"] = total
        for k in range(1, top_n + 1):
            rec[f"top{k}_func"]  = ""
            rec[f"top{k}_share"] = 0.0
        for k, (fname, c) in enumerate(counts.most_common(top_n), start=1):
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

    pd.DataFrame(rows_out).to_csv(merged_out, index=False)

    total_samples = sum(func_counts.values())
    per_func = []
    for fname, n in func_counts.most_common():
        share = n / total_samples if total_samples else 0.0
        if share < min_share:
            continue
        row = {"function": fname, "samples": n, "sample_share": share}
        for m in metric_cols:
            w = func_w[fname][m]
            if w > 0:
                row[m] = func_sum[fname][m] / w
        per_func.append(row)
    pd.DataFrame(per_func).to_csv(per_func_out, index=False)

    zero = sum(1 for r in rows_out if r["pyspy_samples"] == 0)
    csv_t0 = df["elapsed_s"].min() + offset
    csv_t1 = df["elapsed_s"].max() + offset
    print(
        f"[{resource_path.name}] dt={dt:.3f}s  offset={offset:+.3f}s  "
        f"rows={len(df)}  samples_covered={total_samples}  "
        f"unique_funcs={len(func_counts)}",
        file=sys.stderr,
    )
    print(
        f"   csv→pyspy time range: [{csv_t0:.2f}, {csv_t1:.2f}]s  "
        f"(py-spy trace: [{times[0]:.2f}, {times[-1]:.2f}]s)",
        file=sys.stderr,
    )
    if rows_out and zero / len(rows_out) > 0.5:
        print(
            f"   WARNING: {zero}/{len(rows_out)} windows had 0 py-spy samples — "
            "trace and CSV may not overlap; pass --pyspy-start to fix",
            file=sys.stderr,
        )
    print(f"   wrote {merged_out} and {per_func_out}", file=sys.stderr)


def main():
    args = parse_args()

    samples, frames = parse_speedscope(args.speedscope)
    if not samples:
        sys.exit("speedscope file contained no samples")
    trace_duration = samples[-1][0]

    if args.pyspy_start:
        pyspy_start  = datetime.fromisoformat(args.pyspy_start)
        start_source = "--pyspy-start"
    else:
        pyspy_start  = derive_pyspy_start(args.speedscope, trace_duration)
        start_source = "auto-derived from mtime - duration"
    print(
        f"py-spy start ({start_source}): {pyspy_start.isoformat()}  "
        f"duration={trace_duration:.2f}s",
        file=sys.stderr,
    )

    exclude_re = re.compile(args.exclude_pattern) if args.exclude_pattern else None
    attributed = [(t, attribute(stack, frames, exclude_re)) for t, stack in samples]
    attributed.sort(key=lambda x: x[0])
    times = [t for t, _ in attributed]
    funcs = [f for _, f in attributed]

    def offset_for(df) -> float:
        csv_start = datetime.fromisoformat(df["timestamp"].iloc[0])
        return (csv_start - pyspy_start).total_seconds()

    if args.resource:
        df = pd.read_csv(args.resource)
        for col in ("elapsed_s", "timestamp"):
            if col not in df.columns:
                sys.exit(f"resource CSV missing {col} column")
        if len(df) < 2:
            sys.exit("need at least 2 rows in resource CSV to infer window width")

        offset = args.offset if args.offset is not None else offset_for(df)
        merged_out   = args.merged_out   or args.resource.with_suffix(".merged.csv")
        per_func_out = args.per_func_out or args.resource.with_suffix(".per_func.csv")

        process_csv(
            args.resource, df,
            times=times, funcs=funcs, offset=offset,
            top_n=args.top_n, min_share=args.min_share,
            merged_out=merged_out, per_func_out=per_func_out,
        )
        return

    # batch mode
    if args.offset is not None:
        print("WARNING: --offset is ignored in --resource-dir mode "
              "(each CSV gets its own offset from absolute timestamps)",
              file=sys.stderr)
    if args.merged_out or args.per_func_out:
        print("WARNING: --merged-out / --per-func-out are ignored in "
              "--resource-dir mode (outputs go alongside each CSV)",
              file=sys.stderr)

    candidates = sorted(args.resource_dir.glob("*.csv"))
    if not candidates:
        sys.exit(f"no CSVs found in {args.resource_dir}")

    processed = 0
    for csv_path in candidates:
        # Skip our own outputs from a previous run.
        if csv_path.name.endswith((".merged.csv", ".per_func.csv")):
            continue
        df = pd.read_csv(csv_path)
        if "elapsed_s" not in df.columns or "timestamp" not in df.columns:
            continue
        if len(df) < 2:
            continue
        process_csv(
            csv_path, df,
            times=times, funcs=funcs, offset=offset_for(df),
            top_n=args.top_n, min_share=args.min_share,
            merged_out=csv_path.with_suffix(".merged.csv"),
            per_func_out=csv_path.with_suffix(".per_func.csv"),
        )
        processed += 1

    if processed == 0:
        sys.exit(f"no resource-profiler-shaped CSVs in {args.resource_dir}")
    print(f"processed {processed} CSVs", file=sys.stderr)


if __name__ == "__main__":
    main()
