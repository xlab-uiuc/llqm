#!/bin/bash

# First, we manually look for perf instead of using system default

ln -s "$(find /usr/lib/linux-tools/*/perf | head -1)" /usr/local/bin/perf

# Disable paranoid perf mode

echo -1 > /proc/sys/kernel/perf_event_paranoid

# Next invoke the benchmark script

python3 scripts/experiments/motivational_exp.py --output-dir /apps/out --path-file /apps/experiments/programs.txt --mitiq-runs --ibm-runs --zne-runs --pec-runs --sqd-runs --profiler-runs --unmitigated
