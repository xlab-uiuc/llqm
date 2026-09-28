#!/bin/bash

# Profiler runs

python scripts/experiments/motivational_exp.py --api-key "L9wX6eyYujknEiB9Iv1M67-_55H2_YKpN5OAoBgT8LFB" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --zne-runs --mitiq-runs --verbose --real

python scripts/experiments/motivational_exp.py --api-key "IqCronMcDtSrFdPXsoHI9cZfY9A6ZMzW4g4TtMxjw2Cr" --path-file "./experiments/programs_profiler.txt" --backend-name "ibm_marrakesh" --zne-runs --profiler-runs --verbose --real
