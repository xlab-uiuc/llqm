#!/bin/bash

# Profiler runs

python scripts/experiments/motivational_exp.py --api-key "DvKewx4RHn2Z0diHFI_3SR_24zCbvueRlY1VMtIi2ePG" --path-file "./experiments/programs_profiler.txt" --backend-name "ibm_marrakesh" --pna-runs --pna-post-runs --profiler-runs --optimization --verbose --real

python scripts/experiments/motivational_exp.py --api-key "DvKewx4RHn2Z0diHFI_3SR_24zCbvueRlY1VMtIi2ePG" --path-file "./experiments/programs_profiler.txt" --backend-name "ibm_marrakesh" --zne-runs --pec-runs --profiler-runs --verbose --real
