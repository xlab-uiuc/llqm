#!/bin/bash

# Profiler runs

python scripts/experiments/motivational_exp.py --api-key "DohQaKRE01oxAhZU0NApIJH_SJZ-wh639TOBcfR4mn2b" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --optimization --pec-runs --optimized-runs --verbose --real

python scripts/experiments/motivational_exp.py --api-key "DohQaKRE01oxAhZU0NApIJH_SJZ-wh639TOBcfR4mn2b" --path-file "./experiments/programs_profiler_vqe.txt" --backend-name "ibm_marrakesh" --optimization --pec-runs --optimized-runs --profiler-runs --verbose --real

python scripts/experiments/motivational_exp.py --api-key "v-Tjn1C6Uxr4QG4PhoEkQuHC4zyAXm_Vp6s-Pk38mdXG" --path-file "./experiments/programs_profiler_ising.txt" --backend-name "ibm_marrakesh" --optimization --pec-runs --optimized-runs --profiler-runs --verbose --real