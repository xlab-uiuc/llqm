#!/bin/bash

PYTHON=/home/ayush268/.pyenv/versions/3.12.13/envs/qem_profiler-0.2/bin/python
#PYTHON=/home/ayushb/.pyenv/versions/3.12.13/envs/qem-profiler-0.1/bin/python

# PEC runs

#python scripts/experiments/motivational_exp.py --api-key "apoorve.mohan@ibm.com" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --pec-optimized-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "sc134@illinois.edu" --path-file "./experiments/programs_profiler_vqe.txt" --backend-name "ibm_marrakesh" --pec-optimized-runs --profiler-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "tyxu@illinois.edu" --path-file "./experiments/programs_profiler_ising.txt" --backend-name "ibm_marrakesh" --pec-optimized-runs --profiler-runs --verbose --real

# ZNE runs

#$PYTHON scripts/experiments/motivational_exp.py --api-key "sc134@illinois.edu" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --zne-optimized-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "sc134@illinois.edu" --path-file "./experiments/programs_profiler_vqe.txt" --backend-name "ibm_marrakesh" --zne-optimized-runs --profiler-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "sc134@illinois.edu" --path-file "./experiments/programs_profiler_ising.txt" --backend-name "ibm_marrakesh" --zne-optimized-runs --profiler-runs --verbose --real

# PNA (pre) runs

#$PYTHON scripts/experiments/motivational_exp.py --api-key "aj49@illinois.edu" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --optimization --pna-runs --pna-optimized-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "cochell2@illinois.edu" --path-file "./experiments/programs_profiler_vqe.txt" --backend-name "ibm_marrakesh" --optimization --pna-runs --pna-optimized-runs --profiler-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "cochell2@illinois.edu" --path-file "./experiments/programs_profiler_ising.txt" --backend-name "ibm_marrakesh" --optimization --pna-runs --pna-optimized-runs --profiler-runs --verbose --real

# PNA (pre) config change runs

#$PYTHON scripts/experiments/motivational_exp.py --api-key "aj49@illinois.edu" --path-file "./experiments/programs_config.txt" --backend-name "ibm_marrakesh" --optimization --pna-runs --pna-post-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "aj49@illinois.edu" --path-file "./experiments/programs_config.txt" --backend-name "ibm_marrakesh" --optimization --pna-runs --verbose --real

# End to End runs

$PYTHON scripts/experiments/end_to_end_exp.py --api-key "cochell2@illinois.edu" --backend-name ibm_marrakesh --model-repetitions 3 --baseline-runs --basic-runs --basic-9-runs --basic-9-10-runs --finding-11-runs --wait-times 100 3000 --real --verbose
