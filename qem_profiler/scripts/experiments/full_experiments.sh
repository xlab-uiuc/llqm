#!/bin/bash

#PYTHON=/home/ayush268/.pyenv/versions/3.12.13/envs/qem_profiler-0.2/bin/python
PYTHON=/home/ayushb/.pyenv/versions/3.12.13/envs/qem-profiler-0.1/bin/python

# PEC runs

#python scripts/experiments/motivational_exp.py --api-key "DohQaKRE01oxAhZU0NApIJH_SJZ-wh639TOBcfR4mn2b" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --pec-optimized-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "yM_o2YQUWM-swBWzIE_OsihF1e13GPeXdW2Eqv61LhTx" --path-file "./experiments/programs_profiler_vqe.txt" --backend-name "ibm_marrakesh" --pec-optimized-runs --profiler-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "KpM_JOaVwgmLnF85a17JVE_ZmwNteiKisG4beJHW-KdJ" --path-file "./experiments/programs_profiler_ising.txt" --backend-name "ibm_marrakesh" --pec-optimized-runs --profiler-runs --verbose --real

# ZNE runs

#$PYTHON scripts/experiments/motivational_exp.py --api-key "yM_o2YQUWM-swBWzIE_OsihF1e13GPeXdW2Eqv61LhTx" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --zne-optimized-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "yM_o2YQUWM-swBWzIE_OsihF1e13GPeXdW2Eqv61LhTx" --path-file "./experiments/programs_profiler_vqe.txt" --backend-name "ibm_marrakesh" --zne-optimized-runs --profiler-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "yM_o2YQUWM-swBWzIE_OsihF1e13GPeXdW2Eqv61LhTx" --path-file "./experiments/programs_profiler_ising.txt" --backend-name "ibm_marrakesh" --zne-optimized-runs --profiler-runs --verbose --real

# PNA (pre) runs

#$PYTHON scripts/experiments/motivational_exp.py --api-key "jaQTTX83G6fvZijDq6wYIqx5CErQc0g3p7EygNAqpcJx" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --optimization --pna-runs --pna-optimized-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "DvKewx4RHn2Z0diHFI_3SR_24zCbvueRlY1VMtIi2ePG" --path-file "./experiments/programs_profiler_vqe.txt" --backend-name "ibm_marrakesh" --optimization --pna-runs --pna-optimized-runs --profiler-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "DvKewx4RHn2Z0diHFI_3SR_24zCbvueRlY1VMtIi2ePG" --path-file "./experiments/programs_profiler_ising.txt" --backend-name "ibm_marrakesh" --optimization --pna-runs --pna-optimized-runs --profiler-runs --verbose --real

# PNA (pre) config change runs

#$PYTHON scripts/experiments/motivational_exp.py --api-key "jaQTTX83G6fvZijDq6wYIqx5CErQc0g3p7EygNAqpcJx" --path-file "./experiments/programs_config.txt" --backend-name "ibm_marrakesh" --optimization --pna-runs --pna-post-runs --verbose --real

#$PYTHON scripts/experiments/motivational_exp.py --api-key "jaQTTX83G6fvZijDq6wYIqx5CErQc0g3p7EygNAqpcJx" --path-file "./experiments/programs_config.txt" --backend-name "ibm_marrakesh" --optimization --pna-runs --verbose --real

# End to End runs

$PYTHON scripts/experiments/end_to_end_exp.py --api-key "DvKewx4RHn2Z0diHFI_3SR_24zCbvueRlY1VMtIi2ePG" --backend-name ibm_marrakesh --model-repetitions 3 --baseline-runs --basic-runs --basic-9-runs --basic-9-10-runs --finding-11-runs --wait-times 100 3000 --real --verbose