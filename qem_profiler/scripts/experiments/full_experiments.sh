#!/bin/bash

# Longest and costliest run => PEC (IBM and Mitiq)
(python scripts/experiments/motivational_exp.py --api-key "Nq9GXNaXG_25hT1-MAXLhQd3gFdJGK_Z0bPBFUR9xNV-" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --pec-runs --ibm-runs --mitiq-runs --unmitigated --verbose --real) &
sleep 5
(python scripts/experiments/motivational_exp.py --api-key "IqCronMcDtSrFdPXsoHI9cZfY9A6ZMzW4g4TtMxjw2Cr" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --zne-runs --ibm-runs --unmitigated --measurement-mitigated --pna-post-runs --verbose --real)
sleep 5
(python scripts/experiments/motivational_exp.py --api-key "L9wX6eyYujknEiB9Iv1M67-_55H2_YKpN5OAoBgT8LFB" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --zne-runs --mitiq-runs --unmitigated --verbose --real)
sleep 5
(python scripts/experiments/motivational_exp.py --api-key "zuOIj6Wrxol54y42nlnm6ygyu622vHFUsX0Vx8t0rpAV" --path-file "./experiments/programs.txt" --backend-name "ibm_marrakesh" --pna-runs --unmitigated --verbose --real)

wait
exit

# Profiler runs

(python scripts/experiments/motivational_exp.py --api-key "Nq9GXNaXG_25hT1-MAXLhQd3gFdJGK_Z0bPBFUR9xNV-" --path-file "./experiments/programs_profiler.txt" --backend-name "ibm_marrakesh" --zne-runs --pec-runs --pna-runs --pna-post-runs --profiler-runs