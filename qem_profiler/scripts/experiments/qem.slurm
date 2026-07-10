#!/bin/bash
#SBATCH --mem=64g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --ntasks-per-socket=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=ghx4
#SBATCH --time=00:80:00
#SBATCH --job-name=qem
#SBATCH --account=bhjr-dtai-gh
#SBATCH --constraint="projects&perf"
### GPU options ###
#SBATCH --gpus-per-node=0
#SBATCH --gpu-bind=verbose,closest

module list
echo "job is starting on `hostname`"

# Make directory to contain profile output

mkdir -p pdata

# First, run with profiler data

time srun --output pdata/prof_out.log \
  py-spy record -o pdata/trace.json --format speedscope --rate 100 --native --idle -- python pna_old.py

# Zip up profile data and save

tar czf /projects/bhjr/cochell2/results/pdata-perf-$(date +%Y%m%d%H%M%S).tar.gz pdata

# Delete profile directory

rm -rf pdata

# Now run without any profile info

time srun --output pdata/noperf_out.log \
  python3 pna_old.py

# Again, zip up and save

tar czf /projects/bhjr/cochell2/results/pdata-noperf-$(date +%Y%m%d%H%M%S).tar.gz pdata

# Delete profile directory

rm -rf pdata

exit
