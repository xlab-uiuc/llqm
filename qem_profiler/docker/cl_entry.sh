#!/bin/bash

# First, load the virtual environment

source /local/llqm/qem_profiler/venv/bin/activate

# Load the AMD profile components

export PATH=$PATH:/opt/AMDuProf_5.3-518/bin

# Sleep for some time to ensure network is setup

sleep 180

# Load the AMD uncore module for profiling

sudo modprobe amd_uncore

# Change the paranoid mode for the profiler

echo -1 | sudo tee /proc/sys/kernel/perf_event_paranoid

# Make sure our programs are up to date

sudo git -C /local/qasm pull 

# Pull to make sure we have the latest code

sudo git pull

# Next, execute the benchmark script

sudo /local/llqm/qem_profiler/venv/bin/python3 scripts/pna_exp.py --simulate --path-file /local/qasm/progs_small.txt

# Rename the results directory with the current timestamp

timestamp=$(date +"%Y%m%d_%H%M%S")
sudo mv /local/llqm/qem_profiler/pdata /local/llqm/qem_profiler/results_$timestamp

# Copy output to results directory

sudo cp /tmp/startup.log /local/llqm/qem_profiler/results_$timestamp/startup.log

# Finally, upload results to google drive using rclone

sudo rclone --config /local/rclone.conf copy /local/llqm/qem_profiler/results_$timestamp "gdrive:/CloudlabData/" --drive-root-folder-id 1ppUZKk9mVAe9xajezhQRMEnlQbfppxsD
