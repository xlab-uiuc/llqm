#!/bin/bash

# First, load the virtual environment

source /local/llqm/qem_profiler/venv/bin/activate

# Load the AMD profile components

export PATH=$PATH:/opt/AMDuProf_5.3-518/bin

# Sleep for some time to ensure network is setup

sleep 180

# Load the Intel MSR module for profiling

sudo modprobe msr

# Change the paranoid mode for the profiler

echo -1 | sudo tee /proc/sys/kernel/perf_event_paranoid

# Change ownership to remove git permission issue

sudo chown root:root -R /local/llqm

# Pull to make sure we have the latest code

sudo git pull

# General networking info

{ date; ip -4 route; ip -6 route; ip addr; getent ahosts globalcatalog.cloud.ibm.com; } | sudo tee /local/logs/net_pre.txt

# Next, execute the benchmark script
#
# Any arguments passed to this script are forwarded verbatim to
# motivational_exp.py, so the CloudLab profile controls the experiment
# without this file having to change. With no arguments, fall back to the
# original hardcoded pna_exp.py invocation.

if [ "$#" -gt 0 ]; then
    # Record the arguments from the profile alongside the results
    sudo mkdir -p /local/logs
    printf '%s\n' "$*" | sudo tee /local/logs/args.txt > /dev/null

    sudo /local/llqm/qem_profiler/venv/bin/python3 /local/llqm/qem_profiler/scripts/experiments/motivational_exp.py --output-dir /local/logs --api-file /local/apikey.json "$@"
else
    echo "No arguments provided, exiting"
    exit 1
fi

echo "Experiment completed, copying results to /local/logs"

# Copy output to results directory

sudo cp /tmp/startup.log /local/logs/startup.log || true

timestamp=$(date +"%Y%m%d_%H%M%S")
sudo mv /local/logs /local/logs_$timestamp

# Finally, upload results to google drive using rclone

sudo rclone --config /local/rclone.conf copy /local/logs_$timestamp "gdrive:/CloudlabData/$timestamp" --drive-root-folder-id 1ppUZKk9mVAe9xajezhQRMEnlQbfppxsD

echo "Results uploaded, re-uploading startup log"

# The snapshot above was taken before the upload ran, so it contains none of
# rclone's output. Grab the log again and upload just that file, which
# overwrites the earlier (truncated) copy on the remote.

sleep 5

sudo cp /tmp/startup.log /local/logs_$timestamp/startup.log || true

sudo rclone --config /local/rclone.conf copy /local/logs_$timestamp/startup.log "gdrive:/CloudlabData/$timestamp" --drive-root-folder-id 1ppUZKk9mVAe9xajezhQRMEnlQbfppxsD
