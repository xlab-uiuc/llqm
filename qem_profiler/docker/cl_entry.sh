#!/bin/bash

# First, load the virtual environment

source ./venv/bin/activate

# Sleep for some time to ensure network is setup

sleep 120

# Change the paranoid mode for the profiler

echo -1 | sudo tee /proc/sys/kernel/perf_event_paranoid

# Pull to make sure we have the latest code

sudo git pull

# Next, execute the benchmark script

sudo /local/llqm/qem_profiler/venv/bin/python3 scripts/pna_exp.py

# Finally, upload results to remote server TODO