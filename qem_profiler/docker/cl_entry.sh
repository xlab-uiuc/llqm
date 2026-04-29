#!/bin/bash

# First, load the virtual environment

source ./venv/bin/activate

# Pull to make sure we have the latest code

sudo git pull

# Next, execute the benchmark script

python3 scripts/pna_exp.py

# Finally, upload results to remote server TODO