#!/bin/bash -l
# Build and run the problem-1 continuous-energy OpenMC model.
# Usage: bash scripts/run_problem1.sh [particles] [batches] [threads]
set -eo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
source "$here/env.sh"
particles=${1:-100000}
batches=${2:-10}
threads=${3:-$(nproc)}
python "$here/scripts/build_problem1.py" --particles "$particles" --batches "$batches"
cd "$here/problem-1/openmc/ce"
openmc -s "$threads" 2>&1 | tee openmc.log | grep -Ev '^\s+[0-9]+/[0-9]+' | tail -25
python "$here/scripts/report_problem1.py" statepoint.$batches.h5
