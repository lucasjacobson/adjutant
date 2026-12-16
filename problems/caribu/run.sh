#!/bin/bash -l
# Make the beam-target source (if missing), then build, run and report the continuous-energy model.
# Usage: bash problems/caribu/run.sh [particles] [batches] [threads]
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/../../env.sh"
particles=${1:-100000}
batches=${2:-10}
threads=${3:-$(nproc)}
if [ ! -f "$here/runs/source/caribu/source.h5" ]; then
    beam-target "$here/source.toml" -o "$here/runs/source" --no-plots
fi
python "$here/model.py" --particles "$particles" --batches "$batches"
cd "$here/runs/openmc"
openmc -s "$threads" 2>&1 | tee openmc.log | grep -Ev '^\s+[0-9]+/[0-9]+' | tail -25
python "$here/report.py" "statepoint.$batches.h5"
