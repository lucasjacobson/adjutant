#!/bin/bash -l
# Make the beam-target source (if missing), then build, run and report the continuous-energy model.
# Usage: bash problems/caribu/run.sh [particles] [batches] [threads] [--isotropic]
#   --isotropic emits the source isotropically (as the deterministic solves do); output then goes
#   to runs/openmc-iso instead of runs/openmc.
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/../../env.sh"
particles=${1:-100000}
batches=${2:-10}
threads=${3:-$(nproc)}
iso=${4:-}
out="$here/runs/openmc"
[ "$iso" = "--isotropic" ] && out="$here/runs/openmc-iso"
if [ ! -f "$here/runs/source/caribu/source.h5" ]; then
    beam-target "$here/source.toml" -o "$here/runs/source" --no-plots
fi
python "$here/model.py" --particles "$particles" --batches "$batches" $iso --outdir "$out"
cd "$out"
openmc -s "$threads" 2>&1 | tee openmc.log | grep -Ev '^\s+[0-9]+/[0-9]+' | tail -25
python "$here/report.py" "statepoint.$batches.h5"
