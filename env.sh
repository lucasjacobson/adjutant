# Source this in WSL to get OpenSn and OpenMC 0.16.0 (plus their MPI, HDF5, VTK) on the path,
# the adjutant package importable, and project-local tools in .pydeps (beam-target, ruff).
# openmc is loaded last so `python` is OpenMC's venv, which also imports pyopensn and mpi4py.
# Purge first: a nested login shell inherits Lmod's list of loaded modules but not their PATH,
# so a plain load is a no-op there and `mpiexec` silently becomes the system's, which starts every
# rank as a separate one-rank job.
module purge > /dev/null 2>&1
module use /opt/software/modulefiles
module load opensn/1.0.1-76164025 openmc/0.16.0
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ADJUTANT_ROOT="$_here"
export PYTHONPATH="$_here:$_here/.pydeps${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$_here/.pydeps/bin:$PATH"
unset _here
