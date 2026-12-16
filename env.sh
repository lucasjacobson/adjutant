# Source this in WSL to get OpenSn and OpenMC 0.16.0 (plus their MPI, HDF5, VTK) on the path,
# the adjutant package importable, and project-local tools in .pydeps (ruff, openmc_mcnp_adapter).
# openmc is loaded last so `python` is OpenMC's venv, which also imports pyopensn and mpi4py.
module use /opt/software/modulefiles
module load opensn/1.0.1-76164025 openmc/0.16.0
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ADJUTANT_ROOT="$_here"
export PYTHONPATH="$_here:$_here/.pydeps${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$_here/.pydeps/bin:$PATH"
unset _here
