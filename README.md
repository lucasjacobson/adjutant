# adjutant

Adjoint-based sensitivity maps for radiation transport design: where in a model would swapping
one material for another raise or lower a detector response, and by how much (δR)?

This continues the PADVANTG work (2019–2021), which computed δR from ADVANTG/Denovo forward and
adjoint angular fluxes, on open-source tools:

- **OpenMC**: continuous-energy Monte Carlo (reference answers) and multigroup cross sections
- **OpenSn**: discrete-ordinates forward and adjoint solves, and its cross-section sensitivity
  postprocessor as an independent check of the δR calculation

## Environment (WSL)

```bash
source env.sh   # module load opensn/1.0.1-76164025 openmc/0.16.0 (openmc last); + .pydeps
```

`python` is then OpenMC's venv, and `import openmc, pyopensn, mpi4py` all work in it (one Open MPI
4.1.8). Importing pyopensn prints OpenSn's banner. Run OpenSn inputs with
`mpiexec -n N python input.py`. `env.sh` also puts the repository root on `PYTHONPATH`, so
`import adjutant` works without installing it.

Project-local tools go in `.pydeps/` (gitignored), so they stay out of the shared OpenMC venv:
[beam-target](https://github.com/lucasjacobson/beam-target), which makes the test problems'
neutron sources (with numba, which it needs), and ruff. Install them in one command:
`pip --target --upgrade` replaces `.pydeps/bin` whole, so a later install of one drops the
others' commands. `--no-deps` keeps pip from putting a second numpy over OpenMC's.

```bash
source env.sh
pip install --upgrade --no-deps --target .pydeps \
    "git+https://github.com/lucasjacobson/beam-target.git" numba llvmlite ruff==0.17.7
```

## Code style

Python is formatted and linted with [ruff](https://docs.astral.sh/ruff/) 0.17.7; settings are in
`pyproject.toml`. CI (`.github/workflows/ruff.yml`) fails on any `ruff check` or
`ruff format --check` error. To get the same check locally before each commit:

```bash
source env.sh                             # ruff is in .pydeps (see above)
git config core.hooksPath .githooks       # once per clone
ruff check --fix . && ruff format .       # fix everything
```

## Layout

- `adjutant/`: the Python package
  - `mgxs.py`: multigroup cross sections from an OpenMC continuous-energy run, weighted by that
    run's flux in each material. Writes OpenMC's MGXS HDF5 format, which OpenSn loads with
    `MultiGroupXS().LoadFromOpenMC(file, "m<id>", 294)`. It holds the total cross section and the
    P_N nu-scatter matrix, from which OpenSn derives absorption. Also collapses a response function
    (e.g. a reaction cross section in a detector cell) to groups.
- `problems/`: test problems, each an OpenMC model with scripts to run it; outputs go in its
  `runs/` (gitignored). Each is described in its `model.py`.
  - `caribu/`: a D-D neutron source in a water moderator, behind which a U-235 target's fission
    rate is the response. The source is made by beam-target from `source.toml`. Run with
    `bash problems/caribu/run.sh [particles] [batches] [threads]`. `mgxs.py` builds its
    multigroup library, and `check_mgxs.py` loads it in OpenSn.
- `local/`: gitignored scratch space. Code in it can `import adjutant`.

## Status

- **caribu, continuous energy:** U-235 fission rate density 5.039e8 ± 0.38% /cm³-s (OpenMC
  0.16.0, ENDF/B-VIII.1, 10⁷ histories). The same geometry in MCNP 6.3.0 with ENDF/B-VIII.0 and
  the original source tables gave 5.024e8 ± 0.24%, 0.3% lower, within the statistics.
- **Multigroup cross sections:** working. On caribu: SCALE-44 groups, cut at the top source
  energy (41 groups), P3, 10⁷ histories. The water library is converged to ≤1%. The thin iron and
  aluminium regions are converged to 1–3% (totals) and 5–11% (main scatter-matrix entries). The
  group-collapsed response reproduces the continuous-energy answer exactly.
- **Next:** OpenSn forward and adjoint solves with that library, checked against the
  continuous-energy answer. Then the δR map, checked against OpenSn's
  `CrossSectionSensitivityPostprocessor` and against direct re-solves.
- **Open question: cross sections for candidate materials** (ones not in the base design). Flux
  weighting needs the material to be present. Trace amounts in the base design would give the right
  local spectrum for the total cross section, but not for the scatter matrices: those are tallied
  from collisions, which trace amounts almost never have.

## Notes carried over from PADVANTG

`CalculateDR.cpp` in PADVANTG applies the quadrature weight twice in the contributon (total) term
(`qw² ψψ⁺`) but once in the scattering term. That under-weights absorption by roughly the number of
directions (128). It likely explains the borated-HDPE and iron/copper/boron results in the prelim.
Its scattering-matrix index order also needs checking against ADVANTG's `scatter()` convention.
