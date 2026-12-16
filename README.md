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

`openmc_mcnp_adapter` goes in `.pydeps/` so it stays out of the shared OpenMC venv:

```bash
source env.sh
pip install --no-deps --target .pydeps "git+https://github.com/openmc-dev/openmc_mcnp_adapter.git"
```

## Code style

Python is formatted and linted with [ruff](https://docs.astral.sh/ruff/) 0.17.7; settings are in
`pyproject.toml`. CI (`.github/workflows/ruff.yml`) fails on any `ruff check` or
`ruff format --check` error. To get the same check locally before each commit:

```bash
source env.sh
pip install --upgrade --no-deps --target .pydeps ruff==0.17.7
git config core.hooksPath .githooks       # once per clone
ruff check --fix . && ruff format .       # fix everything
```

## Layout

- `adjutant/`: the Python package
  - `mcnp.py`: MCNP input helpers: inline `read file =` cards (`python -m adjutant.mcnp flatten deck.i`)
    and read si/sp/ds source cards
  - `mgxs.py`: multigroup cross sections from an OpenMC continuous-energy run, weighted by that
    run's flux in each material. Writes OpenMC's MGXS HDF5 format, which OpenSn loads with
    `MultiGroupXS().LoadFromOpenMC(file, "m<id>", 294)`. It holds the total cross section and the
    P_N nu-scatter matrix, from which OpenSn derives absorption. Also collapses a response function
    (e.g. a reaction cross section in a detector cell) to groups.
- `local/`: gitignored, for test problems and their inputs and outputs (e.g. models built from
  third-party MCNP decks). Code in it can `import adjutant`.

## Status

- **Multigroup cross sections:** working. On the first test problem: SCALE-44 groups, cut at the top
  source energy (41 groups), P3, 10⁷ histories. The water library is converged to ≤1%; the thin iron and
  aluminium regions are converged to 1–3% (totals) and 5–11% (main scatter-matrix entries).
  The group-collapsed response reproduces the continuous-energy MCNP answer to 0.3%.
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
