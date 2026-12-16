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
`mpiexec -n N python input.py`.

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

- `scripts/`
  - `flatten_mcnp.py`: inlines MCNP `read file =` cards
  - `mcnp_cards.py`: small si/sp/ds card reader
  - `build_problem1.py`: builds the problem-1 continuous-energy OpenMC model from the converted MCNP deck.
    It drops the dummy cells, adds vacuum boundaries, rebuilds the D-D beam source and adds the F204 tally
  - `run_problem1.sh [particles] [batches] [threads]`: build, run, report
  - `report_problem1.py`: F204 in MCNP units (fission/cm³-s)
  - `plot_problem1.py`: z = 0 geometry slice
- `problem-1/`: see [problem-1/README.md](problem-1/README.md). The MCNP inputs are not in this repository.

## Status

- **Problem-1 continuous-energy model, checked against MCNP 6.3.0** (nps 1e7, all 10 statistical checks passed):

  | Code | F204 [fission/cm³-s] | Rel. err. |
  |---|---|---|
  | MCNP 6.3.0 | 5.0237e8 | 0.24% |
  | OpenMC 0.16.0 (ENDF/B-VIII.1) | 5.0254e8 | 1.0% |

  The two differ by 0.03%, well within statistics. MCNP's `.00c` tables resolve to ENDF/B-VIII.0 (Lib80x).
- Source: 60 angular bins (3°) with angle-dependent energy spectra, from `si3`/`sp3`/`ds4`.
  Disk r = 1 cm at x = 1, sampled by rejection into a "beam disk" cell. Its 3.3 µm depth is sampled uniformly.
- **Next:** multigroup cross sections from OpenMC, then OpenSn forward and adjoint solves on the
  43×44×44 ADVANTG mesh, then the δR map. Check the map against OpenSn's
  `CrossSectionSensitivityPostprocessor` and against direct re-solves.

## Notes carried over from PADVANTG

`CalculateDR.cpp` in PADVANTG applies the quadrature weight twice in the contributon (total) term
(`qw² ψψ⁺`) but once in the scattering term. That under-weights absorption by roughly the number of
directions (128). It likely explains the borated-HDPE and iron/copper/boron results in the prelim.
Its scattering-matrix index order also needs checking against ADVANTG's `scatter()` convention.
