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
  - `sn.py`: OpenSn forward and adjoint solves on an ADVANTG-style Cartesian mesh, and
    `write_fluxes`, which dumps each rank's angular fluxes and flux moments.
  - `dr.py`: per-cell sensitivities to the total and scatter cross sections from those dumps,
    and δR, the first-order change in the response for filling a cell with another material.
- `problems/`: test problems, each an OpenMC model with scripts to run it; outputs go in its
  `runs/` (gitignored). Each is described in its `model.py`.
  - `caribu/`: a D-D neutron source in a water moderator, behind which a U-235 target's fission
    rate is the response. The source is made by beam-target from `source.toml`. Run with
    `bash problems/caribu/run.sh [particles] [batches] [threads]`. `mgxs.py` builds its
    multigroup library, and `check_mgxs.py` loads it in OpenSn. `sn_prep.py` and `sn_solve.py`
    run the OpenSn solves, and `dr_map.py` makes the δR map from them.
- `local/`: gitignored scratch space. Code in it can `import adjutant`.

## Status

- **caribu, continuous energy:** U-235 fission rate density 5.039e8 ± 0.38% /cm³-s (OpenMC
  0.16.0, ENDF/B-VIII.1, 10⁷ histories). The same geometry in MCNP 6.3.0 with ENDF/B-VIII.0 and
  the original source tables gave 5.024e8 ± 0.24%, 0.3% lower, within the statistics.
- **Multigroup cross sections:** working. On caribu: SCALE-44 groups, cut at the top source
  energy (41 groups), P3, 10⁷ histories. The water library is converged to ≤1%. The thin iron and
  aluminium regions are converged to 1–3% (totals) and 5–11% (main scatter-matrix entries). The
  group-collapsed response reproduces the continuous-energy answer exactly.
- **OpenSn forward and adjoint solves:** working, with upscatter. On caribu (PADVANTG's mesh
  coarsened by 2, P3, 128 directions, 12 ranks) the forward solve gives 5.07e8, 1.7% below OpenMC
  with the same source emitted isotropically (5.159e8 ± 0.19%), in about 90 s and 13 GB; the
  adjoint agrees to 0.6%. The settings that matter: a KBA partition, fast groups in groupsets of
  4 with polar angle aggregation, and the 29 upscatter groups in one groupset with two-grid DSA
  only (within-group DSA there ran out of memory; splitting the upscatter groups converged far
  too slowly). Without upscatter, the coarse mesh changes the answer by 0.15% from PADVANTG's
  mesh and runs 5.5× faster. Coarsening by 3 leaves no cell centre in the source spot.
- **Comparison with ADVANTG 3.2.1** (Denovo, its own 27-group library, step characteristics,
  upscatter on), on the same coarse mesh and at Denovo's tolerance (1e-3):

  | | Forward wall time | Forward estimate | Adjoint wall time | Adjoint estimate |
  |---|---|---|---|---|
  | ADVANTG / Denovo, 24 ranks | 69 s (24 s solve) | +1.9% | 46 s (5 s solve) | −71% |
  | OpenSn, 12 ranks | 84 s | −1.6% | 59 s | −2.2% |

  Each OpenSn sweep costs about 7× Denovo's per cell, direction and group (8 PWLD unknowns per
  cell against 1), and two-grid DSA makes up most of it with a third as many sweeps. ADVANTG's
  adjoint with upscatter is wrong on both meshes. On PADVANTG's full mesh Denovo's forward solve
  takes 189 s and is 4.9% high; with upscatter off, as PADVANTG ran it, 17 s and 53% high.
  OpenSn doesn't fit PADVANTG's full mesh at P3 with upscatter in 28 GB: its memory grows with
  cells × groups per groupset × flux moments (12.9 GB on the coarse mesh at P3, 5.3 GB at P1),
  where Denovo needs a few GB. The coarse mesh, which barely changes OpenSn's answer, is the
  comparison mesh.
- **δR map:** working, for the materials in the library (Al, Fe, water) and void. With
  `--save-fluxes` the forward and adjoint solves take about 2 minutes each and 19 GB, and write
  13 GB of angular fluxes. `dr_map.py` then computes δR for every cell and material in 68 s.
  Checks:
  - The per-cell sensitivity to the total cross section matches OpenSn's
    `CrossSectionSensitivityPostprocessor` to 1e-14, from one cell up to the whole problem.
  - Scaling one water cell's cross sections by ±5% and re-solving at 1e-7 gives a derivative of
    9.14e6; the first-order prediction is 9.12e6 (0.2%).
  - Whole-cell swaps are past first order. For water, δR is a small difference between the
    removal and in-scatter terms (−6.45e8 and +6.54e8 per unit density in that cell), which a
    different material changes a lot:

    | Swap one cell (re-solved at 1e-7) | First-order δR | Re-solve |
    | --- | --- | --- |
    | water → iron, moderator on the beam axis | −7.9% | −5.7% |
    | water → void, same cell | −1.8% | −0.9% |
    | iron window → water, on the axis | +0.18% | +0.38% |

    So the map ranks cells and materials and gives the direction of change, as a gradient, but
    not the size of a whole-cell swap. PADVANTG's δR had the same limitation.
- **Next:** cross sections for the candidate materials, so the map covers all 16.
- **Open question: cross sections for candidate materials** (ones not in the base design). Flux
  weighting needs the material to be present. Trace amounts in the base design would give the right
  local spectrum for the total cross section, but not for the scatter matrices: those are tallied
  from collisions, which trace amounts almost never have.

## Notes carried over from PADVANTG

`CalculateDR.cpp` in PADVANTG applies the quadrature weight twice in the contributon (total) term
(`qw² ψψ⁺`) but once in the scattering term. That under-weights absorption by roughly the number of
directions (128). It likely explains the borated-HDPE and iron/copper/boron results in the prelim.
Its scattering-matrix index order also needs checking against ADVANTG's `scatter()` convention.
