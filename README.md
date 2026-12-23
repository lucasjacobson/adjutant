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
    (e.g. a reaction cross section in a detector cell) to groups. `generic_library` makes a
    problem-independent library instead: each material in a 1 cm sphere fed NJOY's standard
    weighting spectrum (Maxwellian, 1/E, fission), its density scaled to about one mean free
    path at 0.0253 eV (diluted for absorbers, concentrated for thin materials such as air) and
    scaled back, so its cross sections are weighted by that spectrum whatever the problem.
  - `xslib.py`: a generic library per nuclide, as ADVANTG ships, built once and mixed into any
    material in Python (Σ = Σ N_i σ_i) and collapsed to a problem's groups, with no OpenMC run
    per problem. Each entry (a nuclide, or one bound by an S(α,β) table) is built at 256 groups
    (SCALE-252 plus SCALE-44's edges) and P5 from a ladder of spheres a factor 10 apart in
    density, each group taken from the densest sphere at most one mean free path thick in it, so
    strong absorbers and thin gases get collisions in every group. `write_openmc` writes the
    mixed cross sections for OpenSn (`sn_solve.py --library`). `build_all`
    (`scripts/build_xslib.py`) builds every nuclide in resumable batches.
  - `njoylib.py`: the same per-nuclide library made with NJOY from ENDF-6 evaluations, as SCALE's
    and ADVANTG's are (RECONR, BROADR, THERMR free gas and S(α,β), GROUPR with IWT=4 at P5): no
    statistical noise, and total and elastic at 9 background cross sections for Bondarenko
    self-shielding. Below the thermal cutoff (4.75 eV, or the table's limit) the thermal matrices
    replace the static elastic one. Bound entries use their table's temperature nearest 293.6 K.
    `scripts/build_njoylib.py ENDF_DIR OUT_DIR` builds every nuclide and bound form in parallel;
    the result is read with `xslib.load` and mixed with `xslib.material_xs`, which
    self-shields with `shield=True` (`xslib.shielded`: Bondarenko backgrounds iterated over the
    mixture, plus an optional escape term, 1/mean chord, for a lump).
  - `sn.py`: OpenSn forward and adjoint solves on an ADVANTG-style Cartesian mesh, and
    `write_fluxes`, which dumps each rank's angular fluxes and flux moments.
  - `dr.py`: per-cell sensitivities to the total and scatter cross sections from those dumps,
    and δR, the first-order change in the response for filling a cell with another material.
  - `advantg.py`: the same sensitivities from an ADVANTG run instead (Denovo's angular fluxes,
    written with `denovo_write_angular_flux true`), with ADVANTG's own working library (GIP) as
    Denovo used it, so `dr.py` makes a δR map from either solver.
  - `dr_rz.py`: the same for OpenSn's r-z solver (physical 2πr mass matrices; the adjoint from a
    transposed forward solve).
  - `design.py`: the δR-guided design loop, independent of the problem: fractional moves under
    an adaptive trust region, mass limits, excluded materials and keep-out regions. A problem
    supplies a `Problem` (start material map, frozen cells, cell volumes and chords, densities,
    and `solve` and `dr_map` callables); `add_arguments` gives its script the loop's options and
    `run` does the rest. `problems/caribu/design.py` is the example. `--minimize` lowers the
    response instead (gain ln(R_start/R)). Each run saves its candidate order in
    `candidates.json`.
  - `rz.py`: the OpenSn r-z forward and adjoint solve and the OpenMC ring model that the r-z
    problems share.
  - `standard.py`: the standard layout every new problem shares (a void source tube with an
    SS304 wall and cap, a beam-target D-D or D-T source on the cap's inner face, a void tally
    20 cm away, water everywhere else as the start design), with its library, Sn solve, design
    loop, OpenMC check and plots. `scripts/standard.py PROBLEM COMMAND` runs it.
  - `gammalib.py`: gamma production (GROUPR MFD 16) and photon interaction (GAMINR) data in 24
    groups, coupled to the neutron groups for a dose that includes capture gammas.
  - `cadis.py`: CADIS weight windows for OpenMC from the Sn adjoint, as ADVANTG makes them.
  - `materials.py`: the material compendium, PNNL Compendium entries by their PNNL number, plus
    those made here (501, caribu's U-235; 1001, polyethylene with 7.5 wt% LiF, 95% Li-6; 1002 to
    1009, fluorides, lithium compounds and borated polyethylene for BNCT).
    `candidates(ids)` gives a problem its candidate list.
- `problems/`: test problems, each an OpenMC model with scripts to run it; outputs go in its
  `runs/` (gitignored). Each is described in its `model.py`.
  - `caribu/`: a D-D neutron source in a water moderator, behind which a U-235 target's fission
    rate is the response. The source is made by beam-target from `source.toml`. The Monte
    Carlo reference: `bash problems/caribu/run.sh [particles] [batches] [threads]`. The
    deterministic chain needs no OpenMC run, only the NJOY library (`scripts/build_njoylib.py`,
    once; `$ADJUTANT_XSLIB` points elsewhere), about 7 minutes in all:

        cd problems/caribu
        python library.py      # runs/mgxs/njoy.h5 (PADVANTG's list), njoy-reflector.h5 (newer
                               # list), njoy-response.npz
        python sn_prep.py      # mesh, source, adjoint source; records the library
        mpiexec -n 12 python sn_solve.py forward --save-fluxes DIR
        mpiexec -n 12 python sn_solve.py adjoint --save-fluxes DIR
        python dr_map.py DIR --ranks 12
        python design.py       # δR-guided design loop, adaptive trust region (resumable)
        python check_design.py --name adaptive --iteration 0 --iteration 37   # OpenMC check

    The cylindrical variant (r-z, about 10x faster per solve):

        python model.py --cylindrical --isotropic   # OpenMC reference in runs/openmc-rz-iso
        mpiexec -n 12 python sn_rz.py forward       # also writes runs/sn/rz/mesh-r1.npz
        mpiexec -n 12 python sn_rz.py adjoint
        python design.py --geometry rz --name rz    # design loop on the r-z mesh
        python design.py --geometry rz --name rz-50kg --max-mass 50   # with a mass limit
        python design.py --geometry rz --name rz-nobe --exclude 25 27 # no Be or BeO
        python design.py --geometry rz --name rz-reflector --library runs/mgxs/njoy-reflector.h5
        python check_design.py --geometry rz --name rz --iteration 0 --iteration 20
        python buildable.py                         # whole materials, then five turned parts
        python check_design.py --geometry rz --name rz-build --iteration 1 --iteration 3
        python plot_design.py --geometry rz --name rz-build --iterations 0 1 2 3

    The older libraries remain: `mgxs.py` (problem-weighted, from an OpenMC run; `sn_prep.py
    --library openmc`, `dr_map.py --library problem`), with `check_mgxs.py` to load it in
    OpenSn, and `generic_mgxs.py` (Monte Carlo generic; `dr_map.py --library generic`).
    `dr_map.py --solver advantg` makes the δR map from an ADVANTG run instead.
  - `standard/moderator/`, `standard/shield/`: the standard-layout problems (raise the U-235
    fission rate; lower the neutron + photon dose), each a `problem.toml`. See
    [docs/standard-log.md](docs/standard-log.md), section 9, for the commands.
  - `shield/`: a Cf-252 source, a water shield the loop redesigns, and the neutron dose rate in
    a detector behind it, lowered (r-z only). See [docs/shield-log.md](docs/shield-log.md),
    section 6, for the commands.
  - `bnct/`: a beam shaping assembly for an 18 MeV p-Be source (r-z): the epithermal flux at the
    patient opening, raised within limits on fast dose, gamma dose, thermal flux and direction. See
    [docs/bnct-log.md](docs/bnct-log.md), section 7, for the commands.
- `local/`: gitignored scratch space. Code in it can `import adjutant`.

## Status

The full record of what was run, what was tried and why, is in
[docs/caribu-log.md](docs/caribu-log.md), [docs/shield-log.md](docs/shield-log.md) and
[docs/standard-log.md](docs/standard-log.md).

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
- **Candidate cross sections:** a generic library (`generic_mgxs.py`) for the 15 candidates
  other than U-235 (fissile; δR has no fission term yet). δR takes every material's cross
  sections from it, the cell's current one included, so each difference compares like with like;
  the transport solves keep the problem-weighted library. 2e8 histories take 107 s in all, 88 s
  of it transport. Worst errors: total and
  absorption 0.3-3%; scatter matrices 3-9% (entries with at least 1% of their row) except air
  (too thin to collide even at full density) and gadolinium and boron (diluted 1000x and 100x for
  their thermal absorption, so fast neutrons rarely scatter), whose effect is mostly absorption.
  Water -> iron in the test cell: δR -8.03% with it, -7.94% with the problem-weighted library.
  Densities may now go above full density too: air (x1930) drops from 105% to 5%, aluminium,
  Zircaloy, graphite and heavy water to 2-4%.
- **δR map, all candidates** (108 s from the saved fluxes). The largest gains are reflectors in
  the void just behind the target: polyethylene +28% per cell, water +21%, iron +8%. Strong
  absorbers are far past first order (gadolinium in the moderator: -35,000%, an impossible
  number), so for them the map gives the sign and the ranking only.
- **δR map from ADVANTG** (`dr_map.py RUN --solver advantg`, 30 s, 2 GB), on the coarse-mesh
  ADVANTG run with upscatter: Denovo's step-characteristics fluxes, one value per cell, its
  27 groups, P3 and its library, which holds every candidate. Its forward response is 5.28e8
  (+4% on OpenSn). The best and worst cells are the same as OpenSn's, the rank correlation over
  cells is 0.63-0.95 per candidate and signs agree in 73-100% of significant cells. Near the
  target the sizes agree too (polyethylene behind it +6.7% against +8.0%, water +5.5% against
  +5.8%), but in the moderator ADVANTG's δR is 3-4x smaller, as is the summed sensitivity to
  the total cross section (-10.8 R against -45.4 R): its adjoint estimate is 0.28 of its forward
  one, so its importance falls off too fast away from the target. Conventions, found from the
  files: Denovo stores the adjoint physically oriented on a reversed quadrature, GIP moments
  include 2ℓ+1, and ADVANTG's adjoint source leaves out the tally's 1/volume. Denovo's
  `diagonal` transport correction is taken to be the usual one (σs,P4 within-group taken off
  the total and the within-group moments); leaving it out moves δR by under 0.3%.
- **Per-nuclide generic library** (`xslib.py`, prototype). Mixing nuclides reproduces water,
  air and borated polyethylene built directly to within 0.9% in every group (resonance groups,
  where a nuclide alone shields itself differently). The density ladder takes Gd-157's and
  Cd-113's scatter-matrix entries from 100% to a 10-12% median at 20,000 histories per group.
  Caribu's 33 entries take 350 s at 100,000 per group; the OpenSn forward solve with the mixed
  library gives 5.293e8, +2.6% on OpenMC, against -1.7% with the problem-weighted library and
  +1.9% for ADVANTG with its own. The main difference is probably iron's self-shielding: its
  total in the 25-100 keV group is 42% above the problem-weighted value.
- **NJOY library** (`njoylib.py`), from ENDF/B-VIII.0 (the VIII.1 ENDF files are not on this
  machine yet): all 628 entries (556 nuclides, 72 bound) in about 11 minutes on 20 cores, 267 MB.
  It replaces the Monte Carlo build, whose spheres, one mean free path thick on average, shield
  resonance peaks: Gd-157's resonance groups come out half the NJOY value, an iron window group
  a third low. Against the Monte Carlo entries elsewhere: medians 0.00-0.13%. Caribu with it,
  infinite dilution: 5.200e8, +0.8% on OpenMC (VIII.1), the closest of the libraries tried.
- **Self-shielding** (`material_xs(..., shield=True)`). Caribu, OpenSn forward: 5.134e8
  (-0.5%) shielded as infinite media, 5.161e8 (+0.04%, inside OpenMC's 0.19%) with the iron
  window's slab escape term (1/0.6 cm); infinite dilution was +0.8%. Iron's 25-100 keV total goes
  from 55% above the problem-weighted value to 20% above. Partly fortunate: VIII.0 data against
  a VIII.1 reference.
- **NJOY library is the default** (`library.py`): caribu's solves, response and δR map now
  come from it, with no OpenMC run; the iron window and aluminium tube wall are shielded as
  3 mm slabs, everything else as infinite media. Forward 5.187e8 (+0.54% on OpenMC), adjoint
  within 0.01% of it. Of the change from +0.04%, 0.38 points is the response (U-235 fission from
  NJOY, weighted by the generic spectrum within each group and from VIII.0, against the
  OpenMC-collapsed one; 1% in the main thermal group) and 0.1 the aluminium wall's shielding.
  δR as before: polyethylene just behind the target +28%, water +21%. 7 minutes in all.
- **Design loop** (`design.py`): solve, δR map, move the best cells a fraction of the way to
  their best candidate, repeat. Whole-cell swaps failed: gadolinium behind the target predicted
  +32% and gave +0.23%. Fractions under a trust region on the cell's optical-thickness change
  (0.5) fix that: the first three steps put graphite (90%) in six cells just behind the target,
  +14.7% in all, each step's actual gain about 0.8 of the predicted (+5.06/+6.50%,
  +4.63/+5.80%, +4.32/+5.49%). About 6 minutes an iteration. With 20% steps it went on to
  surround the target with reflector and moderator (net +5,000 cm3 BeO, +1,200 graphite,
  +1,150 polyethylene, +500 Be, replacing void, water and iron): after 18 iterations the
  response is x13.4, actual gains within about a point of the predicted ones. Resumed without
  the 2,000-cell cap, it converged at iteration 36 (next step predicted 0.50%): x21.0, no step
  rejected, gains falling from about 10% a step to 0.55%, and the reflector grown to net
  +14,600 cm3 BeO, +3,000 graphite, +2,100 polyethylene, +880 Be, +240 D2O (replacing 17,300
  void, 2,500 water, 1,000 iron; 6,699 cells changed).
- **OpenMC check** (`check_design.py`): the Sn mesh as a voxel model in OpenMC, each cell its
  mixture of real materials, the same isotropic source. Start 5.183e8 +/- 0.26% (the real model
  5.159e8; Sn +0.08%), iteration 18 7.148e9 +/- 0.11% (Sn -2.85%): OpenMC confirms the gain,
  x13.8 against Sn's x13.4. Converged design (iteration 36): 1.1178e10 +/- 0.08% (Sn -2.50%),
  x21.6 against Sn's x21.0. Where a voxel mixes components that bind the same nuclide (Be metal
  and BeO, two H tables), the larger component's thermal scattering table is kept. About 2
  minutes a run at 1e7 histories.
- **Adaptive trust region** (`design.py`, now the default): the step budget and tau double when
  a step gains at least 0.6 of its prediction and halve on a rejected step (under 0.25 of it, or
  a loss); a rejection costs only its forward solve, the next proposal coming from the δR map in
  hand. The fixed-limit run's x21 turned out to be an artifact of tau stuck at 0.5. Rerun from
  the start (with growth at 0.75): x23.5 by iteration 17 (90 min, against 36 iterations and about
  3.5 h), converged at iteration 37, x27.95 in Sn and x28.16 in OpenMC (1.4592e10 +/- 0.08%; Sn
  -0.65%). 10 steps were rejected, 9 of them in iterations 23-37, which gained only 1.7% in 100
  minutes; the loop now also stops after two accepted steps in a row under 1% (replayed on that
  run: iteration 25, x27.8, 146 min) and no longer widens tau right after a rejection. The design
  is net +44,100 cm3 BeO, +12,500 polyethylene, +1,700 iron, +800 Be, +350 D2O, replacing 44,900
  void and 14,600 water (17,167 cells changed). See [docs/caribu-log.md](docs/caribu-log.md).
- **r-z** (`model.py --cylindrical`, `sn_rz.py`, `adjutant/dr_rz.py`): every square section
  becomes an equal-area circle about the beam axis (OpenMC 5.176e8 +/- 0.20%, square model
  5.159e8). OpenSn's r-z solver has no adjoint mode, so the adjoint is a forward solve with
  scattering transposed and groups reversed. At 16x32 quadrature, P3, 1,161 cells: forward
  +0.30% and adjoint +0.19% against OpenMC, about 13 s a solve on 12 ranks (8x16 is 1.75%
  high). δR in r-z uses physical 2πr mass matrices and the quadrature's moment operator, and
  agrees with re-solves to 2-3% for small changes. The design loop on it (`design.py --geometry
  rz`) converged in 21 iterations and 19 minutes (3D: 224) at x28.34 in Sn, x29.03 in OpenMC
  (1.505e10 +/- 0.09%, Sn -2.24%). See [docs/caribu-log.md](docs/caribu-log.md), section 5.2.
- **Buildable design** (`buildable.py`, `parametric.py`): the r-z design rounded to each cell's
  largest material, smoothed, then read as five turned parts (a BeO body, a polyethylene skin, a
  Be sleeve on the beam tube, a polyethylene moderator and a D2O disc before the target) keeps
  x28.1 in OpenMC (1.459e10 +/- 0.09%, Sn -1.53%), 97% of the fractional design's x29.0. About
  117 kg of BeO, 22 kg of polyethylene, 1 kg of Be. Tuning the five parts' dimensions with δR
  found nothing: whole-material moves of one mesh plane predicted about +1% and lost about 0.3%.
  See [docs/caribu-log.md](docs/caribu-log.md), section 5.3.
- **Design constraints** (`design.py --max-mass`, `--mass-of`, `--exclude`, `--keep-out`): mass
  limits enter the proposal through a multiplier found by bisection. On r-z caribu, 50 kg in the
  free cells (the unconstrained design has 145) keeps x26.8 in OpenMC against x29.0, by swapping
  BeO for Be metal. Without Be or BeO the best is x21.8, at 50 kg or at 462 kg (an unlimited run
  built a copper and iron reflector that gains nothing). See
  [docs/caribu-log.md](docs/caribu-log.md), section 5.4.
- **Design loop in the package** (`adjutant/design.py`): the loop moved out of
  `problems/caribu/design.py`, which now only defines the caribu problem, so other problems can
  share it. Short reruns reproduce the earlier caribu runs (r-z, r-z at 50 kg, 3D).
- **Per-problem candidate lists** (`adjutant/materials.py`, each problem's `library.py`): six
  shielding materials added under their PNNL numbers (B4C 42, Pb 189, SS304 331, TiH2 364, W
  369, ZrH2 409) and Li-6 polyethylene (1001). Caribu's newer list (14: no air, absorbers or
  Zircaloy; adds Pb, TiH2, W, ZrH2) gives the same design, x29.17 in OpenMC against x29.03
  (`rz-reflector`; [docs/caribu-log.md](docs/caribu-log.md), section 5.5).
- **Second test problem, shield** (`problems/shield`): minimize the neutron dose behind a 30 cm
  water shield. Fast-fine groups (78) and 48x96 quadrature put Sn 2.6% below OpenMC on the
  start. With caribu's candidates the loop cut the dose to x0.292 in OpenMC (copper core,
  polyethylene); with the shielding list, to x0.0652 (2.914e4 +/- 3.9% pSv/s, Sn +0.6%): a
  tungsten core in a TiH2 body, 144 kg, 26 iterations in 70 minutes. Neutrons only: capture
  gammas are not yet in the dose. See [docs/shield-log.md](docs/shield-log.md).
- **ENDF/B-VIII.1 library and balanced thermal scattering:** the NJOY library is now built
  from ENDF/B-VIII.1, the evaluation OpenMC's data uses, with 50 keV groups across the D-D line.
  NJOY's thermal scatter rows fall 0.1-0.25% short of the total; in water that lost 5% of
  thermal neutrons and made Sn 6% low. `xslib.balance_thermal` scales them to the totals. The
  caribu results above used the unbalanced VIII.0 library, so their absolute Sn values were
  about 6% low; their OpenMC-checked gains stand. See
  [docs/standard-log.md](docs/standard-log.md), section 4.
- **Standard problems** (`adjutant/standard.py`, `problems/standard`): one layout for every new
  problem, D-D or D-T. Start designs agree with OpenMC to +0.2% and +2.5% (moderator D-D, D-T)
  and -0.3% and -0.4% (shield). CADIS weight windows make the OpenMC checks 7-27x more
  efficient. Design loops, checked in OpenMC: moderator x14.1 (D-D) and x18.8 (D-T), a void
  cavity lined with D2O inside a BeO (D-D) or Be (D-T) reflector; shield x0.206 (D-D) and
  x0.359 (D-T), lithium-loaded polyethylene on the axis with void around it. 35-72 minutes a
  run. See [docs/standard-log.md](docs/standard-log.md).
- **Escaping local optima** (`design.py --escapes N`): when the loop would stop, it tries large
  moves (every used material swapped for each candidate; bands of cells ranked by flux,
  importance or contributon), screens them on a coarse model (4 cm, 16x32 directions, 44 groups,
  about 8 s a solve, six at once on 4 ranks each, all 24 threads), gives the best 5 a full solve, and restarts from the best
  if it gains. On the D-T shield the swaps brought in tungsten and took it from x0.36 to x0.097
  in OpenMC (2.4 hours); the bands never helped.
- **Scattering order per problem** (`order` in `problem.toml`): P3 put Sn 27% low on a
  tungsten-rich shield (14 MeV neutrons scatter sharply forward in W), and the loop exploited
  it. The shield now runs at P5: -6.3% on the final design, +0.04% on the start, 25% more per
  solve.
- **Coarse-first loop** (`design --coarse-first`): the whole loop on the coarse model, remapped
  to the full mesh, then a short full-model finish, with one trial phase only if the coarse
  stage used an escape. On the D-T shield: x0.098 in OpenMC in 61 min, against x0.097 in
  145 min for the full loop. It needed 16 polar directions in the coarse model; with 8 it
  could not rank mostly-void designs and ended at x0.134. On the moderator: x14.0 (D-D) and
  x19.5 (D-T) in OpenMC, against x14.1 and x18.8 for the full loops, in 46 and 52 min with
  the old finish (about 29 and 34 min without its trial phases, from the logs).
- **Solves at once** (default; `--sequential` turns it off): each iteration's adjoint solve runs
  beside its forward one, and a trial phase's full solves two at a time. Two 12-rank solves at
  once take 75% of the time of two in turn; one solve on 24 ranks is no faster than on 12.
  Used in the moving-tally runs, but not yet timed against a run without it.
- **Moving the tally** (`design --tally-step N`): the loop also chooses where along the axis the
  tally sits, from the forward flux it already has, and before stopping tries the neighbouring
  positions with a few material steps each. On the D-D moderator the tally went from 21 to
  3.4 cm and the fission rate rose x2.25 in OpenMC, to 3.49e-13 per atom per second, in 73 min.
  `--tally-at X` holds it in one place instead. For D-T: 5.4 cm, x1.68, 3.52e-13.
- **Graded mesh** (`moderator-graded`): 1 cm cells near the source and tally, 4 cm outside. It
  halves Sn's difference from OpenMC on the moving-tally designs (to 1.4%) and the design runs
  took 45-55 min instead of 70-73. The designs gained under 1%: 3.50e-13 for D-D with the tally
  at 3.5 cm, 3.55e-13 for D-T at 5.5 cm. Use it for moderator work.
- **BNCT** (`problems/bnct`): several limits at once, each with its own adjoint and price. As
  turned parts the design gives 1.23e9 n/cm²-s of epithermal flux in OpenMC and meets all five
  limits, with the 2021 source; the start gave 9.84e8 and was 16% over on fast dose. With
  beam-target's harder source it is 27% over on fast dose, and which source is right is open. A
  penalty on mixed cells, raised in steps, made the design whole materials at little cost; rounding
  did not. See [docs/bnct-log.md](docs/bnct-log.md).
- **Next:** a shield of least mass for a dose limit; a
  D-T shield rerun to time solves at once; the 2.5% moderator D-T gap; Sn about 6% low on the
  final shields (1 cm cells would close most of it); escapes for the other three runs; a room-return boundary; make the
  constrained designs buildable; shield each δR substitution for the cell it fills.

## Notes carried over from PADVANTG

`CalculateDR.cpp` in PADVANTG applies the quadrature weight twice in the contributon (total) term
(`qw² ψψ⁺`) but once in the scattering term. That under-weights absorption by roughly the number of
directions (128). It likely explains the borated-HDPE and iron/copper/boron results in the prelim.
Its scattering-matrix index order also needs checking against ADVANTG's `scatter()` convention.
