# Caribu: project log

A record of what was run on the caribu test problem, what was tried, what worked, what didn't,
and why the code looks the way it does. Written 2026-12-17 and kept up to date since, covering
the work from 2026-12-15 to 2026-12-19. The README holds the current status and how to run
things; this file keeps the reasoning and the cases behind it.

Figures are numbered in order. Each image also names its run in its title; runs are the folders
under `problems/caribu/runs/design/` (not in the repository), and the images come from
`problems/caribu/plot_design.py`.

## 1. Goal

PADVANTG (2019–2021) computed δR, the first-order change in a detector response for replacing the
material in one mesh cell by another, from ADVANTG/Denovo forward and adjoint angular fluxes.
The question for adjutant: can the same thing be done on open-source tools (OpenMC, OpenSn,
NJOY), and can a δR map then drive a design that measurably improves a response?

Short answer, as of this log: yes. On caribu the open-source chain reproduces the Monte Carlo
answer to about 0.5%, and a δR-guided loop with an adaptive trust region raised the response
×28.0, which OpenMC confirms (×28.2). The first, fixed-limit loop stopped at ×21 (OpenMC ×21.6).
On a cylindrical (r-z) version of the problem the same loop reaches ×28.3 (OpenMC ×29.0) in 19
minutes instead of almost 4 hours. Rounded to whole materials and read as five turned parts, that
design keeps ×28.1 in OpenMC. With the mass in the design volume limited to 50 kg (the
unconstrained design has 145) it reaches ×26.8; without beryllium the best is about ×21.8.

## 2. Environment

| Item | Version / setting |
|---|---|
| Machine | Windows 11, work in WSL; 24 threads, WSL memory raised mid-project to 28 GB + 16 GB swap |
| OpenMC | 0.16.0, ENDF/B-VIII.1 HDF5 data (Lmod module) |
| OpenSn | 1.0.1 (pyopensn), one Open MPI 4.1.8 with OpenMC |
| NJOY | 2016.80, run through `adjutant.njoylib` |
| ENDF-6 evaluations | ENDF/B-VIII.0, copied from `C:\Software\ENDF\ENDF-B-VIII.0` to WSL (VIII.1 ENDF-6 not on the machine) |
| MCNP / ADVANTG | MCNP 6.3.0, ADVANTG 3.2.1, used for comparison only (no MCNP inputs in the repo) |
| Source | beam-target (`source.toml`) |

Lessons from the environment:

- **Data on the Linux filesystem.** Nuclear data (the MCNP data, the ENDF-6 files, the NJOY
  library) were copied from Windows drives to WSL's own disk (`~/adjutant-data`) rather than
  read through `/mnt/c` or `/mnt/d`, to avoid slow cross-filesystem reads.
- **Memory caps.** OpenSn's memory use is the limiting resource. Runs were wrapped with a memory
  cap and watchdog so that one too large stops cleanly instead of exhausting WSL's memory.
- **Pushing from WSL.** git there uses `credential.helper store` (`~/.git-credentials`), which
  `gh auth switch` does not change. Pushes went out with
  `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push` until
  `gh auth setup-git` is run.

## 3. The test problem

Caribu is PADVANTG's problem 1, modeled on Argonne's 2019 studies of a neutron-induced fission
source for CARIBU (`problems/caribu/model.py`):

- A 320 keV deuteron beam, 2 cm across, stops in a 3.3 µm TiD₁.₅ film at x = 1 cm at the end of
  an evacuated aluminium beam tube, making D-D neutrons; the yield is fixed at 1e11 n/s.
- The tube sits in a 25 × 25 cm water moderator. Behind it: a 3 mm iron window in an iron frame,
  then a 5 mm thick, 10 × 10 cm U-235 target.
- The response is the U-235 fission rate density in the target. As in the original MCNP F4/FM
  tally, the target is a void cell, and U-235 enters only through the tally.
- The model is a 40 cm cube with vacuum boundaries.

The original MCNP deck was replaced by a native OpenMC model, with beam-target generating the
source instead of the deck's source tables. The MCNP files and the CARIBU report are not in the
repository.

## 4. What was run, in order

### 4.1 Monte Carlo reference

| Case | Result (fission rate density, /cm³-s) |
|---|---|
| OpenMC 0.16.0, ENDF/B-VIII.1, beam-target source, 10⁷ histories | 5.039e8 ± 0.38% |
| MCNP 6.3.0, ENDF/B-VIII.0, original source tables | 5.024e8 ± 0.24% (−0.3%, within statistics) |
| OpenMC, source emitted isotropically (what Sn sees) | 5.159e8 ± 0.19% |

The isotropic case is the reference for every Sn comparison: the Sn solves use an isotropic
volume source, so they must be compared with an isotropic Monte Carlo source, not the directed
beam.

### 4.2 Multigroup cross sections, first attempt: problem-weighted

`adjutant.mgxs` tallies multigroup cross sections from an OpenMC run of the problem itself,
weighted by that run's flux in each material. Settings: SCALE-44 groups cut at the top source
energy (41 groups), P3, 10⁷ histories.

- **Convergence:** water ≤ 1%; the thin iron and aluminium regions 1–3% in totals and 5–11% in
  the main scatter-matrix entries.
- **Response:** the group-collapsed response reproduces the continuous-energy answer exactly.
- **Drawback:** it needs an OpenMC run for every problem, which ADVANTG does not. This drove
  everything in 4.6.

### 4.3 OpenSn forward and adjoint solves

These were the hardest part: run time and memory, not correctness.

| Setting tried | Outcome |
|---|---|
| PADVANTG's full mesh, P3, upscatter | Does not fit in 28 GB: memory grows with cells × groups per groupset × flux moments |
| Full mesh, upscatter off | Runs; the answer differs from the coarse mesh by only 0.15% |
| Mesh coarsened ×2 (25 × 27 × 27 = 18,225 cells) | **Adopted.** 5.5× faster, 12.9 GB at P3 (5.3 GB at P1) |
| Mesh coarsened ×3 | Rejected: no cell centre falls in the source spot |
| Within-group DSA on the thermal groupset | Ran out of memory |
| Thermal groups split into several groupsets | Converged far too slowly |
| **Final settings** | KBA partition, fast groups in groupsets of 4 with polar angle aggregation, the 29 upscatter groups in one groupset with two-grid DSA only, 128 directions, P3, 12 ranks |

With those settings, the forward solve gives 5.07e8 (−1.7% against isotropic OpenMC) in about
90 s and 13 GB, and the adjoint agrees with it to 0.6%.

### 4.4 Comparison with ADVANTG 3.2.1

ADVANTG ran on the same coarse mesh: Denovo, its own 27-group library, step characteristics,
upscatter on, tolerance 1e-3.

| | Forward wall time | Forward estimate | Adjoint wall time | Adjoint estimate |
|---|---|---|---|---|
| ADVANTG / Denovo, 24 ranks | 69 s (24 s solve) | +1.9% | 46 s (5 s solve) | −71% |
| OpenSn, 12 ranks | 84 s | −1.6% | 59 s | −2.2% |

- **Cost per sweep:** each OpenSn sweep costs about 7× Denovo's per cell, direction and group
  (8 PWLD unknowns per cell against 1). Two-grid DSA makes up most of it by needing a third as
  many sweeps.
- **ADVANTG's adjoint with upscatter is wrong** on both meshes: its estimate is 0.28 of its
  forward one.
- **On PADVANTG's full mesh,** Denovo's forward solve takes 189 s and is 4.9% high. With
  upscatter off, as PADVANTG ran it, it takes 17 s and is 53% high. PADVANTG's original speed
  came partly from leaving out upscatter.

### 4.5 δR map

`adjutant.dr` computes per-cell sensitivities to the total and scatter cross sections from
OpenSn's saved angular fluxes and moments, then δR for every cell and candidate.

- **Cost:** with `--save-fluxes`, each solve takes about 2 minutes and 19 GB and writes 13 GB of
  angular fluxes. The map then takes about 70–110 s.
- **Check against OpenSn:** the sensitivity to the total cross section matches OpenSn's
  `CrossSectionSensitivityPostprocessor` to 1e-14.
- **Derivative check:** scaling one water cell by ±5% and re-solving at 1e-7 gives 9.14e6; the
  first-order prediction is 9.12e6 (0.2%).
- **Whole-cell swaps are past first order:**

  | Swap one cell (re-solved at 1e-7) | First-order δR | Re-solve |
  |---|---|---|
  | water → iron, moderator on the beam axis | −7.9% | −5.7% |
  | water → void, same cell | −1.8% | −0.9% |
  | iron window → water, on the axis | +0.18% | +0.38% |

  So the map is a gradient: it ranks cells and materials and gives the direction of change, not
  the size of a whole-cell swap. PADVANTG had the same limitation. This is why the design loop
  (4.7) moves fractions, not whole cells.

**From ADVANTG's fluxes as well** (`dr_map.py --solver advantg`):
- **Agreement:** the best and worst cells are the same as OpenSn's. The rank correlation is
  0.63–0.95 per candidate, and signs agree in 73–100% of significant cells.
- **Size of δR:** in the moderator ADVANTG's δR is 3–4× smaller, a consequence of its bad
  adjoint.
- **Conventions, found from the files:** Denovo stores the adjoint physically oriented on a
  reversed quadrature, GIP moments include 2ℓ+1, and ADVANTG's adjoint source leaves out the
  tally's 1/volume.

**A PADVANTG bug, found on the way:** `CalculateDR.cpp` applies the quadrature weight twice in
the total (contributon) term but once in the scatter term. That under-weights absorption by about
the number of directions (128), and likely explains the odd borated-HDPE and iron, copper and
boron results in the prelim.

### 4.6 Cross sections for the candidates: four libraries

The δR candidates are 15 materials plus void: air, Al 6061, Be, BeO, B, graphite, NRC concrete,
Cu, Gd, Fe, borated and plain polyethylene, D₂O, H₂O, Zircaloy-4. Each library was tried in turn,
and each fixed the previous one's main flaw.

| Library | How | Result on caribu (OpenSn forward vs isotropic OpenMC) | Why it was replaced |
|---|---|---|---|
| Problem-weighted (`mgxs.py`) | OpenMC run of the problem | −1.7% | Needs an OpenMC run per problem |
| Monte Carlo generic, per material (`generic_mgxs.py`) | Each material in a 1 cm sphere fed NJOY's standard weighting spectrum; density scaled to about one mean free path at thermal | (used for δR only) | Per material, not per nuclide; thin and absorbing materials poorly converged |
| Monte Carlo generic, per nuclide (`xslib.py`) | Per nuclide and bound form, 256 groups, P5, a ladder of densities a factor 10 apart | +2.6% | Spheres about 1 mfp thick shield resonance peaks: Gd-157's resonance groups half the true value, an iron group a third low |
| **NJOY, per nuclide (`njoylib.py`)** | RECONR, BROADR, THERMR, GROUPR (IWT=4, P5), 256 groups, 9 σ₀ values; 628 entries in about 11 minutes on 20 cores, 267 MB | +0.8% infinite dilution; −0.5% shielded; **+0.04%** with the iron window's slab escape term | Current default |

What happened along the way:

- **Air** needed densities above full density (×1930) to collide at all in a 1 cm sphere. Its
  error fell from 105% to 5%.
- **Gd and B** were diluted 1000× and 100× for their thermal absorption, so fast neutrons rarely
  scattered in them.
- **The full Monte Carlo per-nuclide build** was started, then stopped after 9 of 32 batches when
  NJOY turned out faster, noise-free and unshielded.
- **B-10 at 4–8 MeV:** NJOY's total is 0.21 b above OpenMC's, exactly one (n,t) reaction. It
  appears twice in the evaluation (MT105 and MT113), and OpenMC counts it once.
- **Bondarenko self-shielding** (`xslib.shielded`): each nuclide's background σ₀ comes from the
  rest of the mixture, iterated to convergence, with an optional escape term (1 / mean chord)
  for a lump.
- **The default chain (`library.py`):** every material is mixed, shielded and collapsed from the
  NJOY library, with the iron window and the aluminium tube wall as 3 mm slabs. The result is
  5.187e8, +0.54% on OpenMC, with the adjoint within 0.01%. Of the change from +0.04%:
  - 0.38 points is the response: U-235 σf from NJOY with the generic spectrum, ENDF/B-VIII.0
    against the reference's VIII.1;
  - 0.1 point is the aluminium wall's shielding.

  The whole deterministic chain now needs no OpenMC run and takes about 7 minutes.

### 4.7 Design loop

`design.py` repeats: forward and adjoint solves, δR map, then move the best cells toward their
best candidate.

**Attempt 1: whole-cell swaps. Failed.** The first move filled the cell just behind the target
with gadolinium, predicted +32%. The re-solve gave +0.23%. Strong absorbers are far outside first
order.

**Attempt 2: fractional fills under a trust region. Works.**

- **Mixtures:** each cell holds volume fractions of the 16 candidates, mixed linearly in
  macroscopic cross sections.
- **Trust region:** a move takes a fraction df of the way to the best candidate, limited by the
  change in the cell's optical thickness: df · max_g |ΔΣt| · chord ≤ τ = 0.5, in steps of 0.05.
- **Ranking:** cells are ranked by df · δR and taken until the predicted gain reaches a budget
  (`--step` × R) or `--max-cells`.
- **Rejection:** a step that lowers R is undone and τ halved. This never happened.
- **Frozen cells:** the source, the target, and the beam tube with its wall, which the beam needs.

Run `runs/design/loop`, in three stretches:

| Iterations | Settings | What happened |
|---|---|---|
| 0–4 | step 5%, max 2,000 cells | Graphite at 90% in cells just behind the target; actual gain about 0.8 of predicted |
| 4–18 | step 20%, max 2,000 cells | A BeO and graphite reflector and polyethylene moderator build up; predicted +20.0% every step, actual within about a point; ×13.4 |
| 19–36 | step 20%, max 20,000 cells, stop at < 0.5% predicted | Converged at iteration 36: ×21.0 |

Per-iteration history (gain relative to the previous response):

| it | R × start | actual | predicted | cells moved | | it | R × start | actual | predicted | cells moved |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.05 | +5.1% | +6.5% | 2 | | 19 | 14.69 | +9.7% | +10.3% | 4,867 |
| 2 | 1.10 | +4.6% | +5.8% | 2 | | 20 | 16.26 | +10.7% | +11.4% | 2,421 |
| 3 | 1.15 | +4.3% | +5.5% | 2 | | 21 | 17.17 | +5.6% | +5.5% | 1,364 |
| 4 | 1.19 | +4.0% | +5.0% | 11 | | 22 | 17.69 | +3.0% | +3.3% | 1,066 |
| 5 | 1.41 | +17.8% | +21.9% | 15 | | 23 | 18.15 | +2.6% | +2.6% | 937 |
| 6 | 1.65 | +17.7% | +20.9% | 26 | | 24 | 18.55 | +2.2% | +2.2% | 819 |
| 7 | 1.97 | +19.0% | +20.4% | 41 | | 25 | 18.89 | +1.8% | +2.1% | 686 |
| 8 | 2.32 | +17.9% | +20.0% | 55 | | 26 | 19.23 | +1.8% | +1.7% | 524 |
| 9 | 2.76 | +18.7% | +20.0% | 70 | | 27 | 19.48 | +1.3% | +1.3% | 442 |
| 10 | 3.24 | +17.5% | +20.1% | 102 | | 28 | 19.66 | +0.9% | +1.1% | 390 |
| 11 | 3.86 | +19.1% | +20.0% | 140 | | 29 | 19.89 | +1.2% | +1.0% | 334 |
| 12 | 4.62 | +19.7% | +20.0% | 203 | | 30 | 20.05 | +0.8% | +0.9% | 322 |
| 13 | 5.54 | +19.9% | +20.0% | 321 | | 31 | 20.21 | +0.8% | +0.9% | 311 |
| 14 | 6.69 | +20.7% | +20.0% | 492 | | 32 | 20.38 | +0.9% | +0.9% | 296 |
| 15 | 8.02 | +20.0% | +20.0% | 809 | | 33 | 20.55 | +0.8% | +0.8% | 308 |
| 16 | 9.59 | +19.6% | +20.0% | 1,490 | | 34 | 20.73 | +0.9% | +0.8% | 300 |
| 17 | 11.51 | +20.0% | +20.0% | 2,000 | | 35 | 20.90 | +0.8% | +0.8% | 278 |
| 18 | 13.39 | +16.3% | +16.0% | 2,000 | | 36 | 21.01 | +0.5% | +0.6% | 236 |

The converged design changes 6,699 cells. In net volume:
- **Added:** +14,600 cm³ BeO, +3,000 graphite, +2,100 polyethylene, +880 Be, +240 D₂O.
- **Removed:** 17,300 cm³ void, 2,500 water, 1,000 iron.

The picture: a large BeO shell with graphite at its corners around the target region,
polyethylene between source and target, D₂O just in front of the target, and the iron plate
removed. Each iteration costs about 6 minutes (forward 126 s, adjoint 138 s, δR map about 110 s),
so the run took about 3.5 hours.

![Figure 1](img/mix-xy.png)

**Figure 1.** Fixed-limit 3D run (`loop`): material mix on the z = 0 mid-plane at iterations 0, 3,
9, 18, 27 and 36. Colours blend by volume fraction; white is void; outlines are the source (left)
and the target (right).

![Figure 2](img/volumes.png)

**Figure 2.** Fixed-limit 3D run (`loop`): net volume change of each material against iteration
(top), and the response as a multiple of the start (bottom).

Each material's fraction on its own, at the same iterations:
[img/fractions-xy.png](img/fractions-xy.png). `plot_design.py` also makes an animation (not in
the repository).

### 4.8 OpenMC check of the designs

`check_design.py` turns the Sn mesh into a voxel model in OpenMC:
- each cell is its mixture of the real materials' nuclides by volume fraction, with their
  thermal-scattering tables;
- continuous energy, the same isotropic source, 10⁷ histories, about 2 minutes a run;
- U-235 fission tallied over the target voxels.

| Design | OpenMC voxel model | Sn | Sn vs OpenMC |
|---|---|---|---|
| Start (the real model: 5.159e8 ± 0.19%) | 5.183e8 ± 0.26% | 5.187e8 | +0.08% |
| Iteration 18 | 7.148e9 ± 0.11% | 6.944e9 | −2.85% |
| Iteration 36 (converged) | 1.1178e10 ± 0.08% | 1.0898e10 | −2.50% |
| **Gain, 0 → 36** | **×21.57** | **×21.01** | |

- **The gain is real:** OpenMC, with different physics and data, finds slightly more than Sn.
- **The Sn error** grows to about 2.5–3% low once the reflector is in, and then stops growing.
  Likely causes: linear mixing without re-shielding, and the thermal scattering in BeO and
  graphite.
- **A bug fixed on the way:** voxels mixing Be metal and BeO failed, because OpenMC allows one
  thermal-scattering table per nuclide in a material. The larger component's table is now kept
  for any shared nuclide, not just hydrogen.

## 5. Did the loop need 36 iterations? No

From about iteration 7, actual over predicted stayed between 0.87 and 1.13 every step. The
predictions were good enough for much larger steps. But three fixed limits set the pace, one
after another, and none of them ever loosened:

| Iterations | What held it back | Evidence |
|---|---|---|
| 1–4 | The 5% budget per step | Every step took exactly the budget |
| 5–18 | The 20% budget, then the 2,000-cell cap at 17–18 | Predicted gain 20.0% every step |
| 19–36 | τ = 0.5, how far a cell may move per step | Every allowed move was taken; cells crept 0.05–0.15 per step |

The last 13 iterations (24–36) took ×18.6 to ×21.0, about 13% more for a third of the run. τ
could only shrink on a rejected step, and none was rejected, so it never changed.

Proposed, not yet implemented or measured:
1. **Adaptive trust region.** Grow the budget and τ (×2) when actual/predicted is near 1; shrink
   them, and reject, when it falls below about 0.5.
2. **Forward solve first.** Skip the adjoint and the δR map on a rejected step, so an aggressive
   try costs about 2 minutes, not 6.
3. **A looser stop if close is good enough.** At 2% predicted per step the run would have ended
   near iteration 24, at ×18.6 (88% of the final result).
4. **Cheaper iterations:**
   - warm-start each solve from the previous fluxes (OpenSn's support for this not yet checked);
   - looser tolerances early on;
   - a faster δR map.

1 and 2 were then added and the loop rerun from iteration 0: section 5.1.

### 5.1 The adaptive rerun

`design.py` now keeps an accepted design and a proposal. After each forward solve, actual over
predicted gain decides:
- **under 0.25, or a loss:** rejected; step and τ halve, and a new proposal comes from the δR map
  already in hand (no adjoint, no map), so a rejection costs one forward solve, about 2 minutes;
- **0.25 or more:** accepted; at 0.75 or more, step and τ double (to 200% and 8). Then adjoint,
  δR map, next proposal;
- **converged** when a proposal predicts under 0.5% even with τ widened to 8 (widening needs no
  solve).

Checked first offline on the fixed-limit run's final design: at τ 0.5 the new proposal step gave
exactly that run's last proposal (236 moves, +0.50%), while τ 1, 2 and 4 predicted +3.4%, +7.9%
and +15.5%. So ×21 had been an artifact of τ stuck at 0.5.

Run `runs/design/adaptive`, from the start:

| Iterations | × start | What happened |
|---|---|---|
| 1–9 | 1.05 → 1.94 | Ratios 0.65–0.70, just under 0.75: limits grew only twice |
| 10–17 | 2.2 → 23.5 | Grew at 12, 15, 16; iteration 16 changed 13,934 cells, 17 gave ratio 1.11 |
| 18–22 | 23.5 → 27.5 | Two rejections (18, 20), τ back to 2, then +4% a step |
| 23–37 | 27.5 → 27.95 | 9 rejections; +1.7% in 100 minutes |

Converged at iteration 37: R = 1.4498e10, ×27.95, 38 iterations (10 rejected), 224 minutes.
OpenMC (voxel model, 10⁷ histories):

| Design | OpenMC | Sn | Sn vs OpenMC |
|---|---|---|---|
| Iteration 17 | 1.2413e10 ± 0.09% (×23.95) | 1.2195e10 (×23.51) | −1.76% |
| Iteration 37 | 1.4592e10 ± 0.08% (×28.16) | 1.4498e10 (×27.95) | −0.65% |

The design is net +44,100 cm³ BeO, +12,500 polyethylene, +1,700 iron, +800 Be, +350 D2O and
+80 graphite, replacing 44,900 cm³ void and 14,600 water; 17,167 cells changed. Against the
fixed-limit design: far more BeO and polyethylene, almost no graphite, and some iron added back.

![Figure 3](img/adaptive-mix-xy.png)

**Figure 3.** Adaptive 3D run (`adaptive`): material mix on the z = 0 mid-plane at iterations 0,
12, 15, 16, 17 and 37.

![Figure 4](img/adaptive-volumes.png)

**Figure 4.** Adaptive 3D run (`adaptive`): net volume change of each material, and the
response; crosses mark rejected steps.

Each material's fraction, per iteration:
[img/adaptive-fractions-xy.png](img/adaptive-fractions-xy.png).
Iterations 16 and 17 did nearly all of it: a BeO shell filling most of the free volume, water
removed from around the beam tube, polyethylene and D2O packed between source and target. Later
steps traded some of that BeO for polyethylene and iron at the edges and put Be around the tube.

Wall time was no better than the fixed-limit run's (224 minutes against about 3.5 hours), for a
better answer. Two flaws in the stopping rule caused the long tail: a proposal under 0.5% widened
τ, often right after a rejection, and the wider step was rejected in turn, halving step and τ
again. Fixed afterwards; the r-z runs (sections 5.2–5.4) use these rules, but the 3D run has not
been repeated with them:
- grow at a ratio of 0.6, not 0.75 (most early steps got 0.65–0.70);
- also stop after two accepted steps in a row each gaining under 1% (on this run: iteration 25,
  ×27.79, 146 minutes);
- no widening of τ right after a rejection.

### 5.2 r-z: the cylindrical caribu

The beam runs along one axis and the design was already nearly symmetric about it, so the problem
was redone in r-z. `model.py --cylindrical` turns every square section into a circle of the same
area about the beam axis: world r < 22.57 cm, moderator 14.10, tube 3.385, tube wall 3.723, window
opening 8.463, target 5.642 (still 50 cm³). It is a different problem from the square one, so it
has its own reference: OpenMC, isotropic source, 10⁷ histories, 5.176e8 ± 0.20% (square model
5.159e8).

**Solver.** OpenSn's `DiscreteOrdinatesCurvilinearProblem` (marked experimental) solves r-z with a
GLC product quadrature over η ≥ 0, but rejects adjoint mode ("only for Cartesian geometry"). The
adjoint is instead a forward solve with each material's scattering matrix transposed, the groups
in reverse order and the response as source; its flux is the adjoint's with directions reversed.
`sn_rz.py`, mesh 27 r × 43 x (PADVANTG's axial planes, a radial plane on every radius), P3:

| Quadrature, mesh | Forward vs OpenMC | Adjoint vs OpenMC | Forward vs adjoint | Solve, 12 ranks |
|---|---|---|---|---|
| 8×16, 1,161 cells | +1.75% | +1.37% | 0.37% | 4.6 s |
| 8×16, 4,644 cells | +1.56% | +1.18% | 0.37% | 17.6 s |
| 16×32, 1,161 cells (default) | +0.30% | +0.19% | 0.10% | 12.7 s |
| 16×32, 4,644 cells | +0.03% | −0.07% | 0.10% | 46.3 s |

The error is mostly angular, and the forward-adjoint gap shrinks with the quadrature, so it is the
r-z angular discretisation, not the transposed adjoint. The 3D coarse mesh, for comparison: +0.54%,
about 130 s a solve.

**δR** (`adjutant/dr_rz.py`): the physical PWLD mass matrix 2π ∫ bᵢ bⱼ r dA per cell (it
reproduces OpenSn's own target integral to machine precision); the transposed-problem flux mapped
back by reversing groups and pairing each direction with (−Ω_r, −Ω_x, η); and the scattering term
through the quadrature's moment-to-discrete operator, so it doesn't depend on how the r-z
quadrature normalises its moments. Against direct re-solves (`sn_rz.py --substitute`):

| Change | Cells | Predicted | Re-solve | Ratio |
|---|---|---|---|---|
| 10% iron in the void around the moderator | 36 | +0.230% | +0.226% | 0.98 |
| Water at 90% density near the source | 14 | −1.34% | −1.38% | 1.03 |
| 10% BeO in the ring around the target | 12 | +6.11% | +5.93% | 0.97 |
| 1% polyethylene behind the target | 18 | +5.78% | +5.67% | 0.98 |
| 10% polyethylene, same cells | 18 | +57.8% | +48.3% | 0.84 |
| Full polyethylene, same cells | 18 | +578% | +252% | 0.44 |

Sensitivities and a map of all 16 candidates take about 4 s together.

**Design loop** (`design.py --geometry rz`, the r-z mesh as [ir, ix, 1] so the proposal code is
unchanged; frozen: source, target, and the tube with its side wall, r < 3.723 cm, x < 1.05 cm):
21 iterations, 5 rejected, 19 minutes, about 50 s an iteration. It grew the limits quickly,
reaching ×23.9 by iteration 8 (7.6 minutes), then had three rejections in a row and crept from
×25 to ×28.3; it stopped after two accepted steps in a row each gained under 1%.

| | 3D adaptive | r-z |
|---|---|---|
| Iterations (rejected) | 38 (10) | 21 (5) |
| Wall time | 224 min | 19 min |
| Final gain, Sn | ×27.95 | ×28.34 |
| Final gain, OpenMC | ×28.16 | ×29.03 |
| Sn vs OpenMC, final design | −0.65% | −2.24% |

![Figure 5](img/rz-mix.png)

**Figure 5.** r-z run without limits (`rz`): material mix on a section through the beam axis (r
mirrored about the axis) at iterations 0, 4, 6, 7, 8 and 20.

![Figure 6](img/rz-volumes.png)

**Figure 6.** r-z run without limits (`rz`): net volume change of each material, and the
response; crosses mark rejected steps.

Each material's fraction, per iteration: [img/rz-fractions.png](img/rz-fractions.png). The design
grew from the target outward: polyethylene behind and around the target by iteration 7, then in
one step (8) BeO filled nearly all the free volume, nearly all the water went, Be lined the beam
tube and D2O sat in front of the target. Later steps traded BeO at the outer edge for polyethylene, leaving
a BeO body inside a polyethylene skin, and removed the iron frame. The same idea as the 3D design
(section 5.1): a BeO reflector with polyethylene and D2O moderating close to the target.

OpenMC check (`check_design.py --geometry rz`, the design as nested rings, 10⁷ histories): start
5.185e8 ± 0.27% (Sn +0.12%), iteration 20 1.505e10 ± 0.09% (Sn −2.24%). The two geometries
differ, so ×29.0 and ×28.2 are not directly comparable, but both land near ×28–29, and the r-z
designs are axisymmetric by construction, which a lathe can make.

### 5.3 A buildable version of the r-z design

The r-z design (section 5.2) is rings of fractional mixtures. `buildable.py` turns it into whole
materials in stages and re-solves each; `check_design.py --geometry rz` checks them in OpenMC
(10⁷ histories; gain on the OpenMC start, 5.185e8):

| Stage | Parts | Profile steps | Sn R | OpenMC R | × start (OpenMC) | Sn vs OpenMC |
|---|---|---|---|---|---|---|
| Fractional (iteration 20) | — | — | 1.4713e10 | 1.5050e10 ± 0.09% | ×29.03 | −2.24% |
| Rounded: each cell's largest component | 16 | 61 | 1.4456e10 | 1.4789e10 ± 0.09% | ×28.52 | −2.25% |
| Smoothed: 3×3 majority, then parts under 4 cells merged | 10 | 57 | 1.4412e10 | 1.4782e10 ± 0.11% | ×28.51 | −2.50% |
| Five turned parts | 5 | 7 | 1.4363e10 | 1.4587e10 ± 0.09% | ×28.14 | −1.53% |

1,025 of the 1,161 cells already had one material at 75% or more, so rounding costs only 1.7%.
A part is a connected region of one material; in r-z it is a solid of revolution with a stepped
profile, and the profile steps count how many changes of radius a lathe would cut.

![Figure 7](img/rz-build-mix.png)

**Figure 7.** The r-z design made buildable (`rz-build`): the fractional design (iteration 20 of
`rz`), rounded, smoothed, and as five turned parts. Gains in the panel titles are Sn.

The five parts (`parametric.py`, dimensions on mesh planes, in cm; the frozen source, beam tube
and target are unchanged):

| Part | Shape | Volume | Mass |
|---|---|---|---|
| BeO body | fills the free volume inside the skin | 38,700 cm³ | 117 kg |
| Polyethylene skin | r > 19.4, x < −17.1 and x > 18.0 | 23,500 cm³ (both PE parts) | 22 kg (both) |
| Be sleeve | on the beam tube, r < 5.64, −8.3 < x < 1.05 | 525 cm³ | 1.0 kg |
| Polyethylene moderator | r < 7.05, 1.05 < x < 9.9, around the target | (above) | (above) |
| D2O disc | r < 5.64, 4.5 < x < 7.4, against the target | 286 cm³ | 0.3 kg |

`parametric.py` then tried to tune the nine dimensions with δR: the predicted change of moving
each by one mesh plane is the sum of δR over the cells that change material. The three best moves
(moderator one plane longer, moderator one ring wider, D2O disc one plane thicker) were predicted
at +1.1%, +1.1% and +0.8% and gave −0.33%, −0.40% and −0.28%. A one-plane move swaps 9–24 cells
whole, far outside where first order holds (section 5.2's full-density case gave 0.44 of its
prediction), and the design sits near a local optimum where the true first-order change is small.
So the five-part design is kept as read off the smoothed one.

### 5.4 Design constraints

`design.py` now takes limits (section 5.2's mesh, OpenMC checks on the ring model, 10⁷ histories;
gain on the OpenMC start, 5.185e8):

- `--max-mass KG`: mass of everything in the free cells; `--mass-of ID KG` for one material.
- `--exclude ID ...`: no cell may move toward these candidates.
- `--keep-out R0 R1 X0 X1` (3D: six numbers): cells inside keep their start material.

A mass limit enters the proposal as a multiplier λ: cells are ranked by df × δR − λ × (mass
change), and the smallest λ that meets the limit is found by bisection. If the moves the step
budget allows still break a limit, the moves that free mass are taken first and any that would
break it are skipped. Near the limit the loop trades mass: it takes a little response out of a
cell far from the target to put the mass in one close to it. Tested offline on the r-z run's
final δR map: every limit holds, and a 5 kg cut below the current mass costs almost none of the
predicted gain.

The start design has 35.2 kg in the free cells (15 kg of water, 20 kg of iron frame).

| Run | Limits | Iterations (rejected) | Minutes | Mass in free cells | Sn × start | OpenMC R | OpenMC × start | Sn vs OpenMC |
|---|---|---|---|---|---|---|---|---|
| `rz` (section 5.2) | none | 21 (5) | 19 | 145 kg (124 BeO, 19 PE, 2 Be) | ×28.34 | 1.505e10 ± 0.09% | ×29.03 | −2.24% |
| `rz-50kg` | ≤ 50 kg | 20 (4) | 16 | 50.0 kg (25 Be, 15 PE, 9.5 BeO, 0.4 D2O) | ×26.12 | 1.390e10 ± 0.08% | ×26.81 | −2.46% |
| `rz-nobe` | no Be, no BeO | 22 (7) | 18 | 462 kg (291 Cu, 156 Fe, 9.5 graphite, 2.7 PE, 2.5 D2O) | ×21.34 | 1.133e10 ± 0.08% | ×21.85 | −2.23% |
| `rz-nobe-50kg` | no Be or BeO, ≤ 50 kg | 21 (6) | 15 | 50.0 kg (23 PE, 14 D2O, 13 graphite) | ×20.89 | 1.131e10 ± 0.10% | ×21.81 | −4.08% |

What they show:

- **Mass is cheap to cut.** A third of the mass keeps 92% of the gain (×26.8 against ×29.0). With
  mass limited, the loop swaps most of the BeO for beryllium metal, which is 40% lighter for a
  similar reflector, and leaves the outer volume empty (Figure 8 against Figure 5).
- **Beryllium is worth about ×7.** Without Be or BeO the best is about ×21.8.
- **Without a limit, the loop wastes mass.** The Be-free run without a mass limit built a 450 kg
  copper and iron reflector (Figure 9), and it gains nothing over the 50 kg Be-free design
  (Figure 10; ×21.85 against ×21.81). Unconstrained designs are worth a mass limit even when mass is not the concern.
- **Sn error:** the Be-free 50 kg design, with much D2O and graphite and partly filled cells, has
  the largest Sn error so far, −4.1%.

![Figure 8](img/rz-50kg-mix.png)

**Figure 8.** r-z run with the mass limited to 50 kg (`rz-50kg`), iterations 0, 7, 8, 9, 13 and
19. Be (yellow) replaces most of the BeO (orange) of Figure 5, and the outer volume stays empty.

![Figure 9](img/rz-nobe-mix.png)

**Figure 9.** r-z run without Be or BeO and without a mass limit (`rz-nobe`), iterations 0, 7, 8,
12, 16 and 21. Iron (violet) and copper (dark grey) fill the outer volume, around graphite, D2O
and polyethylene near the target.

![Figure 10](img/rz-nobe-50kg-mix.png)

**Figure 10.** r-z run without Be or BeO and with the mass limited to 50 kg (`rz-nobe-50kg`),
iterations 0, 7, 8, 11, 14 and 20. Polyethylene, D2O and graphite, much of it in partly filled
cells (pale colours) or mixed with air, and no metal reflector.

The constrained designs are fractional mixtures; `buildable.py` (section 5.3) is written for the
unconstrained run's five parts and has not been applied to them.

### 5.5 A newer candidate list

The candidates so far were PADVANTG's 15 materials. Each problem now has its own list
(`problems/caribu/materials.py`, `SETS`), and caribu's new default (`CANDIDATES`, 14) drops the
materials that cannot help a fission rate and adds the dense and hydride materials added for
the shield problem ([shield-log.md](shield-log.md), section 4.2):

- **Dropped:** air (void already); elemental B, borated polyethylene and Gd (absorbers lower the
  fission rate); Zircaloy.
- **Added:** lead (189), TiH₂ (364), tungsten (369) and ZrH₂ (409), PNNL entries.

`library.py` writes both libraries, `runs/mgxs/njoy.h5` (PADVANTG's list, still the solves'
default, so the earlier runs reproduce) and `njoy-reflector.h5` (the new list); `design.py
--library` picks one. Each run saves its candidate order (`candidates.json`), so its plots and
OpenMC checks read it correctly whichever library it used.

The r-z loop rerun with the new list (`rz-reflector`, no limits; same mesh and checks as section
5.2):

| Run | Candidates | Iterations (rejected) | Minutes | Sn × start | OpenMC R | OpenMC × start | Sn vs OpenMC |
|---|---|---|---|---|---|---|---|
| `rz` (section 5.2) | PADVANTG's 15 | 21 (5) | 19 | ×28.34 | 1.505e10 ± 0.09% | ×29.03 | −2.24% |
| `rz-reflector` | new 14 | 23 (6) | 19 | ×28.57 | 1.512e10 ± 0.10% | ×29.17 | −1.91% |

The new list changes almost nothing: 0.5% more in OpenMC, outside OpenMC's uncertainty but
small next to the Sn error. The design (Figure 11) is section 5.2's: a BeO body
(39 L, 118 kg), a polyethylene skin and moderator (22 L), a D₂O layer before the target and a Be
sleeve on the beam tube. Of the new materials only ZrH₂ is used, 0.8 L just behind the source,
where it beats polyethylene as a moderator. Lead, tungsten and TiH₂ are practically unused:
dense metals cannot compete with BeO as a reflector here. Dropping the absorbers changed nothing
in the result; it only takes five useless options away from every move.

![Figure 11](img/rz-reflector-mix.png)

**Figure 11.** r-z run with the newer candidate list (`rz-reflector`), iterations 0, 4, 6, 7, 8
and 22. ZrH₂, TiH₂ and W share the grey.

## 6. Dead ends and why

| Tried | Why it was dropped |
|---|---|
| Keeping the converted MCNP model and its source tables | Replaced by a native OpenMC model with a beam-target source; no MCNP files in the repo |
| OpenSn on PADVANTG's full mesh, P3, upscatter | Doesn't fit in 28 GB; the ×2 coarse mesh changes the answer by 0.15% |
| Within-group DSA on the thermal groupset | Out of memory |
| Thermal groups in several groupsets | Too slow to converge |
| Problem-weighted libraries | Need an OpenMC run per problem |
| Monte Carlo generic libraries | Noise, and self-shielded resonance peaks |
| Whole-cell swaps in the design loop | First order fails: Gd predicted +32%, gave +0.23% |
| Fixed step budget and τ | Stopped at ×21 where the adaptive loop reached ×28 (section 5) |
| Tuning part dimensions with δR | Whole-material one-plane moves: predicted about +1%, lost about 0.3% (section 5.3) |

## 7. Caveats

- **Nuclear data:** the NJOY library is ENDF/B-VIII.0; the OpenMC reference is VIII.1.
  Agreement at the few-tenths-of-a-percent level is partly fortunate.
- **Mixed cells:** they are mixed linearly in macroscopic cross sections, with no re-shielding
  for the mixture; δR substitutions are not shielded for the cell they fill either.
- **Buildable or constrained, not yet both:** the five-part r-z design (section 5.3) is whole
  materials in turned shapes but has 117 kg of BeO; the constrained designs (section 5.4) are
  fractional mixtures. No tolerances, gaps, cladding or supports are modelled.
- **No fission term in δR:** U-235 is not a candidate.

## 8. Open items

- Rerun the adaptive loop with the fixed growth and stopping rules (section 5.1) to measure them.
  The r-z run (section 5.2) used them; a 3D rerun would isolate their effect.
- Make the constrained designs buildable (section 5.3's stages on a section 5.4 run).
- A cost limit (cost per kg per material) alongside the mass limit.
- Rebuild the NJOY library from ENDF/B-VIII.1, which also adds about 80 thermal-scattering tables.
- Shield each δR substitution for the cell it fills (the cell's chord as escape term).
- A second test problem: done, a neutron shield, in [shield-log.md](shield-log.md).
