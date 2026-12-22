# Standard problems: project log

One geometry for every test problem, so that designs for different objectives and sources can
be compared directly. Two problems use it so far: **moderator** (raise the U-235 fission rate in
the tally; it replaces caribu's role) and **shield** (lower the neutron + photon dose rate in the
tally). Each runs with a D-D or a D-T source. This log covers the setup, the accuracy checks
(which turned up three errors, two of which had been cancelling), the first four design
runs, and the work on the D-T shield that followed: trial moves to escape a local optimum, and
the finding that P3 scattering is not enough for 14 MeV neutrons in tungsten, and a
coarse-first loop that reaches the same shield in half the time. Last, the moderator's tally
became free to move, which more than doubled its D-D fission rate, and got a mesh graded towards
the source, which halved the Sn error there (Section 7).

Code: `adjutant/standard.py` (layout, library, Sn, design, OpenMC check), `scripts/standard.py`
(command line), `adjutant/cadis.py` (weight windows), `adjutant/gammalib.py` (gamma data).
Problems: `problems/standard/<name>/problem.toml`.

## 1. The layout

![Figure 1](img/standard-geometry.png)

*Figure 1: the start design on a section through the axis, with the Sn mesh (17 × 28 cells).
Mirrored about r = 0.*

All dimensions in cm, in r-z about the beam axis (x):

| Part | Where | Material |
|---|---|---|
| World | r < 30, −15 < x < 37; vacuum outside | |
| Source tube | r < 2.5, −15 < x < 0 | void |
| Tube wall | 2.5 < r < 3, −15 < x < 0.5 | SS304 (PNNL 331) |
| End cap | r < 2.5, 0 < x < 0.5 | SS304 |
| Source | 320 keV deuterons, beam radius 1, on a TiD₁.₅ or TiT₁.₅ film on the cap's inner face (x = 0), 10¹¹ n/s | |
| Tally | r < 5, 20 < x < 22 | void |
| Design region | everything else, 459 cells | water (PNNL 392) at the start |

The source is made by beam-target (`scripts/standard.py PROBLEM source --source DD|DT`). The Sn
solves and the OpenMC references emit its spectrum isotropically; `openmc --anisotropic` uses
the real directions.

- **Moderator:** response is the U-235 fission rate per atom (infinitely dilute, in the tally),
  maximized. Candidates: Be, BeO, graphite, concrete, Fe, Cu, Pb, PE, TiH₂, W, D₂O, H₂O, ZrH₂
  and void (no absorbers: they can only lower a fission rate).
- **Shield:** response is the effective dose rate, ICRP 116 anterior-posterior (OpenMC's
  `dose_coefficients`), neutrons plus the photons they make, minimized. Candidates: B₄C, Cu, Fe,
  Pb, borated PE, PE, SS304, TiH₂, W, H₂O, ZrH₂, Li-6 PE (1001), concrete and void.

Starting from water everywhere lets the materials evolve in every direction; caribu's start
(water plus an iron frame) had no reason to be kept.

## 2. Settings and their cost

- **Groups:** 109 neutron groups, "fast-fine": SCALE-44 below 100 keV, the library's fine
  groups above (Section 4.2), plus 24 gamma groups for the shield.
- **Scattering order:** P3 for the moderator, where a real P5 library changes the D-D answer by
  0.08%. P5 for the shield (`order = 5` in its `problem.toml`; Section 6.3).
- **Mesh and directions:** 2 cm cells and 32 × 64 directions. On the moderator with D-D, 1 cm
  cells changed the answer by under 1%, 48 × 96 directions by under 0.1%, and the 44-group set
  was 2.3% low. A solve takes 35–75 s on 12 ranks (222 s at the first settings).
- **One run at a time:** two loops side by side on 12 ranks each took as long in total as one
  after the other (12 physical cores; the sweeps are memory-bound), and each result came twice
  as late.

## 3. CADIS weight windows for the OpenMC checks

`adjutant/cadis.py` makes ADVANTG-style weight windows from the Sn adjoint: target weight
φ⁺(source) / φ⁺(r, x, E), lower bound 2w/(1 + 5), the r-z importance mapped onto a 3D mesh;
photon windows from the gamma groups. `openmc --cadis` and `check --cadis` run the adjoint and
then OpenMC with them. With D-D at 10⁷ histories:

| | Analog | CADIS | Figure of merit |
|---|---|---|---|
| Moderator | ± 0.65%, 366 s | ± 0.12%, 391 s | 27× |
| Shield | ± 0.38%, 406 s | ± 0.32%, 77 s | 7× |

The adjoint solve adds 50–100 s. The shield's photon windows are weak (photon dose ± 0.87%
against ± 0.29% analog).

## 4. Getting Sn to agree with OpenMC

The first comparisons looked good, at 0.1–0.5% on three of the four cases. That turned out to be
luck: two errors cancelled. Finding them took the steps below.

### 4.1 Nuclear data

OpenMC's data is ENDF/B-VIII.1; the NJOY library had been built from ENDF/B-VIII.0. VIII.1 has
a new O-16 evaluation, with 0.25 b more photon production at 14 MeV (38% more gammas from oxygen
in a D-T case) and 30% less absorption there. The library is now built from VIII.1
(~/adjutant-data/njoy81; VIII.0 kept in njoy80), so the codes compare like with like. All earlier
Sn/OpenMC comparisons in this project, caribu included, mixed the two evaluations.

### 4.2 The D-D line

Uncollided transmission through 20 cm of water, group-averaged against pointwise, was 0.888 for
D-D (11% low) and 1.003 for D-T. The D-D source is a narrow line (2.0–3.2 MeV) crossing oxygen's
resonances, which 100–200 keV groups smear. The library now adds 50 keV groups across
1.8–3.4 MeV (287 fine groups; transmission 0.998). That recovered only about 1% of the
moderator's answer.

### 4.3 The source position

The Sn source filled the whole 0.5 cm cap, which put it 0.25 cm nearer the tally than
beam-target's source, a 5 µm film on the cap's inner face. That made every Sn result 3–7% high.
It is now a 0.05 cm layer at the face (`SOURCE_DEPTH`).

### 4.4 Lost thermal neutrons

With the source fixed, the moderator came out 6.1% low with D-D. The tally's spectrum was right
above 0.15 eV and 6% low below it, and the deficit grew with depth in water. Ruled out:
- groups (256 and 287), scattering order (P5), directions, mesh;
- solver convergence (same answer without thermal DSA, and with FGMRES);
- self-shielding, and the cross sections themselves: totals, absorption and thermal scattering
  matched OpenMC's data group by group.

The decisive test was a library weighted by this problem's own flux, tallied with openmc.mgxs in
a continuous-energy run. Sn with it gave 1.10711×10⁻¹⁴, 0.13% from OpenMC, so OpenSn's r-z
transport was right and the generic library was not. Swapping only water's thermal rows (below
6 eV) for the problem-weighted ones fixed it; swapping only the fast rows did not.

The cause: in NJOY's thermal scattering matrices each thermal group's scattering adds up to
0.1–0.25% less than total minus absorption, in every bound-hydrogen entry. A thermal neutron
scatters dozens of times in water before it is absorbed, so the shortfall compounds: in an
infinite medium of water, 5.4% of thermal neutrons were simply lost (0.01% with the
problem-weighted library). `xslib.balance_thermal` now scales each thermal row so that
scattering plus absorption equals the total, when the library is read. The totals match OpenMC
to 0.1%, so they are the ones kept.

This affects every library built since the NJOY switch. Caribu's documented Sn results were
about 6% low in absolute terms; its OpenMC-checked gains stand.

### 4.5 Where agreement stands

Start designs, Sn against OpenMC (continuous energy, VIII.1, isotropic source, 2×10⁷ histories):

| | OpenMC | Sn | Sn vs OpenMC |
|---|---|---|---|
| Moderator D-D | 1.10856×10⁻¹⁴ ± 0.65% | 1.11064×10⁻¹⁴ | +0.2% |
| Moderator D-T | 1.07612×10⁻¹⁴ ± 0.57% | 1.10320×10⁻¹⁴ | +2.5% |
| Shield D-D | 1.06080×10⁹ ± 0.38% | 1.05739×10⁹ | −0.3% |
| Shield D-T | 5.89056×10⁹ ± 0.20% | 5.86467×10⁹ | −0.4% |

Moderator values are U-235 fissions per atom per second; shield values pSv/s. The moderator's
D-T gap is still open. It is something at 14 MeV that the thermal loss had hidden; this case is
sensitive to 14 MeV data (changing only OpenMC's data from VIII.0 to VIII.1 moves it 2.5%).

## 5. The four design runs

`scripts/standard.py PROBLEM design --source S --name loop-dd|loop-dt`: the adaptive trust
region loop (`adjutant/design.py`), stopping after two accepted steps in a row under 1% or when
the predicted gain falls under 0.5% at the smallest step.

| Run | Sn gain | OpenMC final | OpenMC gain | Sn vs OpenMC, final | Iterations (rejected) | Time |
|---|---|---|---|---|---|---|
| Moderator D-D | ×14.3 | 1.5598×10⁻¹³ ± 0.07% | **×14.1** | +1.9% | 16 (4) | 35 min |
| Moderator D-T | ×18.8 | 2.0249×10⁻¹³ ± 0.07% | **×18.8** | +2.3% | 18 (5) | 41 min |
| Shield D-D | ×0.195 | 2.1864×10⁸ ± 1.0% | **×0.206** | −5.5% | 29 (2) | 72 min |
| Shield D-T | ×0.341 | 2.1167×10⁹ ± 0.45% | **×0.359** | −5.5% | 17 (0) | 46 min |

OpenMC checks: the ring model of the final design, 10⁷ histories with CADIS, 2–6 minutes each.

### 5.1 Moderator

![Figure 2](img/standard-moderator-dd-mix.png)

*Figure 2: moderator, D-D source. Material mix at iterations 0, 4, 5, 6, 7 and 15 (final, ×14.3
in Sn).*

![Figure 3](img/standard-moderator-dt-mix.png)

*Figure 3: moderator, D-T source. Iterations 0, 4, 5, 6, 7 and 17 (final, ×18.8).*

Both sources give the same layout:
- an empty cavity about 7 cm in radius between source and tally, lined with D₂O, with
  polyethylene around the tally. Water fills it at first (iteration 4) and the loop then empties
  it: neutrons slowed in the walls reach the tally from every direction without being absorbed
  on the way;
- a reflector filling the rest of the world, which arrives in one step (iteration 6 → 7);
- a thin outer skin of polyethylene and lead or concrete.

The difference is the reflector. With D-D it is BeO, with a Be collar at the end of the tube.
With D-T it is beryllium metal, inside a BeO and lead skin: at 14 MeV beryllium's (n,2n)
reaction is strong, and the metal has more Be atoms per cm³. That multiplication is the likely
reason D-T gains more.

### 5.2 Shield

![Figure 4](img/standard-shield-dd-mix.png)

*Figure 4: shield, D-D source. Iterations 0, 3, 8, 11, 14 and 28 (final, ×0.195 in Sn).*

![Figure 5](img/standard-shield-dd-volumes.png)

*Figure 5: shield, D-D source. Volume of each material in the design region (146 litres), and
the dose rate, by iteration.*

![Figure 6](img/standard-shield-dt-mix.png)

*Figure 6: shield, D-T source. Iterations 0, 5, 7, 9, 11 and 16 (final, ×0.341).*

- **D-D:** a solid cone of lithium-loaded polyethylene from the cap to the tally, out to
  r ≈ 25 cm near the source and narrowing to the tally's width, with a thin TiH₂ layer along the
  axis and B₄C and lead at its edges. By iteration 14 the region was mostly Li-PE; the loop then
  removed everything else, ending with about 122 litres of void, 15 of Li-PE and 9 of water.
- **D-T:** almost all void: a slim Li-PE plug about 5 cm in radius on the axis, with a concrete
  jacket and TiH₂ near the tally. The region held a large polyethylene body in iterations 5–7,
  which the loop then removed.

Empty space wins because neutrons scattered out of the line of sight escape instead of being
scattered back toward the tally. That depends on the vacuum boundary: with a room's walls or
floor returning neutrons, empty space would no longer be free.

## 6. The D-T shield: escaping the local optimum

### 6.1 Trial moves

The loop stops when small moves stop gaining, so it cannot reach a better design that is worse
on the way there. With `--escapes N`, when it would stop it instead tries large moves, takes the
best if it lowers the response, and carries on from there, up to N times:

- **Swaps:** every material the design uses (more than half a cell's volume in all) is replaced
  everywhere by each other candidate.
- **Bands:** the free cells ranked by forward flux, by importance (adjoint flux) or by contributon
  (forward × adjoint), the top 1–30% by volume filled with each candidate.
- **Cores** (`--trial-cores`): fixed cylinders on the axis, filled with each candidate.

Each phase has 150–180 trials. Each is first screened on a coarse model: 4 cm cells, 8 × 16
directions, SCALE-44 groups, about 5 s a solve, 6 at a time on 4 ranks each, about 4.5 minutes
for a phase. Only the best 5 (`--screen-top`) then get a full solve. On two sets of trials the
coarse ranking matched the full one with Spearman 0.93 and 0.92. It found the same best trial in
the first set, but not in the second, where no trial gained. It rates dense metals 10–30% too
poorly, and its absolute values are about 45% low; only its ranking is used.

### 6.2 Runs

All D-T shield runs, as a fraction of the water start in OpenMC (5.891×10⁹ pSv/s):

| Run | Start | Escapes used | Sn | OpenMC | Sn vs OpenMC | Time |
|---|---|---|---|---|---|---|
| `loop-dt` (Section 5) | water | none | ×0.341 | ×0.359 | −5.5% | 46 min |
| `loop-dt-lipe` | Li-PE | none | ×0.338 | ×0.354 | −4.8% | 38 min |
| `loop-dt-wcore` | W core | none | ×0.142 | — | — | 46 min |
| `loop-dt-escape` | water, P3, cores | 1 (core → W) | ×0.142 | ×0.138 | +2.9% | 120 min |
| `loop-dt-bands` | water, P3, bands | 0 (none gained) | ×0.338 | — | — | 68 min |
| `loop-dt-bands2` | water, P3, swaps + bands | 3 | ×0.083 | ×0.113 | **−27.3%** | 116 min |
| **`loop-dt-p5`** | water, P5, swaps + bands | 4 of 5 | ×0.091 | **×0.097** | −6.3% | 145 min |
| `loop-dt-cf` | water, coarse-first, 8×16 coarse | 2 + 0 | ×0.134 | — | — | 53 min |
| **`loop-dt-cf2`** | water, coarse-first, 16×32 coarse | 2 + 1 | ×0.092 | **×0.098** | −6.25% | 77 min |
| **`loop-dt-cf3`** | as `cf2`, one finish phase | 2 + 1 | ×0.092 | **×0.098** | −6.25% | **61 min** |

- **Without trial moves the loop stops at ×0.35** from water or from Li-PE.
- **Every escape that helped was a swap** that brought in tungsten. The bands never made the top
  5 of a phase.
- **The tungsten cores of `loop-dt-wcore` and `loop-dt-escape`** were hand-picked. The swaps found
  tungsten without that help.

### 6.3 Scattering order: P3 is not enough for tungsten

Sn was 27% low on the final design of `loop-dt-bands2`, against −0.4% on the water start and
−5.5% on the void-heavy shields of Section 5. The loop had made the error a target: a design rich
in tungsten looked ×0.083 in Sn but was ×0.113 in OpenMC. Tests on that design:

| Sn case | Cells | Dose (pSv/s) | vs OpenMC (6.671×10⁸) | Solve |
|---|---|---|---|---|
| P3, 2 cm, 32 × 64 directions | 17 × 28 | 4.850×10⁸ | −27.3% | 64 s |
| P3, 2 cm, 64 × 128 directions | 17 × 28 | 4.813×10⁸ | −27.9% | 234 s |
| P3, 1 cm | 31 × 54 | 5.323×10⁸ | −20.2% | 218 s |
| P5, 2 cm | 17 × 28 | 6.140×10⁸ | −8.0% | 79 s |
| P5, 1 cm | 31 × 54 | 6.564×10⁸ | −1.6% | 262 s |

- **Directions are not the cause:** doubling them in both angles changed the answer by under 1%,
  so it is not a ray effect. 128 × 256 failed in OpenSn (its reflecting axis boundary needs
  symmetric weights).
- **The scattering order is most of it.** 14 MeV neutrons scatter strongly forward off tungsten,
  which P3 cannot represent. Hydrogen-rich materials scatter less sharply forward at these
  energies, which is why the water and Li-PE designs did not show it.
- **The cell size is the rest:** 2 cm cells are too coarse for the thin tungsten parts.
- **Photons are under 0.4% of the dose** in every case, so the error is all in the neutrons.

The shield now uses P5 (`order = 5`): 25% more per solve. At P5 the water start is +0.04%
against OpenMC (−0.4% at P3).

### 6.4 The P5 run

![Figure 7](img/standard-shield-dt-p5-mix.png)

*Figure 7: shield, D-T source, at P5 (`loop-dt-p5`). Iterations 0, 8, 16 (stuck at ×0.357; the
first swap, Li-PE → W, follows), 17, 24 and 27 (final, ×0.091 in Sn, ×0.097 in OpenMC).*

![Figure 8](img/standard-shield-dt-p5-volumes.png)

*Figure 8: `loop-dt-p5`, volume of each material in the design region and the dose rate by
iteration. The tungsten and hydrides are under a litre each and do not show on this scale; the
drop at iteration 17 is the first swap.*

The loop alone reached ×0.357 by iteration 16, much as at P3, then took four escapes:

| Iteration | Swap | Gain |
|---|---|---|
| 16 | Li-PE → W | ×0.357 → ×0.116 |
| 24 | concrete → W | ×0.105 → ×0.100 |
| 25 | SS304 → W | ×0.100 → ×0.095 |
| 26 | Li-PE → TiH₂ | ×0.095 → ×0.091 |

The fifth phase's best swap (TiH₂ → W) gained 0.25%, so the run stopped at iteration 27 after 28
iterations, none rejected, in 145 minutes. The design is a tungsten rod on the axis from the cap
to x ≈ 16 cm, a thin ZrH₂ sleeve around it, and a disc in front of the tally, tungsten at its rim
and TiH₂ inside; the rest is void. Tungsten slows 14 MeV neutrons by inelastic scattering, and
hydrogen then slows them further, where it works best.

OpenMC gives 5.722×10⁸ ± 0.47% pSv/s, ×0.097 of the water start. That is 14% below the P3
design (×0.113) and the best D-T shield so far. Sn is 6.3% low, close to the 8% the
P5 / 2 cm test predicted, so it slightly overstates the gain but should rank designs correctly.

![Figure 9](img/standard-shield-dt-p3swaps-mix.png)

*Figure 9: for comparison, the P3 run with swaps (`loop-dt-bands2`): iterations 17, 18, 24, 25,
26 and 27 (final, ×0.083 in Sn but ×0.113 in OpenMC). More tungsten and a longer rod than at P5,
because P3 underrates how much it scatters toward the tally.*

### 6.5 Coarse-first

Most of the 145 minutes is full-model solves for small steps. `design --coarse-first` runs the
whole loop, escapes included, on the coarse model (4 cm cells, 44 groups), maps its best design
onto the 2 cm mesh (each fine cell takes the fractions of the coarse cell it lies in, rounded to
the 0.05 quantum, with the tube and tally cells reset), and finishes with a short full-model loop
that starts at tau 2, step 0.2.

**The first try failed** (`loop-dt-cf`, coarse model at 8×16 directions). The coarse stage
reached ×0.072 on its own model, but the remapped design was ×0.154 on the full one, and the
finish only took it to ×0.134. Evaluating both final designs on several in-between models showed
why. Each entry is the dose rate relative to water on that model:

| Model | `loop-dt-p5` iter 27 | `loop-dt-cf` remapped | cf ÷ p5 | Solve |
|---|---|---|---|---|
| full: 2 cm, 109 groups, 32×64 | ×0.091 | ×0.154 | 1.69 | — |
| 2 cm, 44 groups, 8×16 | ×0.103 | ×0.107 | 1.04 | 8 s |
| 2 cm, 109 groups, 8×16 | ×0.118 | ×0.130 | 1.10 | 12 s |
| 4 cm, 109 groups, 32×64 | ×0.089 | ×0.142 | 1.60 | 34 s |
| 2 cm, 44 groups, 32×64 | ×0.077 | ×0.132 | 1.72 | 51 s |
| 4 cm, 44 groups, 16×32 | ×0.061 | ×0.112 | 1.84 | 8 s |
| 4 cm, 44 groups, 16×64 | ×0.061 | ×0.112 | — | 12 s |
| 4 cm, 44 groups, 32×32 | ×0.074 | ×0.120 | — | 12 s |

With 8 polar directions, no mesh or group structure could tell the two designs apart: both are
mostly void, and streaming through void is what few directions get wrong. Cells and groups shift
the absolute numbers but keep the ranking; the azimuthal count barely matters. So the
coarse model now uses **16×32 directions** (about 8 s a solve, against 5 s); this also applies
to the screening of trial moves.

**The second try** (`loop-dt-cf2`) worked:

- **Coarse stage:** 31 iterations in 33 min, with two escapes (Li-PE → W, TiH₂ → W); ×0.057
  on the coarse model.
- **Remap:** ×0.0953 on the full model before any full-model step (×0.154 the first time).
- **Full stage:** 4 iterations in 43 min. Two small steps gained 1.5% and one swap (concrete →
  W) 2%; the next phase's best trial gained 0.04%, so it stopped at
  iteration 3.
- **Result:** ×0.092 in Sn. OpenMC gives 5.782×10⁸ ± 0.51% pSv/s, **×0.098**, about 1% above
  `loop-dt-p5`; Sn is 6.25% low, the same bias as for the full-loop design.

![Figure 10](img/standard-shield-dt-cf-mix.png)

*Figure 10: shield, D-T source. Left, the full loop's final design (`loop-dt-p5`, iteration 27).
Middle, the coarse-first run's coarse design remapped to the 2 cm mesh. Right, its final design
(`loop-dt-cf2`, iteration 3). Dose rates are Sn, relative to the water start.*

Both designs are a tungsten rod on the axis widening toward the tally, with the rest void. The
coarse-first one has no hydride: the coarse stage swapped its TiH₂ for tungsten, as 4 cm cells
cannot resolve the thin ZrH₂ sleeve and TiH₂ disc of `loop-dt-p5`, and the short finish does
not bring them back. That is worth about 1%.

Of the 43 minutes of the full stage, about 15 were spent screening trial moves and 10 on full
solves of trials, for 2%; and only the first of its two trial phases gained.

### 6.6 Coarse-first on the moderator

The same command on the moderator (`--coarse-first --escapes 5`, at P3), against the full-model
runs of Section 5, which tried no trial moves:

| Run | OpenMC fission rate | vs water | Sn vs OpenMC | Coarse + full | Time |
|---|---|---|---|---|---|
| D-D, full loop (`loop-dd`) | 1.5598×10⁻¹³ ± 0.07% | ×14.1 | +1.9% | — | 35 min |
| D-D, coarse-first (`loop-dd-cf`) | 1.5512×10⁻¹³ ± 0.08% | ×14.0 | +1.1% | 16 + 31 min | 46 min |
| D-T, full loop (`loop-dt`) | 2.0249×10⁻¹³ ± 0.07% | ×18.8 | +2.3% | — | 41 min |
| D-T, coarse-first (`loop-dt-cf`) | **2.0955×10⁻¹³ ± 0.06%** | **×19.5** | +1.9% | 16 + 36 min | 52 min |

- **The coarse stage does most of the work:** 16 iterations in 16 min, and its remapped design
  is 3% (D-D) and 5% (D-T) short of the final one on the full model.
- **No trial move helped** on either source: every phase's best swap gained under 0.1%. Each
  phase still costs a screening and five full solves, which is why these runs are slower than
  the full loops that tried none.
- **D-D is 0.6% worse than the full loop, D-T 3.5% better.** The D-T gain is in the reflector:
  the coarse-first design is beryllium nearly to the edge, inside a BeO layer and a
  polyethylene skin, where the full loop's has a thicker BeO skin.

![Figure 11](img/standard-moderator-cf-mix.png)

*Figure 11: moderator, final designs. Top, D-D: the full loop (`loop-dd`, iteration 15) and
coarse-first (`loop-dd-cf`, iteration 4). Bottom, D-T: `loop-dt` (iteration 17) and
`loop-dt-cf` (iteration 6). Fission rates are Sn, relative to the water start.*

The layouts match Section 5.1: a void cavity lined with D₂O, polyethylene round the tally, and a
BeO (D-D) or beryllium (D-T) reflector. The coarse-first designs have a cleaner 4 cm
polyethylene skin, one coarse cell thick, where the full loops left a mix.

Across the three problems coarse-first gives designs within 1% of the full loop's, or better,
and its full-model finish is mostly trial phases that found 2% once and nothing twice.

### 6.7 A cheaper finish

In all three coarse-first runs only one finish trial phase ever gained, the first on the D-T
shield, whose coarse stage had used escapes; on the moderator the coarse stage used none, and
the finish's phases found nothing either. So the finish now runs **one trial phase if an escape
helped in the coarse stage, none otherwise** (`design_coarse_first` in `adjutant/standard.py`).

Rerunning the D-T shield with it (`loop-dt-cf3`) gave the same design to the last digit: the
finish's one phase found the same swap (concrete → W, +2%), and OpenMC the same 5.7816×10⁸
± 0.51% pSv/s. It took **61 min** (33 coarse + 28 full) against 77.

The moderator was not rerun. Its finish would skip its trial phase, which took 20 min each
(screening 11–12 min plus five full solves) and found nothing, so from the logs it would end at
the same designs in about 29 min (D-D) and 34 min (D-T), against 35 and 41 for the full loops.

**Screening threads.** Screening runs six coarse solves at once on 4 MPI ranks each: 24
processes, one per hardware thread of the 12 cores, where full solves use 12 ranks. Timed on 24
coarse solves of this run's own trial designs:

| Layout | Processes | 24 solves | Per solve, overall | Each solve alone |
|---|---|---|---|---|
| 6 workers × 4 ranks | 24 | 75 s (72 s repeated) | 3.0–3.1 s | 18 s |
| 3 workers × 4 ranks | 12 | 99 s | 4.1 s | 12 s |

Each solve runs 50% slower when the threads are shared, but twice as many run at once, so the
batch is 25% faster; the responses are identical. 24 stays for screening.

### 6.8 Full solves: 12 ranks, two at once

Full solves had always used 12 ranks, one per core, as a choice rather than a measurement.
Timed on the final design of `loop-dt-cf3` (iteration 3), forward:

| Test | Time | R |
|---|---|---|
| One solve, 12 ranks | 101.9 s, 101.4 s | 5.420420×10⁸ both times |
| One solve, 24 ranks | 108.4 s, 102.9 s | 5.426610×10⁸ both times |
| Two solves at once, 12 ranks each | 152.8 s for both | — |
| The same two in turn | 203.3 s | — |

- **24 ranks do not help one solve:** 1–6% slower. The r-z mesh has about 400 cells, so split
  24 ways each rank has little work between the messages of each sweep, and ranks sharing a
  core slow the whole solve to their pace.
- **Two 12-rank solves at once take 75% of the time of two in turn,** as with screening: two
  independent jobs fill the 24 hardware threads without either waiting on the other.
- **The rank count moves R by 0.11%** (each layout repeats exactly): the mesh is split
  differently, and the iterations stop at a slightly different point within the tolerance. Far
  below the gains the loop acts on, but a reason to keep the rank count fixed within a run.

So the loop now runs, by default (`SOLVES_AT_ONCE = 2` in `adjutant/standard.py`;
`--sequential` turns it off):
- **the adjoint solve beside the forward one** at every iteration, since both need only the
  design. An accepted step should take about 75% of the time; a rejected one about 150%,
  because the adjoint is already running and is dropped. Rejections have been 0–5 per run.
- **the full solves of a trial phase two at a time,** each with its own flux directory
  (`slot-0`, `slot-1`), so they no longer overwrite the design's forward fluxes.

This was checked with stand-in solvers (the adjoint starts with the forward, the trials
alternate between the two slots, `--sequential` gives the old order). The runs of Section 7
used it without trouble, but no run has been repeated with and without it to time the saving.

## 7. Moving the tally (moderator)

The tally's distance from the source, 20 cm to its front face, was a choice. For a moderator it
need not be fixed: the sample goes wherever the thermal flux is highest. With `--tally-step N`
the loop now chooses the position along the axis together with the materials. The world keeps
its size, so every position gets the same room for material.

### 7.1 Method

The tally is void and infinitely dilute, so it does not disturb the flux. One forward solve
therefore gives the response at every position for the materials as they are. After each accepted
step the loop compares the best tally move within N mesh columns with the material proposal and
takes whichever predicts more. A move puts the material of the column the tally enters into the
column it leaves. The predicted gain is the flux at the new position plus the δR of emptying the
entered column. The next forward solve accepts or rejects it, as for any step; a rejected
position is banned until the tally moves.

**Tally trials.** A move can lose at first and still win once the materials have adapted. So
before it stops, the loop also moves the tally to each neighbouring column it has not been in,
whatever that does to the response, and gives it up to 4 material steps
(`--tally-trial-steps`). If the response passes that of the design it left, the loop goes on
from there; if not, it goes back.

`--tally-at X` starts the tally in the column nearest X. Without `--tally-step` it stays there.

### 7.2 D-D runs

All D-D, coarse-first, from water unless noted. OpenMC with CADIS windows.

| Run | Tally | Final position | OpenMC, 10⁻¹³ /s | Sn vs OpenMC | Time |
|---|---|---|---|---|---|
| `loop-dd-cf` | fixed (Section 6.6) | 21 cm | 1.551 ± 0.08% | +1.1% | 46 min |
| `loop-dd-tally` | moving, first version | 5.38 cm | 3.367 ± 0.07% | +3.6% | 136 min |
| `loop-dd-tally2` | moving, loop fixes | 5.38 cm | 3.354 ± 0.06% | +3.9% | 38 min |
| `loop-dd-tally-be` | moving, from beryllium | 5.38 cm | 3.356 ± 0.05% | +3.8% | 44 min |
| **`loop-dd-tally3`** | moving, with tally trials | **3.43 cm** | **3.487 ± 0.07%** | +3.8% | 73 min |
| `loop-dd-at10` | held | 9.28 cm | 2.728 ± 0.07% | +2.9% | 33 min |
| `loop-dd-at5.38` | held | 5.38 cm | 3.359 ± 0.05% | +3.9% | 33 min |
| `loop-dd-at3.43` | held | 3.43 cm | 3.469 ± 0.05% | +4.3% | 33 min |
| `loop-dd-at1.48` | held | 1.48 cm | 2.549 ± 0.07% | +3.2% | 25 min |

Positions are the centre of the tally's mesh column.

![Figure 12](img/standard-moderator-tally-mix.png)

*Figure 12: material mix of the final D-D designs on a section through the axis, with the tally
fixed at 21 cm (left) and free to move (right). The tally is outlined.*

- **Moving the tally raises the rate ×2.25** over the design with it fixed at 21 cm.
- **The design becomes simpler.** With the tally at 21 cm, the loop built a void cavity lined
  with D₂O to carry neutrons to it. At 3.43 cm the cavity is gone: a polyethylene jacket a few
  centimetres thick surrounds the tally, inside a BeO reflector with polyethylene at its edge.
- **3.43 cm is the best column tested.** The columns on either side, optimized with the tally
  held there, are 27% (1.48 cm) and 4% (5.38 cm) lower.
- **The beryllium start is the check on the materials.** It took a different route to 5.38 cm
  and ended at the same rate as the water start (+0.06%), with nearly the same material: within
  12 cm of the source 1% of the volume differs. `loop-dd-at5.38` is not an independent check,
  because the moving run slid the tally through plain water first, so both had the same coarse
  stage.

### 7.3 What went wrong on the way

- **Pricing moves on flux alone** (`loop-dd-tally`). The loop proposed 3.43 cm eight times,
  each predicting +5 to +8%, and each solve came out lower, by up to 6%. Emptying the entered column
  is now priced with the δR map. Pricing the refilled column as well was worse: the map there is
  for a response scored in those very cells, and it added 8–10% to moves on the full model.
- **No stop after a rejection** (`loop-dd-tally`). Once a rejected step was followed by a
  proposal worth almost nothing, the loop kept halving the trust region until it ran out of
  iterations. It now stops there.
- **Judging a move too soon** (`loop-dd-tally2`, `loop-dd-tally-be`). Both stopped at 5.38 cm.
  Holding the tally at 3.43 cm gave 3.4% more, which showed the loop had stopped short, and led
  to the tally trials. In `loop-dd-tally3` the response dropped 5.7% on moving to 3.43 cm and
  passed the old design on the second material step. The trial at 1.48 cm dropped 35%, was still
  27% down after its steps, and was dropped. The full run held there converged to the same Sn
  rate as the trial had reached, so four steps were enough.
- **The coarse model points the wrong way near the cap.** Its columns are 4 cm wide, so a tally
  against the cap is twice as long as the real one, and it rates that position 17% below the
  next. The coarse stage ended at 6.35 cm in every moving run, and the full stage made the last
  moves.

The tally trials cost time: 73 minutes against 38, about 11 of them on the failed 1.48 cm trial.

### 7.4 D-T

Same mesh and loop as `loop-dd-tally3`, from water at 21 cm.

| Run | Tally | Final position | OpenMC, 10⁻¹³ /s | Sn vs OpenMC | Time |
|---|---|---|---|---|---|
| `loop-dt-cf` | fixed (Section 6.6) | 21 cm | 2.095 ± 0.06% | +1.9% | 52 min |
| **`loop-dt-tally`** | moving, with tally trials | **5.38 cm** | **3.520 ± 0.05%** | +2.9% | 70 min |
| `loop-dt-at3.43` | held | 3.43 cm | 3.420 ± 0.11% | +2.9% | 43 min |

- **Moving the tally raises the rate ×1.68.** The loop settled at 7.33 cm; a trial at 5.38 cm
  first lost 6.5% and ended 3% higher.
- **D-T's advantage nearly disappears.** At 21 cm it gave 35% more than D-D for the same source
  strength; with the tally free it gives 1% more.
- **Four trial steps were nearly too few.** The trial at 3.43 cm was still climbing when it ran
  out, 5.5% behind. The full run held there closed to 2.8% behind in Sn, so the loop's choice
  stood.

### 7.5 A graded mesh

Near the source and tally the features that matter (the polyethylene between cap and tally, the
tally itself) are one 2 cm cell thick. The final moving-tally designs, solved again with the
same materials on other meshes:

| Mesh | Cells | D-D, Sn vs OpenMC | D-T, Sn vs OpenMC | Solve |
|---|---|---|---|---|
| 2 cm (standard) | 493 | +3.8% | +2.9% | 68–69 s |
| 1 cm near, 2 cm outside | 777 | +1.8% | +1.4% | 84–103 s |
| 1 cm everywhere | 1792 | +1.8% | +1.4% | 218–236 s |
| 0.5 cm near, 2 cm outside | 1537 | +1.5% | not run | 184 s |

"Near" is r < 8, −3 < x < 12. Fine cells are only needed there. With 4 cm cells outside as well
(392 cells, 48–57 s) Sn moved by 0.3% (D-D) and 0.05% (D-T) against the same design on 2 cm outer
cells. Merging the outer cells blends their materials, so that case has no OpenMC value of its
own. The last 1.5% is not from the mesh; its cause is not known.

The problem **`moderator-graded`** uses such a mesh: 1 cm for r < 8, −3 < x < 12.5, and 4 cm
outside, 15 × 27 cells. It takes everything else, the source and library included, from
`moderator` (`base` in its `problem.toml`). The tally stays 2 cm long, over two columns, and
moves 1 cm at a time. It has to stay in the fine part, so it starts at 11.5 cm, not 21. The
coarse model has 2 cm cells near the source, so the tally has its real length there too.

| Run (`moderator-graded`) | Final position | OpenMC, 10⁻¹³ /s | vs 2 cm mesh | Sn vs OpenMC | Time |
|---|---|---|---|---|---|
| D-D, `loop-dd-tally` | 3.5 cm | **3.501 ± 0.03%** | +0.4% | +1.4% | 55 min (was 73) |
| D-T, `loop-dt-tally` | 5.5 cm | **3.546 ± 0.05%** | +0.7% | +1.4% | 45 min (was 70) |

![Figure 13](img/standard-moderator-graded-mix.png)

*Figure 13: material mix of the final designs on the graded mesh, D-D (left) and D-T (right),
with the tally free to move. The tally is outlined.*

- **The 2 cm mesh was not holding the designs back much.** The gain is under 1%; what the
  graded mesh buys is accuracy and time. Part of the time may come from the nearer start.
- **The peak is flat.** In Sn, after their trial steps, D-D is 0.2% lower at 4.5 cm and 6.3%
  lower at 2.5 cm; D-T is 0.4% lower at 4.5 cm and 1.2% lower at 6.5 cm. Both 4.5 cm trials
  were still gaining, so the best position is about 3.5–4.5 cm for D-D and 4.5–5.5 cm for D-T.
- **The coarse model now ranks positions correctly** for both sources, and the full stage only
  added 1% (D-D) and 3% (D-T).
- **The two sources want different reflectors:** BeO around the polyethylene jacket for D-D, Be
  metal for D-T with BeO further out.

## 8. Open points

- **Is ×0.097 the D-T optimum?** The trial moves only try one material swap or one region at a
  time; the bands never helped. Two swaps at once, or trials built from the δR map, might find
  more.
- **Sn is about 6% low on the final shields** (−5.5% on D-D at P3, −6.3% on D-T at P5). 1 cm
  cells would close most of it (Section 6.3) at about 4 times the cost, which suits a check of a
  final design better than the whole loop.
- **Solves at once has run but not been timed against a run without it** (Section 6.8); a D-T
  shield rerun should give the same design as `loop-dt-cf3` in less time.
- **A real sample would absorb neutrons,** which the moving tally's model ignores (Section 7).
- **The last 1.5% between Sn and OpenMC** on the moving-tally designs is not from the mesh
  (Section 7.5). The energy groups and the scattering order have not been checked there.
- **The shield still uses the 2 cm mesh.** Its error comes from tungsten parts wherever the loop
  puts them, so a mesh graded towards the source may not help it as much.
- **The moderator's cheaper finish** is estimated from logs, not rerun (Section 6.7).
- **The other three runs have no escapes yet,** and the D-D shield was run at P3. The moderator
  probably does not need P5 (0.08% on the start), but its designs have not been checked.
- **The moderator's D-T start is 2.5% high** (Section 4.5), and its final design 2.3% high.
- **No room return** (vacuum boundary), which favours empty space in both problems.

## 9. Commands

    S="python scripts/standard.py"
    $S moderator source --source DD          # beam-target source (once per source)
    $S moderator library                     # runs/mgxs/njoy.h5 and the response
    $S moderator openmc --source DD --cadis  # OpenMC reference on the start design
    mpiexec -n 12 $S moderator sn forward --source DD
    $S moderator design --source DD --name loop-dd       # the loop (resumable)
    $S moderator check --source DD --name loop-dd --iteration 15 --cadis
    $S moderator plot --source DD --name loop-dd --iterations 0 4 5 6 7 15
    $S moderator design --source DD --name loop-dd-tally3 --coarse-first --escapes 5 \
        --tally-step 1                       # the tally free to move (Section 7)
    $S moderator design --source DD --name loop-dd-at3.43 --coarse-first --escapes 5 \
        --tally-at 3.43                      # and held in one place
    $S moderator-graded design --source DD --name loop-dd-tally --coarse-first --escapes 5 \
        --tally-step 1                       # on the graded mesh (Section 7.5)
    $S shield geometry                       # Figure 1
    $S shield design --source DT --name loop-dt-p5 --escapes 5   # with trial moves (Section 6)
    $S shield design --source DT --name loop-dt-cf3 --coarse-first --escapes 5   # Section 6.7

The same with `shield`, and `--source DT`. The scattering order is `order` in a problem's
`problem.toml` (P3 if unset; `ADJUTANT_ORDER` changes that default); `sn --order` overrides it
for one solve.
