# Standard problems: project log

One geometry for every test problem, so that designs for different objectives and sources can
be compared directly. Two problems use it so far: **moderator** (raise the U-235 fission rate in
the tally; it replaces caribu's role) and **shield** (lower the neutron + photon dose rate in the
tally). Each runs with a D-D or a D-T source. This log covers the setup, the accuracy checks
(which turned up three errors, two of which had been cancelling), and the first four design
runs.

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
- **Scattering order:** P3. A real P5 library changes the moderator's D-D answer by 0.08%.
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

## 6. Open points

- **The D-T shield may be a local optimum.** It cuts the dose 64% against 79% for D-D. The loop
  makes small moves and stops when they stop gaining; refilling the volume would first scatter
  more neutrons into the tally before it shields them, so it cannot find that route. A run from
  a denser starting shield would show whether a better design exists.
- **Sn is 5.5% low on both final shields**, against −0.3% and −0.4% on the water start. Both are
  mostly void with a plug on the axis; ray effects in the void or the photon dose are possible
  causes, not yet separated. It overstates the shield gains by a few percent, not their
  direction.
- **The moderator's D-T start is 2.5% high** (Section 4.5), and its final design 2.3% high.
- **No room return** (vacuum boundary), which favours empty space in both problems.

## 7. Commands

    S="python scripts/standard.py"
    $S moderator source --source DD          # beam-target source (once per source)
    $S moderator library                     # runs/mgxs/njoy.h5 and the response
    $S moderator openmc --source DD --cadis  # OpenMC reference on the start design
    mpiexec -n 12 $S moderator sn forward --source DD
    $S moderator design --source DD --name loop-dd       # the loop (resumable)
    $S moderator check --source DD --name loop-dd --iteration 15 --cadis
    $S moderator plot --source DD --name loop-dd --iterations 0 4 5 6 7 15
    $S shield geometry                       # Figure 1

The same with `shield`, and `--source DT`. Set `ADJUTANT_ORDER` for a library at another
scattering order.
