# Shield: project log

The second test problem, set up to show that the design loop is not tuned to caribu. Caribu
raises a response; this one lowers it. Caribu's log ([caribu-log.md](caribu-log.md)) describes
the method, the cross sections and the loop. This log covers only what is specific to the shield.

## 1. The problem

`problems/shield/model.py`, symmetric about the x axis (r-z), dimensions in cm:

- **Source:** Cf-252, 10⁹ n/s, a Watt spectrum (a = 1.025 MeV, b = 2.926 /MeV, cut at 20 MeV).
  It is uniform and isotropic in a void cylinder, r < 1, −1 < x < 1.
- **Shield:** the design volume, r < 30, 5 < x < 35. It starts as water (84.8 kg), and its 240
  mesh cells are the only ones the loop may change.
- **Detector:** a void cylinder, r < 5, 40 < x < 45. The response is the mean neutron dose rate
  in it, in pSv/s: effective dose for an anterior-posterior exposure (ICRP 116, openmc.data's
  coefficients).
- **Everything else:** void inside r < 35, −5 < x < 50, with vacuum outside.

Every path from the source to the detector crosses the shield, so all the dose comes through it.
Only neutrons are modelled (section 5).

![Figure 1](img/shield-geometry.png)

**Figure 1.** The shield problem on a section through the axis (r mirrored), with the Sn mesh in
grey: source (red), shield (blue, water at the start), detector (yellow).

## 2. Cross sections and the Sn solve

- **Library** (`library.py`): mixed from the per-nuclide NJOY library and Bondarenko-shielded,
  as for caribu. Deep penetration needs the fast groups, so it is collapsed to "fast-fine"
  groups: SCALE-44 below 0.1 MeV and every group of the generic library above, 78 groups to
  20 MeV, at P3. The response is collapsed the same way.
- **Solve** (`sn_rz.py`): OpenSn r-z on an 18 × 23 mesh, with about 2 cm cells in the shield.
  The adjoint is a transposed forward solve, as in caribu's r-z work.
- **Quadrature:** 48 × 96. The void between the shield and the detector causes ray effects,
  and 16 × 32 is 13% low.

Tests of these choices on the water start (`runs/sn-tests.log`), each against OpenMC's 4.468e5
pSv/s:

| Groups, order, quadrature | Sn (pSv/s) | vs OpenMC | Solve (s) |
|---|---|---|---|
| SCALE-44, P3, 16×32 | 3.871e5 | −13.4% | 18 |
| SCALE-44, P3, 16×32, mesh refined ×2 | 3.778e5 | −15.4% | 43 |
| SCALE-44, P3, 32×64 | 4.288e5 | −4.0% | 18 |
| SCALE-44, P3, 48×96 | 4.203e5 | −5.9% | 29 |
| SCALE-44, P3, 64×128 | 4.218e5 | −5.6% | 49 |
| SCALE-44, P5, 48×96 | 4.215e5 | −5.7% | 36 |
| fast-fine, P3, 32×64 | 4.442e5 | −0.6% | 25 |
| **fast-fine, P3, 48×96 (used)** | **4.354e5** | **−2.6%** | **52** |
| 256 groups, P5, 48×96 | 4.369e5 | −2.2% | 181 |

48 × 96 and 64 × 128 agree to 0.4%, so 48 × 96 is converged in angle. 32 × 64 looks closer to
OpenMC only because its errors cancel. The groups matter more than the angles: fast-fine
removes most of the SCALE-44 error at a third of the cost of all 256 groups.

**OpenMC reference** (`model.py`, the CSG model, 10⁸ histories): 4.461e5 pSv/s. The voxel model
that checks designs (`check_design.py`) gives 4.468e5 ± 1.0% for the start, which also checks
the ring geometry and the source placement.

## 3. Minimizing in the design loop

The loop's `--minimize` option lowers the response instead of raising it. The gain is
ln(R_start / R), so the trust region and stopping rules are unchanged: a step "gains" when the
dose falls.

## 4. Runs

Both runs start from water, with no mass limit, and use the adaptive trust region. OpenMC checks
run on the voxel model at 10⁸ histories.

| Run | Candidates | Iterations (rejected) | Minutes | Sn × start | OpenMC (pSv/s) | OpenMC × start | Sn vs OpenMC |
|---|---|---|---|---|---|---|---|
| `rz` | caribu's PADVANTG list (15) | 18 (4) | 51 | ×0.273 | 1.307e5 ± 1.7% | ×0.292 | −9.0% |
| `rz-shielding` | shielding list (13) | 26 (7) | 70 | ×0.0673 | 2.914e4 ± 3.9% | ×0.0652 | +0.6% |

### 4.1 `rz`: caribu's candidates

This first run used the candidate list carried over from PADVANTG, which was chosen for a
moderator, not a shield. It cut the dose by about 3.4× (OpenMC ×0.292). The design is a copper
core on the axis on the source side, polyethylene everywhere else, a little BeO in front of the
detector, and void at large radius and in the outer corners (Figure 2).

- **Copper:** stops the fastest neutrons by inelastic scattering, down to energies where
  hydrogen works well.
- **Polyethylene:** has more hydrogen than water.
- **Void at the edges:** material there mostly scatters neutrons back toward the axis. Taking
  it out lets them leave.

Sn is 9% low on this design against OpenMC, the largest error so far. The first-order model
was still good enough to steer the loop, and OpenMC confirms the gain within 7%.

![Figure 2](img/shield-rz-mix.png)

**Figure 2.** Run `rz` (caribu's candidates), iterations 0, 3, 5, 9 and 17. Cells blend their
materials' colours by volume fraction; pale cells are partly void.

### 4.2 The shielding candidate list

The PADVANTG list lacks the standard shielding materials. Each problem now has its own list
(`problems/shield/library.py`, `CANDIDATES`); IDs are PNNL Compendium entries wherever the
compendium has the material:

- **Kept from the old list:** water (392), polyethylene (275), borated polyethylene (274),
  iron (109), copper (112) and concrete (172).
- **Added:** B₄C (42), lead (189), stainless steel 304 (331), TiH₂ (364), tungsten (369), ZrH₂
  (409), and polyethylene with 7.5 wt% LiF, 95% Li-6 (1001; not in the compendium).
- **Dropped:** air (void is a candidate already); Al and Zircaloy (light structure that neutrons
  pass through); Be, BeO, graphite and D₂O (reflectors and moderators that absorb little, and
  Be makes neutrons by (n,2n)); elemental B and Gd (B₄C and the loaded polyethylenes are the
  forms used).

The compositions of the six new PNNL materials are the compendium's own. Their atom densities
match PNNL's totals. TiH₂ has no thermal scattering table in the data, so its hydrogen is a free
gas.

### 4.3 `rz-shielding`: the shielding list

With the shielding materials, the dose fell 15× (OpenMC ×0.0652), more than four times better
than with caribu's list.

- **The early steps** (iterations 3–5) put ZrH₂ along the axis. From iteration 5 TiH₂ took
  over: it has about 50% more hydrogen per cm³ than ZrH₂ and is a third lighter.
- **Iteration 6** was the big step (×0.25 to ×0.091): TiH₂ filled most of the shield.
- **The final design** (Figure 3) has a tungsten core on the axis (r < 5, 5 < x < 27; 2.3 L,
  45 kg), inside a TiH₂ body that widens toward the detector (about 25 L, 94 kg). A thin
  polyethylene skin (3.8 L) and a little Li-PE (0.5 L) sit on its outside, and the remaining
  53 L is void. Total 144 kg, against 85 kg of water at the start.

The tungsten plays the copper's part, with more inelastic scattering per cm. The cut-off corners
are the same effect as before: material far off the axis scatters neutrons toward the detector.

![Figure 3](img/shield-rz-shielding-mix.png)

**Figure 3.** Run `rz-shielding` (shielding candidates), iterations 0, 3, 4, 5, 6 and 25. Cells
blend their materials' colours by volume fraction; pale cells are partly void.

![Figure 4](img/shield-rz-shielding-volumes.png)

**Figure 4.** Run `rz-shielding`: the volume of each material, and the dose rate, by iteration.

Sn agrees with OpenMC to +0.6% on the final design, though OpenMC's own uncertainty is 3.9% at
this attenuation; more histories would tighten the check.

## 5. Caveats

- **Neutrons only.** The dose leaves out capture gammas, and they matter for this design.
  Hydrogen's capture makes a 2.2 MeV gamma, and titanium and tungsten make several MeV more. A
  coupled neutron-gamma library and response are needed before the dose is real, and the loop
  would likely then prefer Li-6 or B-10 absorbers near the detector.
- **No mass or cost limit** was set, and the design has 45 kg of tungsten.
- **Fractional cells:** the designs mix materials within cells, as caribu's did before section
  5.3 of its log. None has been made buildable.
- **TiH₂ hydrogen** is a free gas (no S(α,β) table), which is least accurate at thermal energies,
  where it matters least for this response.

## 6. Running it

    cd problems/shield
    python model.py                      # OpenMC reference, 1e8 histories (runs/openmc)
    python library.py                    # runs/mgxs/njoy.h5 + njoy-response.npz
    mpiexec -n 12 python sn_rz.py forward
    python design.py --name rz-shielding  # design loop, always minimizing (resumable)
    python check_design.py --name rz-shielding --iteration 0 --iteration 25
    python plot_design.py --name rz-shielding --iterations 0 3 4 5 6 25
    python plot_geometry.py              # Figure 1
