# BNCT: project log

A beam shaping assembly for boron neutron capture therapy: 18 MeV protons on beryllium, and the most
epithermal flux at a patient opening within limits on what comes with it. It is the first problem
with several limits at once. The method is in [caribu-log.md](caribu-log.md); this log covers only
what is specific to BNCT.

## 1. The problem

`problems/bnct/model.py`, symmetric about the x axis, the beam along +x:

- **Start:** a 2021 design, turned from a beam at 90 degrees to one along the axis. A beryllium
  target, an AlF3/Al moderator in lead, cadmium and bismuth filters, and a void cone to an opening
  15 cm across at x = 100.3 cm.
- **Objective:** the epithermal flux (0.5 eV to 10 keV) at the opening.
- **Limits** at the opening, IAEA 2023, taken from a 2026 review (the report itself was not read):

| | Limit |
|---|---|
| Epithermal flux | > 5e8 n/cm²-s |
| Fast dose / epithermal flux (tissue, > 10 keV) | < 7e-13 Gy·cm² |
| Gamma dose / epithermal flux (tissue) | < 2e-13 Gy·cm² |
| Thermal / epithermal flux | < 0.05 |
| Epithermal current / flux (J/phi) | > 0.7 |

- **Source:** the 2021 one, 2.85e13 n/s, forward-peaked. OpenSn's r-z sources are isotropic, so the
  loop multiplies Sn's values by the ratio of OpenMC with the real source to Sn, measured as it goes
  (fast dose about x1.33, flux x1.13).
- **Room:** cut 20 cm past the opening. In the full one its lead walls return about 10% of the flux
  and lower J/phi from 0.62 to 0.57.

There is no limit on leakage in other directions.

## 2. Checks

- **OpenMC against the 2021 MCNP run** at 0 degrees: flux 1.60e9 against 1.54e9 (0.9% statistical),
  fast 6.5e-13 ± 5% against 5.7e-13, J/phi 0.575 against 0.572.
- **Gamma dose:** 1.55e-13 ± 10% against 4.6e-14. MCNP warned that its Cd-113 data (48113.00c) has no
  gamma production; in OpenMC the cadmium filter makes over half the gammas at the opening. The 2021
  gamma doses with cadmium are probably about 3x too low.
- **Sn against OpenMC,** same mesh, isotropic source: flux 1.17e9 against 1.14e9 ± 1.7%, fast 5.13e-13
  against 5.23e-13, J/phi 0.627 against 0.629.

## 3. The exit

J/phi is set mostly by the last few centimetres (`exit_study.py`). 3 cm of LiF (Li-6) mixed 50/50 with
lithiated polyethylene, 7.5 < r < 25, raises it from 0.62 to 0.73 in Sn and keeps 69% of the flux.
LiF alone gives more fast dose, lithiated polyethylene alone too much thermal flux, lead ducts too
little J/phi. The plate is fixed from here on.

## 4. The loop

`design.py`: an adjoint for each response, a price on each limit found by bisection, two step sizes a
time, OpenMC with the real source every five accepted steps.

- **J/phi:** the first run stuck at 0.70, since the loop could not see what its steps did to J/phi,
  whose adjoint needs a directional source. The epithermal flux over a wide disc (r < 25) just past
  the opening stands in for it: over 77 designs ln(J/phi) followed its logarithm to 0.1%
  (correlation -0.98). With that priced like the other limits the loop went on.
- **Whole materials:** rounding the converged design (10% of the free volume mixed) put the fast dose
  25% over. Whole-cell swaps from there failed: the gradient does not hold for them. Raising the
  penalty on mixing (kappa 3, 10, 30) brought the mixed volume to 0.8% at no loss of flux; rounding
  and a few swaps then finished it.
- **Target position:** tried at ±5 cm after every check, always worse.

OpenMC, 2021 source, statistical errors in brackets where they matter:

| | Flux | Fast (e-13) | Gamma (e-13) | Thermal | J/phi | Time |
|---|---|---|---|---|---|---|
| Start with the exit plate | 9.84e8 | **8.15** (2.0%) | 1.68 (14%) | 0.008 | 0.710 | |
| Converged, mixed (`loop2`) | 1.34e9 | 6.74 (2.1%) | 1.30 (16%) | 0.034 | 0.710 | 195 min |
| Sharpened (`sharp1`) | 1.38e9 | **7.20** (2.0%) | 1.26 (9%) | 0.038 | **0.691** (0.7%) | 74 min |
| Whole cells (`pure3`) | 1.29e9 | **7.21** (1.1%) | 1.48 (12%) | **0.051** | 0.711 | 17 min |
| **Turned parts (`final`)** | **1.23e9** (0.2%) | **6.55** (0.5%) | 1.28 (2.7%) | 0.046 | 0.704 (0.2%) | |

Bold in the first four rows: outside the limit. The turned parts meet all of them.

## 5. Turned parts

![Figure 1](img/bnct-mix.png)

**Figure 1.** The start, the loop's design in whole cells, and its redrawing as turned parts, on a
section through the axis (r mirrored). Dotted: the opening. Slopes are drawn, and were checked, as
steps of the 4 cm mesh.

`buildable.py` redraws the design: an AlF3 core around and ahead of the target in aluminium, an MgF2
shell, the start's cadmium and bismuth filters, a 4 cm AlF3 disc behind them, a cone lined with MgF2
and a heavy water ring in its wall. The beryllium behind the target goes from 10 to 3.4 cm.

What each part does (Sn with the loop's bias; ln of value over limit, positive is over):

| Change | Flux | Fast | Thermal |
|---|---|---|---|
| None | 1.21e9 | -0.06 | -0.11 |
| No AlF3 disc | 1.37e9 | +0.28 | -0.56 |
| No MgF2 shell | 1.26e9 | +0.17 | -0.40 |
| No MgF2 lining | 1.29e9 | +0.13 | -0.56 |
| No heavy water | 1.23e9 | +0.03 | -0.50 |
| Heavy water in the disc too | 1.19e9 | -0.09 | +0.15 |
| Cadmium around the moderator | 1.18e9 | -0.04 | -0.18 |

The small pieces mattered: a first redrawing without the disc and the heavy water had 85% more fast
dose. They trade thermal flux the limit leaves spare for fast dose. The loop's PTFE, Al2O3, BeO and
titanium were not needed.

## 6. Open

- **The source.** beam-target's 18 MeV p-Be spectrum is harder than the 2021 one (mean 4.25 against
  3.07 MeV at 0 degrees). With it, at the same yield, the final design has a fast dose of
  8.90e-13 ± 0.7%, **27% over the limit**; the rest is unchanged. beam-target's own yield is also
  lower, 2.18e13 n/s at 0.3 mA. Which source is right is not settled.
- **Leakage** in other directions is neither limited nor scored.
- **Engineering:** no can for the heavy water, no gaps, no cooling, no activation.
- **Smooth cones** have not been checked, nor tumour against healthy tissue dose in a phantom.

## 7. Commands

    cd problems/bnct
    python sn_rz.py library                # needs NJOY on PATH for new gamma data
    python exit_study.py
    python design.py --name loop1
    python design.py --name loop2 --resume runs/design/loop1/it027b --iterations 60 --tau 0.8
    python design.py --name sharp1 --resume runs/design/loop2/it024b --kappas 3 10 30 --stop-gain 0.004
    python design.py --name pure3 --resume runs/design/sharp1/it022a --pure --tau 5 \
        --stop-gain 0.002 --particles 3000000
    python buildable.py --bias runs/design/pure3/history.json
    python buildable.py --bias runs/design/pure3/history.json --only final --check final

`loop1` ran before J/phi was priced; a new run starts with it, and need not be resumed. The 2021
source is read from `runs/ref/sdef-0deg.txt`, which is not in the repository; without it
beam-target's is used.
