# Phase 2 review: SU2 RANS pipeline and verification & validation

Date: 2026-12-06. Branch `phase2` (off `phase1`). Nothing pushed; phase2 exists only on this Mac.

Source of truth for every ruling: `.superpowers/sdd/2026-12-05-phase2-su2-vv/progress.md`. Task reports and reviews are in the same folder. Detail documents: [phase2_benchmark.md](phase2_benchmark.md) and [phase2_validation.md](phase2_validation.md). Figures: `docs/figures/phase2/`. Reference data and sources: `data/reference/README.md`.

Headline: the pipeline works and is verified against NASA TMR, but no mesh level meets the 1-count drag rule I set, and the mesh level for Phase 3 is yours to choose (section 7, item 1).

---

## 1. What Phase 2 built

Input: an airfoil's coordinates, a Reynolds number, an angle of attack. Output: Cl, Cd, Cm from SU2 8.6 RANS, with a status (converged / oscillating / max_iter / diverged / error), y+ and the full history.

```
coords (Selig)
   |
build_cmesh(coords, Re, level L1..L4)     gmsh structured C-mesh, SU2 .su2 file
   |
run_case(mesh, Re, M, alpha)              SU2 8.6, SA, Roe + LOW_MACH_CORR, 1 MPI rank
   |                                      stop on residual (-12), classify the history
run_polar_hf / build_hf_dataset           alpha sweeps, 9 cases at once, resumable shards,
   |                                      template hash in meta.json
data/raw/hf_*/   (git-ignored)
```

Plus: reference data loaders (`airfoilnet/reference.py`), a GCI module (`airfoilnet/hf/gci.py`), and the scripts `verify_naca0012.py`, `validate.py`, `benchmark_su2.py`. 141 fast tests, 8 slow.

### 1.1 The mesh, in STAR-CCM+ terms

`build_cmesh` is a structured C-mesh: the airfoil is wrapped by one block family that continues into the wake. In STAR-CCM+ this is closest to a directed mesh (a quad-only, mapped block) with a fully resolved prism layer, except that here the "prism layer" is not a separate layer with a total thickness. The wall-normal spacing is one geometric progression from the wall to the farfield, and the first cell height sets y+.

- **y+ target.** Wall spacing is set from a flat-plate skin-friction estimate so that y+ is at most 1 as a design target (flat-plate estimate, not a guarantee; measured values below). That is the low-y+ wall treatment without wall functions: the first cell sits in the viscous sublayer and SA integrates down to the wall. There are no wall functions anywhere.
- **Four levels, L1 (coarse) to L4 (fine).** Each level divides every interval count by sqrt(2) and multiplies the first cell height by sqrt(2), so the levels are geometrically similar. That similarity is what GCI needs. NACA 0012 at Re 6e6: L1 24,752 / L2 49,152 / L3 98,464 / L4 196,608 cells. First cell 2.2e-6 to 7.9e-7 chord. Wall growth ratio 1.148 / 1.102 / 1.071 on L2-L4 (L1 is exempt at 1.215 because of the similarity).
- **Farfield** 500 chords, semicircle plus a wake box to x = 500. Blunt trailing edges get a separate wake block (the base is kept, not sharpened).
- **Mesh quality.** Minimum scaled Jacobian 0.84 after the wake-mapping fix. Very high aspect ratios in the wake (maximum aspect ratio about 1.4e6 after the outlet spacing fix, `OUTLET_FIRST_L4`); the ledger lists it as accepted, not fixed.
- **y+ reporting.** `yplus_max` excludes the blunt trailing-edge base (a separated dead-air region where y+ is set by wake cells, not by the wall rule). L4 was set to y+ 0.18 (flat-plate), because the first L1 profile had y+max 1.44 at the leading edge. At alpha 10, L1/L2 still exceed 1 at the suction peak (1.64 / 1.14); L3/L4 are below 1 (0.79 / 0.56). At alpha 15 L3 is 1.01 (L4 0.70). Across the 37 L3 validation cases, 8 have y+ max above 1 (max 1.20): S809 at alpha 10-16 reaches 1.04-1.20, and NACA 0012 at alpha 15-18 reaches 1.01-1.08. So at L3 the y+ <= 1 rule holds at moderate alpha and is exceeded by up to 20% in the high-alpha, suction-peak cases that Phase 3 will include. SA is tolerant of y+ of about 1.2, but this is a decision (section 7, item 9).

### 1.2 The solver, in STAR-CCM+ terms

- **SA** is Spalart-Allmaras, the one-equation turbulence model. In SU2 8.6 the option `KIND_TURB_MODEL= SA` is the "noft2" variant (no trip term). It is fully turbulent from the leading edge: no transition model.
- **Roe with LOW_MACH_CORR.** The flow is M 0.15. Plain Roe upwinding adds too much numerical dissipation at low Mach, which showed up as spurious pressure drag on every mesh level. LOW_MACH_CORR is SU2's fix to the Roe dissipation at low Mach. It is the same idea as the low-Mach preconditioning-style treatments you would use in STAR-CCM+'s coupled solver, but it modifies the flux dissipation, not the time-stepping system. See section 3.3 for what it changed.
- **Stopping.** SU2 stops on the density residual dropping to -12 absolute (`stop="residual"`, the default for datasets). That corresponds to a residual monitor stopping criterion. Cases also get a classification from the Cl/Cd history, which is the equivalent of a report monitor (asymptotic/standard-deviation) criterion: `converged` if the coefficients are flat, `oscillating` if they are not flat but Cl moves by less than 0.02 over the last window (the reported coefficient is then the window mean), `max_iter` if the iteration limit is reached with larger Cl swings, `diverged` for NaN/non-zero exit, `error` for no history. A second stop mode, `coeffs` (Cauchy on lift and drag), exists but is not the default.
- **Warm starts** (restarting alpha n+1 from alpha n) are an option, off by default. Task 4 measured warm as slower for the residual stop (1733 cold vs 2761 warm iterations, NACA 0012 L1 alpha 4), and warm and cold agree to 1.5e-7 in Cl.
- **Parallel.** One MPI rank per case, nine cases at once, killable (SIGTERM kills `prterun`/SU2 cleanly; a bug where gmsh replaced the handler was caught in review and fixed).

---

## 2. Rulings made on your behalf

Every "Ruling:" in the ledger. "Cost if wrong" is in plain words. Items with a number in the last column are in section 7.

| # | Ruling | Cost if wrong | In section 7 |
|---|---|---|---|
| 1 | Keep the design-space airfoil list (NACA 0012, 4412, SD7037) unchanged. S809 and the TMR NACA 0012 are loaded as separate "validation" airfoils. | One import change. | |
| 2 | S809 CST-fit test uses the measured error plus about 20% headroom (the order-6 fit misses 1e-3). The CFD uses raw coordinates; the CST fit only shows how far S809 sits from the design space. | None for results. | |
| 3 | If the L1 y+ exceeded 1, lower the L4 target y+ (to 0.18 flat-plate) rather than relax the test. It was lowered. | About 10% more cells. | |
| 4 | TMR's NASA host fails TLS (certificate name mismatch). Use the official mirror `tmbwg.github.io/turbmodels`, no certificate bypass. | Re-fetch from the NASA host later. | |
| 5 | The finest-grid TMR SA values exist only at alpha 10. So alpha 10 is gated against the finest grid, alpha 0 against the 897x257 table, alpha 15 is report-only. | The alpha-0 check is looser (the reference itself has grid error). | |
| 6 | Wall-normal growth cap 1.15 on L2-L4. L1 gets whatever geometric similarity gives (about 1.2). | L1 is a bit less accurate; it only affects the coarse GCI point. | |
| 7 | Task 5 benchmark still done, Mac is the plan of record (your choice); the PC is a one-line estimate. | None. | 2 |
| 8 | L4 target y+ lowered (see 3). | About 10% more cells. | |
| 9 | `yplus_max` excludes the blunt trailing-edge base. | y+ at the base is not reported. | |
| 10 | Extra "converged" test: the final density residual must be at most -12 (SU2's own setting), on top of the brief's rule. Warm starts never show an 8-order drop from their own maximum. | None; it is stricter. | |
| 11 | Added a `coeffs` stop mode (Cauchy on lift and drag). Then superseded: datasets default to `stop="residual"`, and warm start is an option that defaults off, decided by the benchmark. | Benchmark rerun. | |
| 12 | Task 5 scope cut: full plan was about 11 h on 9 cores, too long and hot. Cut to a config comparison on 12 cases plus a limited stage. | Projection less precise on L3 and high alpha. | 2 |
| 13 | Task 5 finished from partial data after you said stop (12 cases at 1x9, 10 at 3x3). No further benchmark runs; L3/L4 costs come from Task 6 instead. 1 rank x 9 jobs wins (about 2.3x). Warm stays off. | Phase 3 time projection less precise. | 2 |
| 14 | Added `LOW_MACH_CORR= YES` to the SU2 template (an agent's call, mid-phase). | It could change answers in regimes not checked (stalled flow, other airfoils). | 3 |
| 15 | Production level L3, PROVISIONAL. No level meets the 1-count rule. | Phase 3 labels carry a smooth, positive Cd bias: about 4-5 counts at moderate alpha, about 12 counts (5.7%) near stall. L4 roughly doubles-plus the budget; L2 doubles the bias. | 1 |
| 16 | Cp figure uses TMR's CFL3D SA Cp (897x257), the only SA Cp file on the mirror. | None; Cp is not gated. | |
| 17 | Task 7 starts at L3 in parallel with the Task 6 review, to make the 11:00 deadline (L3 sweeps are 3+ h). | If the review had forced a template or level change, the validation runs would be redone. It did not. | |

Rulings 3 and 8 are the same ruling (it appears once in the pre-flight and once when Task 3 applied it).

---

## 3. Verification: NACA 0012 vs NASA TMR

Case: NACA 0012 (TMR sharp-trailing-edge definition), Re 6e6, M 0.15, SA, residual stop -12, cold start, alpha 0 / 10 / 15, four levels. Script: `scripts/verify_naca0012.py --report`. Figures: `naca0012_grid_convergence.png`, `naca0012_cp_a10_L3.png`. GCI follows Celik et al. 2008 (3 grids, safety factor 1.25).

### 3.1 Grid study (final, LOW_MACH_CORR on)

dCd is SU2 minus TMR, in counts (1 count = 1e-4). Wall time is under 9-way CPU sharing.

| alpha | level | iters | wall (min) | y+ max | Cl | Cd (counts) | dCl vs TMR | dCd vs TMR |
|---|---|---|---|---|---|---|---|---|
| 0 | L1 | 1804 | 3.5 | 0.72 | 0 | 82.63 | 0 | +0.97 |
| 0 | L2 | 2838 | 12.2 | 0.51 | 0 | 81.86 | 0 | +0.20 |
| 0 | L3 | 4465 | 32.3 | 0.36 | 0 | 81.53 | 0 | -0.12 |
| 0 | L4 | 6725 | 73.1 | 0.25 | 0 | 81.40 | 0 | -0.26 |
| 0 | extrapolated | | | | 0 | 81.30 | | -0.36 |
| 0 | TMR 897x257, 7 codes | | | | 0 | 81.66 (81.2-83.0) | | |
| 10 | L1 | 835 | 1.8 | 1.64 | 1.0775 | 141.42 | -1.24% | +18.89 |
| 10 | L2 | 1600 | 7.0 | 1.14 | 1.0838 | 131.90 | -0.66% | +9.37 |
| 10 | L3 | 2314 | 20.1 | 0.79 | 1.0871 | 127.15 | -0.36% | +4.62 |
| 10 | L4 | 4355 | 56.4 | 0.56 | 1.0888 | 124.87 | -0.20% | +2.34 |
| 10 | extrapolated | | | | 1.0907 | 122.72 | -0.03% | +0.19 |
| 10 | TMR finest grid, 6 runs | | | | 1.0910 (1.0906-1.0913) | 122.53 (122.1-122.7) | | |
| 15 | L1 | 1257 | 2.8 | 2.10 | 1.4985 | 259.90 | -3.43% | +47.18 |
| 15 | L2 | 1338 | 6.3 | 1.46 | 1.5229 | 234.93 | -1.86% | +22.21 |
| 15 | L3 | 2259 | 19.8 | 1.01 | 1.5355 | 222.41 | -1.05% | +9.70 |
| 15 | L4 | 3880 | 52.9 | 0.70 | 1.5420 | 216.29 | -0.63% | +3.58 |
| 15 | extrapolated | | | | 1.5491 | 210.35 | -0.17% | -2.37 |
| 15 | TMR 897x257 (not gated) | | | | 1.5518 | 212.71 (207.3-215.9) | | |

Observed order of convergence (alpha 10): p(Cl) 1.90, p(Cd) 2.10. Alpha 0: p(Cd) 2.49. Alpha 15: 1.87 / 2.05. All triplets are monotonic. (p and GCI of Cl at alpha 0 are round-off, meaningless, because Cl = 0 by symmetry.) This is the second-order behaviour you want from a second-order scheme.

### 3.2 Acceptance

| Gate | Value | Limit | Result |
|---|---|---|---|
| alpha 0, extrapolated Cl | 1.8e-9 | 1% | pass |
| alpha 0, extrapolated Cd vs TMR | 81.30 vs 81.66 (-0.36 counts) | 2 counts | pass |
| alpha 10, extrapolated Cl vs TMR | 1.0907 vs 1.0910 (-0.03%) | 1% | pass |
| alpha 10, extrapolated Cd vs TMR | 122.72 vs 122.53 (+0.19 counts) | 2 counts | pass |
| GCI_fine(Cd) on the production level L3 | 4.48% at alpha 10 (0.37% at alpha 0; 6.82% at alpha 15, not gated) | 2% | **miss** |
| Production-level rule (alpha 10: Cl within 0.5%, Cd within 1 count of the extrapolated value) | L4 0.17%, 2.15 counts; L3 0.33%, 4.43 counts; L2 0.63%, 9.18 counts | | **no level qualifies** |

Two honest misses:

1. **No mesh level meets the 1-count production rule.** Even L4 is 2.15 counts off at alpha 10. With p about 2 the error halves per level, so 1 count would need about L5-L6 (400-800k cells), which Phase 3 cannot afford.
2. **GCI_fine(Cd) on L3 is 4.48% at alpha 10, against a 2% limit.** L4 (the L4/L3/L2 triplet) is 2.15%, also just over. The first version of the report quoted L4's number as if it were L3's; the review caught it and it was corrected. GCI_fine is the error band of the finest grid in a triplet, so L3's value comes from the L3/L2/L1 triplet.

What does pass: the Richardson-extrapolated values from the three finest levels agree with TMR's finest-grid values to 0.03% in Cl and 0.19 counts in Cd at alpha 10. So for NACA 0012 the solver converges to the right answer; the L3 mesh is simply not fine enough to be within 1 count of it. The Cp distribution at alpha 10 on L3 overlays TMR's CFL3D Cp within plotting resolution (not gated).

### 3.3 What LOW_MACH_CORR did

The first full study ran with plain Roe. Extrapolated values passed (alpha 10 Cd 122.88), but the individual levels were far off: alpha 10 Cd 160.6 / 140.0 / 130.5 / 126.3 counts on L1-L4. Splitting drag: friction drag was nearly constant across levels (59.9 to 61.7 counts) and the error was almost all pressure drag (100.7 / 79.1 / 69.1 / 64.6), i.e. spurious numerical drag, not wall spacing. Targeted L2 alpha 10 tests:

| Change | cells | Cd (counts) |
|---|---|---|
| baseline (plain Roe) | 49k | 139.96 |
| LOW_MACH_CORR | 49k | 131.90 |
| SLAU2 flux | 49k | 133.56 |
| 2x streamwise surface points | 82k | 132.93 |
| 2x wall-normal points | 98k | 135.24 |
| 2x wake points | 66k | 139.40 |
| MUSCL_TURB | 49k | 140.16 |

LOW_MACH_CORR gave the largest gain at no cell cost and fewer iterations (3-31% fewer at L2), so it was adopted and the whole study re-run. A reviewer checked that the extrapolated answer is the same with and without it, and judged it legitimate. The mesh family was not changed; streamwise surface resolution is the next lever if more accuracy is wanted.

---

## 4. Validation: SU2 vs experiment and XFOIL

Everything at L3 (about 98k cells), residual stop, cold start; XFOIL tripped 0.01/0.10 (dataset setting) plus 0.05/0.05 for the Ladson comparison. 37 SU2 cases, 3 h 24 min wall at 9 at once. 35 converged, 2 oscillating. Full table and notes: `phase2_validation.md`, `validation_errors.csv`. Figures: `naca0012_validation.png`, `naca4412_tmr_case.png`, `naca4412_re3e6_sweep.png`, `naca4412_cp_a13.87.png`, `s809_validation.png`.

Error = source minus reference, source interpolated at the reference alphas. "lo" means reference alpha at most 10. "near" means within 4 deg below the reference Cl_max alpha.

### 4.1 NACA 0012 vs Ladson (NASA TM 4074, Re 6e6, M 0.15, tripped)

| Source | alpha <= 10: dCl | alpha <= 10: dCd (counts) | near Cl_max: dCl | near Cl_max: dCd (counts) |
|---|---|---|---|---|
| SU2 SA L3 | +0.016 | +5.6 | +0.037 | +54.8 |
| XFOIL 0.01/0.10 | +0.021 | +1.8 | +0.103 | +8.7 |
| XFOIL 0.05/0.05 | +0.023 | +0.2 | +0.105 | +0.9 |

Cl_max: SU2 1.648 at 17 deg (1 deg step), Ladson 1.635 at 17.24 deg, XFOIL at least 1.74 (lower bound, see below).

- **Ladson's stall at alpha >= 18 is not captured by either code.** Experimentally Cl falls to about 1.0-1.2 and Cd rises to 1800-4300 counts. SU2 SA stays at Cl 1.64 at 18 deg and XFOIL at 1.74. The "near Cl_max" window ends at 17.24 deg, so those error numbers say nothing about post-stall behaviour. SU2 matching Cl_max is a statement about the peak, not about stall.
- **Turbulence state.** SU2 SA is fully turbulent from the leading edge. The experiments and XFOIL are tripped, with XFOIL doing e^N transition ahead of the trip where it applies. That likely explains part of the +5.6 count Cd offset at low alpha (XFOIL is +0.2 to +1.8) and part of the S809 gap. No separate attribution was made.
- At alpha <= 10 all three are within about 0.016-0.023 in Cl.

### 4.2 NACA 4412 (TMR separation case, alpha 13.87, Re 1.52e6, M 0.09)

The repo has no experimental Cl/Cd for this case (see section 7, item 6), so the "reference" is the TMR CFL3D and FUN3D SA values, which are codes, not experiment.

| Source vs | dCl | dCd (counts) | Note |
|---|---|---|---|
| SU2 vs CFL3D | -0.022 | +2.2 | SU2 case is oscillating |
| SU2 vs FUN3D | -0.018 | -6.4 | SU2 case is oscillating |
| XFOIL vs CFL3D | -0.074 | +7.4 | |
| XFOIL vs FUN3D | -0.070 | -1.2 | |

SU2 is within 0.022 in Cl of the other RANS codes; XFOIL is low by 0.07. The SU2 value is a window mean of a non-converged case. The Cp figure is a final-iterate snapshot, labelled so, compared with Coles & Wadcock Cp and CFL3D.

### 4.3 NACA 4412 Re 3e6 sweep and S809

- NACA 4412, Re 3e6: SU2 vs XFOIL (no experiment): dCl -0.014, dCd +3.6 counts at alpha <= 10. SU2 alpha 10 is oscillating and enters that mean (flagged in the table). Cl_max: SU2 at least 1.83, XFOIL at least 1.78 (both at the last alpha, 16).
- S809, Re 1e6, M 0.15 assumed: SU2 vs XFOIL only: dCl +0.046, dCd -6.8 counts at alpha <= 10; near the peak dCl +0.18, dCd -51 counts. Cl_max: SU2 at least 1.32, XFOIL at least 1.17 (last alpha 16). The 0.18 Cl gap between two codes with no experiment to arbitrate says S809 is not validated, only compared.

### 4.4 Caveats on the Cl_max rows

The alpha step is 1-2 deg. Where the peak is the last computed alpha, Cl_max is not bracketed, so it is a **lower bound**: XFOIL NACA 0012 (at 18), SU2 NACA 4412 Re 3e6 (at 16), S809 for both codes (at 16). Statements like "XFOIL overpredicts Cl_max by about 0.1" are lower bounds on the overprediction. Marked in the `note` column of the CSV.

**The two oscillating cases** hit 20,000 iterations without flat coefficients: NACA 4412 at 13.87 deg (Re 1.52e6) and NACA 4412 Re 3e6 alpha 10. Coefficients are means over the last window. They are flagged in the table and by a marker in the figures. NACA 0012 alpha 17 and 18 converged but took about 15k iterations.

---

## 5. Benchmark and machine recommendation (Phase 3)

Details and caveats: `phase2_benchmark.md`. Read these first:

- **Task 5 timings were measured before LOW_MACH_CORR** (plain Roe). After the change, L2 iterations fell 3-31%, so the Task 5 numbers are somewhat pessimistic.
- **L3 and L4 per-case costs come from Task 6** (NACA 0012, symmetric section, 3 alphas, 9 cases sharing the CPU), not from Task 5, which never ran L3/L4.
- The benchmark was stopped by you; it holds 12 cases at 1x9 and 10 at 3x3, on 2 designs and 3 alphas. Ranges are planning estimates, not uncertainty bounds.

Config comparison (L2, about 50k cells, SA, residual stop):

| Config (ranks x jobs) | Throughput (cases/h) | Mean iters |
|---|---|---|
| 1 x 9 | 36.2 measured, 54.8 ideal packing | 2589 |
| 3 x 3 | 13.7 measured, 15.5 ideal packing | 6455 |
| 9 x 1 | not measured; expected worst | |

One rank per case, nine cases at once, is 2.3-3.5x faster than 3x3. On the cases both finished, 3 ranks needed 2.73x more iterations to reach the same residual (cause not diagnosed; probably partitioned linear-solver/multigrid convergence). Coefficients agree to about 1e-5.

Cost per case at 9 concurrent, NACA 0012 (Task 6, with LOW_MACH_CORR):

| Level | cells | mean wall per case | 1,500 cases on the Mac |
|---|---|---|---|
| L1 | 25k | 2.7 min | about 8 h |
| L2 | 49k | 8.5 min | about 24 h |
| L3 | 98k | 24 min (NACA 0012 verification); 46 min mean over 37 validation cases | 67 h at 24 min; about 128 h at 46 min |
| L4 | 197k | 61 min | about 170 h or more (NACA 0012 alpha 0-15 only) |

L3 cost, measured on the Task 7 validation set (37 cases, same L3 template, 1 rank x 9 at once, NACA 0012/4412/S809, alpha -4 to 18): mean 46 min, median 28 min, max 168 min per case. The 24 min above comes from three NACA 0012 cases at alpha 0/10/15, so it is a lower bound. 1,500 L3 cases therefore take about 128 h on the Mac at the mean (about 5 days), 77 h at the median and 67 h at 24 min. The spread is driven by near-stall cases: the 7 cases above 60 min are NACA 4412 at alpha 6-16 (including the two oscillating cases, 152 and 168 min, which ran the full 20,000 iterations) and NACA 0012 at alpha 17-18 (about 137 min each), and together they are half of the total wall time. The projection depends on how many near-stall cases the Phase 3 sampling contains. The Windows PC at about 2.2x (unmeasured) would take about 58 h at the mean and about 30 h at the lower bound.

For random designs at L2, the plain-Roe benchmark gives 27-41 h for 1,500 cases (592 s mean, up to 947 s). Mean wall varied about 3x between cases, and alpha 16 (likely the slowest) was not run.

**Recommendation.** Run Phase 3 on the Mac at 1 rank x 9 jobs, cold start, residual stop, in resumable chunks. At L2 that is about 24 h (1-2 nights). At L3 it is about 3-5 days on the Mac (67-128 h, 128 h at the measured validation mean), or about 30-58 h on the Windows PC (i7-14700, 20 cores, about 2.2x by core count, unmeasured), which then becomes attractive. The final call is yours (section 7, item 2).

---

## 6. Known limitations

- Fully turbulent SA only: no transition. The XFOIL dataset (Phase 1) has a tripped and a free mode; only the tripped mode is comparable.
- Mesh convergence: L3 is not grid-converged to the 1-count level (above). Cd bias is smooth, positive and grows with alpha.
- Verified on one airfoil (NACA 0012) at M 0.15. The LOW_MACH_CORR effect on stalled flow or cambered sections is not checked beyond the validation runs.
- Validation has no S809 experiment, and no NACA 4412 experimental Cl/Cd.
- Stall: neither SU2 SA nor XFOIL reproduces Ladson's abrupt stall past alpha 18.
- Cases that do not converge (oscillating) are returned as window means and flagged; Phase 3 needs a rule for what to do with them.
- Task 5 timings are plain Roe; the 3x3 iteration penalty is undiagnosed; 9x1 not measured.
- Wall times in the Task 6 table are under 9-way CPU sharing; one case on an idle machine would be faster.

### Deferred minors (from the ledger; none changes a result)

- Mesh: blunt-base corner spacing jump 38x to 15x from L1 to L4, and base drag is about 5% of Cd; wake first-cell step 1.49 per level vs 1.414; max aspect ratio about 1.4e6.
- Runner: gmsh signal handler stays installed if `gmsh.initialize` itself raises; (the pidfile and `run_polar_hf` defaults items were fixed in the final-review wave: pidfiles are removed at exit, and `run_polar_hf` now has the dataset defaults).
- Benchmark: cell counts unverified; 3x3 selection bias (it was the slower config; the two lists differ); `winner()` bug on resumed stages; no results.parquet for partial data; the 1x9 table row shows full-12 means beside the matched-10 note; the Windows range is just the Mac range divided by 2.2.
- Verification: failed cases still write JSON; template-file comment not added (it would change the template hash); legacy HF meta without a template hash resumes with a warning (only `hf_benchmark` is such a directory, plain Roe, do not resume it); `--report` skips the hash check; (fixed in the final-review wave: meta now stores a hash of `mesh.py` + `su2.py` and the SU2 version).
- Validation: Ladson's three grit sets are pooled (per-grit Cl_max spread about 0.02); the "near" window is arbitrary when the reference peak is at the sweep end; Ladson points outside the XFOIL range are dropped; lower-bound flags are not on the sweep figures; some code paths (range/NaN/Cm, note logic) are untested; wall-clock line unverifiable.
- Data: README may still quote the old "tripped, N grit" string (unchecked); `test_s809_fits_cst` has a fragile `coef is u`; one test mixes a grid-prefix assertion.
- Tests: the slow tests were not re-run after Task 6's template change until this document; they pass (see the end of section 7).

---

## 7. For you to check / decide

Most important first.

1. **Phase 3 mesh level: L2, L3 or L4.** L3 is provisional. No level meets the 1-count rule, so this is a trade between bias and budget. Cd bias vs the extrapolated answer (NACA 0012, Re 6e6) and cost for 1,500 cases on the Mac:

   | Level | Cd bias at alpha 0 | at alpha 10 | at alpha 15 | Cl bias at alpha 10 | GCI_fine(Cd) at alpha 10 | Time |
   |---|---|---|---|---|---|---|
   | L2 | +0.6 counts | +9.2 (7.5%) | +24.6 | -0.63% | n/a | about 24 h |
   | L3 | +0.2 | +4.4 (3.6%) | +12.1 | -0.33% | 4.48% | about 67-128 h (46 min mean on the validation cases) |
   | L4 | +0.1 | +2.1 | +5.9 | -0.17% | 2.15% | about 170 h or more (NACA 0012 alpha 0-15 only) |

   The bias is smooth and same-signed, so a multi-fidelity model can learn some of it, but it is not constant. Production-level data: `data/raw/verify_naca0012/production_level.csv` (regenerate with `scripts/verify_naca0012.py --report`).

2. **Phase 3 machine: Mac or Windows PC.** The numbers are in section 5. Mac: already set up, verified, about 24 h (1-2 nights) at L2 or about 3-5 days (67-128 h) at L3. PC: about 2.2x by core count (an estimate, not a measurement): about 11 h at L2 and 30-58 h at L3, but it needs WSL2/SU2 setup and re-verification. Which level you pick in item 1 mostly decides this.

3. **LOW_MACH_CORR template change.** An agent added `LOW_MACH_CORR= YES` mid-phase, after the Task 5 benchmark and after the slow tests were last run. It removed most of the spurious drag and agreed with plain Roe after extrapolation, but it is a numerics change in the template you did not approve. Check the table in section 3.3 and say whether you accept it.

4. **S809 coordinates are OCR.** They come from the text layer of the OSTI scan of the NREL report (NREL/SR-440-6918, Somers 1989, OSTI 437668), Table 2. Rows at x/c 0.85-0.95 were scrambled in the OCR and were reconstructed by position. The checks were monotone x, smooth z and thickness 0.2096 (the expected 21%), and a (0,0) leading-edge point was added. No one compared the numbers with the printed table by eye. Eyeball `data/airfoils/s809.dat` against the report (rows 0.85-0.95 in particular). The CST fit error of 1.25e-3 is all at the trailing edge, so it does not indicate a coordinate problem.

5. **No S809 experimental data in the repo.** The report gives clean/rough Cl/Cd only as plots; I did not hand-digitise. S809 results are RANS vs XFOIL only, and the 0.18 Cl gap near the peak cannot be attributed.

6. **NACA 4412 reference is TMR codes plus Cp only.** The TMR page gives CFL3D and FUN3D SA values for Cl/Cd (897x257, second finest grid) and Coles & Wadcock's experimental Cp, but no experimental Cl or Cd. So the NACA 4412 Cl/Cd error is "SU2 vs two other RANS codes", not vs experiment, and the SU2 case is oscillating.

7. **Deferred minors.** The list is in section 6. None changes a number in this document; I suggest reading it once and striking anything you want fixed before Phase 3.

8. **Oscillating-case rule for Phase 3.** Cases that do not converge are stored as window means with status `oscillating` or `max_iter`, and they cost the most (two validation cases took 152 and 168 min, 5-6x the median). Decide before generating data: keep them flagged, drop them from training, or cap iterations lower.

9. **y+ slightly above 1 at high alpha / S809.** Accept y+ up to about 1.2 at L3 (SA tolerates it), or lower `YPLUS_L4` (cost: more cells, and the verification runs would have to be redone).

10. **Push.** `phase2` is local only. Nothing has been pushed. Say when.

Also worth a look in the figures: `naca0012_grid_convergence.png` (are the three finest levels on a straight line vs 1/N, with the TMR band hit?), `naca0012_validation.png` (stall region past 17 deg), `naca4412_cp_a13.87.png` (suction side separation vs Coles & Wadcock).

### Verification at the time of writing

- `pytest -q`: 141 passed (after the final-review fix wave), 8 deselected.
- `pytest -m slow -q`: 8 passed, 137 deselected (before the final-review wave; not re-run) in 9 min 21 s, run after the LOW_MACH_CORR template change. The slow-test bounds held with the new template (no failures, nothing loosened).
