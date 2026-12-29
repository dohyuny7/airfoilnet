# Phase 4 review: multi-fidelity model comparison

Date: 2026-12-28. Branch `claude/project-thread-9xtmuh` (off `phase3`). Plan: [2026-12-23-phase4-multifidelity-model.md](../superpowers/plans/2026-12-23-phase4-multifidelity-model.md). Tables and figures: `docs/figures/phase4/{flat,strict}/`.

**Headline.** An XFOIL surrogate fine-tuned on 100 RANS airfoils (`transfer`) predicts pre-stall Cd on unseen airfoils with a mean error of 8.5 counts, or 2.8 % of the RANS value. NeuralFoil is at 18.3, raw XFOIL at 23.4 and the best RANS-only model at 29.3. The gain over NeuralFoil is clear from 57 training airfoils up. At 4 airfoils NeuralFoil is better.

1 count = 1e-4 in Cd. "Error" is against our own L3 RANS, not experiment (section 6).

## 1. What was compared

Inputs: 14 CST coefficients, log10 Re, alpha. Outputs: Cl, ln Cd, Cm, each with a standard deviation.

| Name | Idea | Uses XFOIL |
|---|---|---|
| `hf_nn`, `hf_gp` | network / Gaussian process on RANS only | no |
| `delta` | XFOIL surrogate + learned correction | yes |
| `transfer` | XFOIL surrogate, weights fine-tuned on RANS with a pull back to the start | yes |
| `cokriging` | GP on RANS with the XFOIL surrogate as scaled mean (Kennedy-O'Hagan form) | yes |
| NeuralFoil, raw XFOIL, XFOIL surrogate | no RANS at all | reference |

**Training budget.** 4, 7, 14, 29, 57 or 100 airfoils with 7 points each, drawn by whole airfoil, 10 seeds. A point RANS could not solve still counts as spent. At 100 airfoils all seeds share one training set, so their spread is training noise only.

**Test set.** 20 random airfoils and 4 named ones, none used in the surrogate, tuning or training. Random and named are always reported apart.

**Regimes**, from each polar's RANS Cl_max angle: attached (more than 4 deg below), near stall (within 4 deg below), post-stall. The headline is pre-stall, meaning the first two together.

## 2. RANS labels

A point that hit the 10,000-iteration cap is kept if, over its steadiest 1,000 iterations after iteration 2,000, Cl stays within ±0.002 and Cd within ±1 count. Its label is the window mean ("flat" rule, your decision). The "strict" rule keeps converged points only.

| Set | Converged | Flat | Unusable | Total |
|---|---|---|---|---|
| Training pool | 523 | 161 | 16 | 700 |
| Test | 530 | 164 | 26 | 720 |

## 3. Keeping the test honest

- Test rows stayed locked in code until `configs/phase4_frozen.json` was committed (2026-12-27).
- Tuning used 5-fold cross-validation by airfoil on the pool: 20 random trials per network, both settings for each GP.
- The figure and interval code was committed before any test score existed.
- The test ran once. Nothing was retuned afterwards.
- One exposure: a sanity check of the finished RANS run printed min, median and max of the coefficients over all 1,420 points, test included. It informed no choice.

## 4. Results (flat rule, 20 random airfoils)

Intervals are 95 %, from resampling test airfoils.

![Cd learning curves](../figures/phase4/flat/learning_curve_cd.png)

Mean |ΔCd| before stall, counts:

| Training airfoils | 4 | 7 | 14 | 29 | 57 | 100 |
|---|---|---|---|---|---|---|
| `transfer` | 25.3 | 24.3 | 21.1 | 14.6 | 11.1 | **8.5** |
| `delta` | 28.9 | 27.4 | 27.0 | 24.8 | 23.1 | 19.0 |
| `cokriging` | 29.7 | 30.0 | 27.3 | 26.0 | 23.3 | 21.5 |
| `hf_nn` | 98.2 | 83.5 | 99.4 | 50.2 | 37.5 | 29.3 |
| `hf_gp` | 58.6 | 60.2 | 63.4 | 55.9 | 50.3 | 46.2 |

No RANS: NeuralFoil 18.3, raw XFOIL 23.4 (452 of 462 points, where it converged), XFOIL surrogate 27.4.

At 100 airfoils, by regime (random airfoils, mean / median error):

| | Attached, counts | Attached, % | Near stall, counts | Near stall, % |
|---|---|---|---|---|
| `transfer` | 1.4 / 0.4 | 0.7 / 0.4 | 22.2 / 7.4 | 6.8 / 2.4 |
| NeuralFoil | 5.2 / 2.8 | 3.4 / 2.5 | 43.5 / 22.3 | 12.5 / 8.2 |
| raw XFOIL | 6.3 / 2.4 | 3.7 / 2.1 | 57.8 / 24.6 | 18.5 / 8.7 |

Means sit far above medians because a few near-stall points miss badly.

**Against NeuralFoil** (`transfer` minus NeuralFoil on the same points, counts; negative means `transfer` is better):

| Training airfoils | Attached | Near stall | Pre-stall |
|---|---|---|---|
| 4 | -0.4 (-1.6 to +1.1) | +21.1 (+1.7 to +42.6) | +6.9 (+0.5 to +14.1) |
| 7 | -1.2 (-2.0 to -0.3) | +19.7 (+0.6 to +41.1) | +5.9 (-0.6 to +13.2) |
| 14 | -2.1 (-2.7 to -1.4) | +12.0 (-4.0 to +28.5) | +2.8 (-2.8 to +8.6) |
| 29 | -3.0 (-4.4 to -1.9) | -5.1 (-18.0 to +6.6) | -3.7 (-8.5 to +0.7) |
| 57 | -3.4 (-5.0 to -2.1) | -14.7 (-26.9 to -3.7) | -7.2 (-11.8 to -3.1) |
| 100 | -3.9 (-5.6 to -2.6) | -21.4 (-35.6 to -7.0) | -9.8 (-15.1 to -4.5) |

Near stall sets the pre-stall number.

**Budget ratio K.** How many times more RANS airfoils the better RANS-only model needs to match `transfer`:

| `transfer` airfoils | K, flat | 95 % range | K, strict | 95 % range |
|---|---|---|---|---|
| 4 | > 25 | 11.0 to cap | 22.1 | 7.7 to cap |
| 7 | > 14.3 | 6.7 to cap | 13.9 | 5.4 to cap |
| 14 | > 7.1 | 4.8 to cap | > 7.1 | 3.8 to cap |
| 29 | > 3.4 | at cap | > 3.4 | 2.5 to cap |

The cap is 100 airfoils divided by the row's budget. The largest K comes at 4 airfoils, where `transfer` is worse than free NeuralFoil. So K measures data efficiency, not usefulness, and should not be quoted without that.

**Cl_max** (31 random polars whose peak is bracketed): mean error 0.049 for `transfer` at 100 airfoils, 0.102 for NeuralFoil, 0.135 for raw XFOIL (26 polars). Angle error 0.68, 1.6 and 1.8 deg.

**Strict rule.** Same ranking. `transfer` at 100 airfoils: 9.1 counts against NeuralFoil's 18.5 (difference -9.3, -15.2 to -4.0).

## 5. Where it is weak

- **Uncertainty bands are too wide.** At 100 airfoils `transfer`'s 50 % band holds 80 / 77 / 86 % of points (Cl / ln Cd / Cm) and its 95 % band 98 / 97 / 99 %. This already showed in development and I left it, so read the bands as conservative. The likely cause is a Gaussian fitted to errors with a few large stall misses; I have not tested that.
- **Near stall** a 22-count mean error remains, and `transfer` overpredicts Cd there by 13 counts on average.
- **Named airfoils:** before stall `transfer` has 4.8 counts and 0.012 in Cl, against NeuralFoil's 12.2 and 0.027. In attached flow its Cl error (0.0098) is slightly worse than NeuralFoil's (0.0084). S809 is 21 % thick, outside the 8-18 % design space, so it is extrapolation, and its predicted Cl is visibly low through the linear range in the figure below, where XFOIL alone is closer.

![Named airfoils](../figures/phase4/flat/named_polars.png)
![Calibration](../figures/phase4/flat/calibration.png)

### 5.1 Is the near-stall error a stall-angle error?

Not in a way this check can show. The idea was that Cd is steep near stall (about 43 counts per degree on the test polars), so stall predicted at a slightly wrong angle would become a large Cd error. `scripts/stall_check.py` slides each predicted polar along alpha until its Cl peak lines up with RANS, then rescores the same near-stall points. It was run after the test, selected nothing, and changed no model.

Mean near-stall |ΔCd|, counts, random airfoils whose Cl peak is bracketed in both RANS and model:

| Model | Before | Peaks aligned | Change (95 %) | Best possible shift |
|---|---|---|---|---|
| `transfer`, flat rule (17 airfoils) | 25.4 | 35.8 | +10.5 (-7.3 to +29.3) | 8.2 |
| `transfer`, strict rule (10 airfoils) | 32.9 | 33.9 | +1.0 (-23.3 to +23.3) | 9.0 |

- Aligning the peaks did not reduce `transfer`'s error, and its median got worse (6.7 to 24.3 counts, flat). Its stall angle is off by 0.75 deg on average with no lean to early or late (mean +0.01 deg).
- The check is blunt. Alpha steps are 1-2 deg and Cl is flat at its peak, so the peak angle itself is uncertain by a good part of a degree, and at 43 counts per degree that alone adds error of the size being measured. A real but small stall-angle effect could hide in it.
- "Best possible shift" is fitted to the RANS Cd of each polar. It shows that much of the error looks like a slide along alpha, but it is a ceiling, not evidence that stall angle is the cause.

So the cause of the remaining near-stall error is open. What is measured: XFOIL, the starting point, is also worst there, and the training set has only about two near-stall points per airfoil.

## 6. What the numbers do not say

- **The target is L3 RANS, not truth.** For NACA 0012 at alpha 10, L3 Cd is 4.4 counts above the grid-extrapolated value, and SU2 is 5.6 counts above Ladson's tripped data for alpha up to 10. The models learn that bias. `transfer`'s 1.4 counts in attached flow is smaller than either.
- **Fully turbulent only.** No transition model (your decision), so laminar-flow airfoils get no credit.
- **NeuralFoil and XFOIL were not built to match our RANS.** Part of their error is a systematic difference between solvers, which `transfer` is trained to remove.
- 20 random airfoils is a small test set, hence the wide intervals.

## 7. Sign-off

Signed off by Dohyun on 2026-12-28 (Pacific), yes to all three items:

1. **Claim for the report.** "On 20 unseen airfoils, the multi-fidelity model is closer to our fully turbulent RANS than NeuralFoil: 2.8 % mean pre-stall Cd error (8.5 counts) against 6.5 % (18.3 counts). It was trained on 684 usable RANS points from 100 airfoils. RANS-only models did not reach it with the same runs." The claim is agreement with this RANS setup, not better accuracy in general or against experiment. If K is quoted, the interval goes with it: more than 25x at 4 airfoils, 95 % interval from 11x.
2. **Phase 5 model.** `transfer` trained on 100 airfoils, kept inside the 8-18 % thickness range.
3. **Uncertainty bands.** Left conservative. Recalibration is future work and would need new test airfoils for a fair score.
