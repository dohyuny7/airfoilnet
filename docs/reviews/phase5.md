# Phase 5 review: does RANS data change which airfoil you pick?

Date: 2026-12-29. Branch `claude/project-thread-ssu87r`. Plan: [2026-12-29-phase5-design-demo.md](../superpowers/plans/2026-12-29-phase5-design-demo.md). Tables and figures: `docs/figures/phase5/`.

**Headline.** At cruise lift, `transfer` puts 1.5 % of airfoil pairs in the wrong drag order, against 8.3 % for both XFOIL and NeuralFoil. The gain is clear, but XFOIL's mistakes are between nearly tied airfoils, so they cost little drag. At higher lift there is no clear difference.

## 1. The test

The spec asked for an optimized airfoil checked in new RANS runs. You chose not to run more RANS, so this uses the existing results. Only 7 of the 20 random test airfoils meet the spec's limits (t/c, Cm, stall margin), too few to pick one winner, so every pair of airfoils at similar Re (within 25 %) is compared instead, without those limits.

J is the mean Cd in counts (1e-4) at three Cl values: 0.4, 0.6, 0.8 (cruise) or 0.8, 1.0, 1.2 (higher lift). A pair is wrong when the model gives the lower J to the airfoil with more drag in RANS. `transfer` is the Phase 4 model at 100 training airfoils: ten seeds, scored one by one, then averaged.

The rules and code were committed before XFOIL and `transfer` were scored (`e8337ee`). NeuralFoil had been looked at earlier, while checking what the data allowed. These test airfoils were already used in Phase 4, so this is a new analysis of a used test set, not a fresh test.

## 2. Results

| | Cruise | | | Higher lift | | |
|---|---|---|---|---|---|---|
| | XFOIL | NeuralFoil | `transfer` | XFOIL | NeuralFoil | `transfer` |
| Pairs ranked wrongly, % | 8.3 | 8.3 | **1.5** | 13.7 | 13.7 | 7.4 |
| 95 % interval | 1.8-17.3 | 1.9-17.2 | 0-5.2 | 2.3-28.4 | 2.4-30.2 | 0-20.0 |
| Wrong among pairs under 5 counts apart, % | 20.8 | 20.8 | 4.4 | 42.1 | 47.4 | 36.8 |
| Drag given up per pair, counts | 0.13 | 0.16 | 0.00 | 0.93 | 0.64 | 0.11 |
| Mean / median error in J, counts | 3.6 / 2.7 | 3.0 / 2.5 | 0.6 / 0.3 | 14.5 / 5.4 | 11.2 / 6.7 | 3.2 / 0.9 |

Cruise: 144 pairs from 38 polars of 20 airfoils. Higher lift: 95 pairs from 31 polars of 18 airfoils.

`transfer` minus the reference, percentage points of wrong pairs (95 %, resampling airfoils):

| | Cruise | Higher lift |
|---|---|---|
| Against XFOIL | -6.9 (-15.3 to -1.2), clear | -6.3 (-19.3 to +3.0), no clear difference |
| Against NeuralFoil | -6.9 (-15.7 to -1.3), clear | -6.3 (-17.3 to +2.0), no clear difference |

![Pairs ranked wrongly](../figures/phase5/wrong_pairs.png)
![Design drag](../figures/phase5/design_drag.png)

## 3. How to read it

- **Cruise.** The order improves, but a wrong XFOIL pair costs about 1.5 counts on average, roughly 1.5 % of Cd. For attached cruise design, XFOIL is nearly good enough to choose between airfoils.
- **Higher lift.** `transfer` predicts the drag level much better, but its ranking gain does not stand out with 18 airfoils. I had expected the clearer gain here, and that was wrong.

## 4. A rule that helped `transfer`

A polar was dropped for every model when any model, or any one `transfer` seed, gave no J there. In higher lift that removed both polars of airfoil 8130, where `transfer` overpredicts drag by about 30 counts. After scoring, I compared each seed on every polar it could answer:

| Higher lift | `transfer` wrong, % | Reference wrong, % | `transfer` drag given up, counts | Reference, counts |
|---|---|---|---|---|
| Against XFOIL | 10.1 | 13.2 | 0.54 | 0.92 |
| Against NeuralFoil | 9.8 | 14.8 | 0.52 | 0.88 |

The higher-lift advantage shrinks, which supports "no clear difference". Cruise is unchanged (1.5 % against 8.1-8.3 %).

## 5. Limits

- Optimizing new shapes with the model was not checked in RANS. The project makes no claim about optimized airfoils.
- 20 airfoils is a small set, and pairs share airfoils, hence the wide intervals.
- "Correct" means agreement with this project's fully turbulent L3 RANS, not with experiment.
- The airfoils are random shapes, not good designs.

## 6. Sign-off

Dohyun approved this claim on 2026-12-29:

> On 20 unseen airfoils at cruise lift, the RANS-corrected model misordered 1.5 % of airfoil pairs by drag, against 8.3 % for XFOIL. At higher lift the difference was not clear.
