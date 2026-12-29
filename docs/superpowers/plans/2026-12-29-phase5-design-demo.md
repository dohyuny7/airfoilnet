# Phase 5: Airfoil Ranking Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** Revised 2026-12-29. Dohyun does not want new RANS runs, so this replaces the first draft (optimize new shapes, 63-124 new runs).

**Goal:** Measure whether RANS data improves which airfoil a designer would choose, using only the RANS results already computed.

**Architecture:** For each unseen test airfoil, turn saved polars into one design number, J, from RANS and from each model. Compare J errors and pairwise rankings. One module, one script, no training and no solver runs.

**Tech Stack:** Existing repo code, pandas, matplotlib. Runs on the PC, where the saved Phase 4 predictions are.

**Spec:** design doc section 7.7, changed: selection among existing airfoils replaces optimization of new ones.

## Global Constraints

- No new RANS runs, no new training. `transfer`: 100 airfoils, 10 seeds, from `~/airfoilnet-mf/data/raw/mf/report_test_*/points.parquet` ("flat" rule). If a needed prediction is missing there, use the model saved by the interactive demo work; do not refit here.
- J = mean Cd over the target Cl values, equal weights, in counts (1e-4). Cruise: Cl 0.4, 0.6, 0.8. Higher lift: Cl 0.8, 1.0, 1.2.
- Random test airfoils only (20). Each keeps its own two Reynolds numbers.
- All models are read on the same usable RANS alphas and interpolated the same way, up to the first Cl peak.
- No Claude credit lines in commits.

## What the existing data allows

| Check, from RANS labels | Cruise | Higher lift |
|---|---|---|
| Polars covering all three Cl values (of 40) | 39 | 36 |
| Airfoils behind them (of 20) | 20 | 19 |
| Airfoils meeting t/c >= 12 %, Cm >= -0.1 and a 4 deg stall margin at one Re or more | 7 | 4 |
| Airfoil pairs within 25 % in Re | 149 | 132 |

Picking one winner under the spec's limits is too thin: 7 airfoils, at Re from 1.1 to 4.4 M, so Reynolds number affects drag as much as shape does. NeuralFoil, with no RANS data, already picks the RANS-best airfoil in both cases. The ranking test uses all 20 airfoils instead and drops the t/c and Cm limits.

NeuralFoil's scores, already seen while checking the data:

| NeuralFoil against RANS | Cruise | Higher lift |
|---|---|---|
| Mean / median error in J, counts | 3.2 / 2.3 | 11.7 / 5.2 |
| Pairs ranked wrongly | 9 of 149 (6 %) | 19 of 132 (14 %) |
| Wrong among pairs under 5 counts apart | 8 of 53 | 12 of 24 |

So cruise has little room for improvement, and higher lift has more. XFOIL's and `transfer`'s scores have not been computed.

**Update before scoring:** the tested J function cuts each polar at its first Cl drop and refuses alpha gaps over 2 deg around the targets, for RANS and models alike. It covers 40 cruise and 34 higher-lift polars, not 39 and 36, so the NeuralFoil numbers above will shift a little.

## Scoring rules, fixed before scoring XFOIL and `transfer`

1. Main result: share of pairs ranked wrongly, `transfer` against raw XFOIL, for each case. Pairs are two different airfoils within 25 % in Re.
2. Also reported: mean and median |J error|, and drag given up per pair by trusting the model (0 when the order is right).
3. NeuralFoil is shown beside both, because it is the stronger no-RANS reference.
4. Intervals are 95 %, resampling airfoils. If the interval on a difference includes zero, the report says "no clear difference".
5. Seeds: score each of the ten separately, then average, as in Phase 4.
6. A polar where XFOIL gives no J is counted and listed; models are compared on polars where all have one.

## Review Focus

1. A polar peaking below the top target Cl -> no J, never extrapolated (Task 1 test).
2. XFOIL missing an interior point -> J from the remaining points only if the gap is at most 2 deg inside the target range, otherwise none (Task 1 test).
3. The two Re polars of one airfoil -> never paired with each other (Task 1 test).
4. An airfoil drawn twice in a bootstrap resample -> never paired with its copy (Task 1 test).
5. Tied J values -> counted as half wrong (Task 1 test).

### Task 1: Ranking metrics

**Files:** Create `airfoilnet/mf/ranking.py`; test `tests/mf/test_ranking.py`

**Produces:** `design_j(alpha, cl, cd, targets) -> float` (counts, NaN if not covered); `pair_table(polars, models, re_ratio=1.25) -> DataFrame`; `bootstrap_mean(pairs, value, n_boot=2000, seed=0) -> (lo, hi)`

- [ ] Tests for the five Review Focus lines, plus: J within 0.1 counts of the exact value on Cl = 0.11(alpha + 2), Cd = 0.008 + 0.004(Cl - 0.5)^2 at the test alphas; a perfect model gives `wrong_frac == 0`; a reversed one gives 1.
- [ ] Implement, pass, commit `feat: airfoil ranking metrics`, before Task 2 reads any prediction.

### Task 2: Score, plot, review

**Files:** Create `scripts/rank_airfoils.py`, `docs/reviews/phase5.md`, `docs/figures/phase5/`

- [ ] Check: the RANS and NeuralFoil numbers reproduce the tables above to rounding.
- [ ] Figures: model J against RANS J in counts, one panel per case; pairs ranked wrongly with 95 % intervals.
- [ ] Review doc: result by the rules above, including "no clear difference", plus the limits below. Update the README. Dohyun signs off.

## Limits to state in the report

- Optimizing new shapes with the model was not checked in RANS, so the project makes no claim about optimized airfoils.
- 20 airfoils is a small set; pairs share airfoils and are not independent.
- "Correct" means agreement with this project's fully turbulent L3 RANS, not with experiment.
- The pick is from existing random shapes, not good designs.
