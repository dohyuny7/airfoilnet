# Phase 5: Design Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** Draft for Dohyun's review, 2026-12-29. No RANS run starts before approval.

**Goal:** Find out in fresh RANS whether optimizing with the RANS-corrected model (`transfer`) gives a lower-drag airfoil than optimizing with XFOIL alone.

**Architecture:** One optimizer, one set of constraints, two drag models. The XFOIL arm uses the XFOIL surrogate and re-ranks its finalists with real XFOIL. The multi-fidelity (MF) arm uses `transfer` with the frozen Phase 4 settings. Four distinct candidates per arm go to SU2 at L3, and each arm's top pick is repeated at L4.

**Tech Stack:** Existing repo code, PyTorch on the PC (optimization), SU2 8.6.0 on the Mac (RANS).

**Spec:** `docs/superpowers/specs/2026-12-02-multifidelity-airfoil-design.md` section 7.7. Evidence: `docs/reviews/phase4.md`.

## Global Constraints

- 1 count = 1e-4 in Cd. J = mean Cd over the target Cl values, equal weights (the spec says "weighted" without giving weights).
- Problem A, cruise (spec 7.7): Cl 0.4, 0.6, 0.8. Problem B, higher lift (optional addition): Cl 0.8, 1.0, 1.2.
- Re 3e6, M 0.15, fully turbulent SA, t/c >= 12 % and <= 18 %, Cm (quarter chord, nose-up positive) >= -0.1 at every target Cl.
- Model settings stay frozen (`configs/phase4_frozen.json`). No retuning, no recalibration, no new training data.
- RANS on the Mac: 1 rank x 9 jobs, cold start, residual stop, 10,000-iteration cap, "flat" label rule.
- Selection and scoring code is committed, with the chosen candidates, before the first RANS run.
- No Claude credit lines in commits (Dohyun's preference).

## Guardrails (the same in both arms)

| Guardrail | Rule |
|---|---|
| Shape space | Inside the CST `BOUNDS`, `is_valid` true, t/c 12-18 % |
| Distance to training data | RMS CST distance to the nearest of the 100 RANS training airfoils <= 0.66, in half-widths of `BOUNDS`. This is the 95th percentile for the 20 random test airfoils, so candidates stay where Phase 4 measured the error |
| Stall margin | Alpha at the highest target Cl at least 4 deg below the arm's own predicted Cl_max angle (Phase 4's definition of attached flow) |
| Uncertainty | Minimize J + 1.0 x s_J, with s_J the spread of J across ensemble members. The calibrated bands are not used: Phase 4 found them too wide |
| Winner's luck | Four candidates per arm in RANS; differences under 2 counts are called a tie |

## Scoring rules, fixed in advance

1. **Primary result:** G = J(XFOIL top pick) - J(MF top pick) in L3 RANS. "Top pick" is each arm's own ranking before RANS, never the best one found in RANS.
2. **MF wins** if G >= 2 counts at both L3 and L4, **loses** if G <= -2 at both. Anything else is a tie or mesh-dependent, and is reported that way.
3. **Secondary:** median J of the four candidates per arm; predicted minus RANS J for every candidate; distance from the NACA 4412 reference.
4. A candidate with RANS Cm < -0.105 at any target Cl is reported as breaking the constraint. Its J is shown but cannot win.
5. An unusable RANS point is retried once at alpha + 0.25 deg. If that fails, the candidate is reported as unscored and not replaced.

## RANS runs

Each candidate: five alphas where its arm predicts Cl from 0.1 below the lowest target to 0.1 above the highest, evenly spaced, plus one at 4 deg above the highest target's alpha to check the stall margin. J comes from a cubic through the first five. One cases-table row per point keeps all nine slots busy.

| Runs | Problem A only | A and B |
|---|---|---|
| L3: 4 candidates x 2 arms x 6 points | 48 | 96 |
| L4: top pick of each arm, 5 points | 10 | 20 |
| L4: NACA 4412 | 5 | 8 |
| **Total** | **63** | **124** |
| Expected time on the Mac | about 6 h | about 12 h |
| If every run hits the cap | about 12 h | about 23 h |

L3 basis: 155 Phase 3 points at Re 2-4.5 M, Cl 0.2-1.0, alpha < 9 averaged 32 min; I used 44 min for problem B and 56-65 min for the stall-margin points. L4 basis: 53-73 min per NACA 0012 case in Phase 2. NACA 4412 at Re 3e6 already has an L3 sweep from Phase 2, so it needs no new L3 runs if its solver settings match (Task 4 checks).

## Expected outcome (stand-in trial, not a result)

I tested the setup with NeuralFoil in place of XFOIL and a simple Gaussian-process correction, fitted to the 100 training airfoils, in place of `transfer`. No project model was used.

| J in counts, scored by the stand-in corrected model | Problem A | Problem B |
|---|---|---|
| NACA 4412 | 103.7 | 120.5 |
| Optimum of the uncorrected model | 95.6 | 110.8-111.3 |
| Optimum of the corrected model | 92.5-92.7 | 99.4 |
| Gap | about 3 | about 11-12 |

- The gap is optimistic, because the corrected model scores its own optimum.
- In problem A it is close to the 2-count tie limit. A tie is a realistic outcome.
- NeuralFoil's drag scatter against our training RANS is about 2-2.5 counts at Cl 0.2-0.6, 5 at Cl 0.6-0.8 and 37-49 at Cl 0.8-1.2. RANS data therefore has more to add in problem B, but `transfer` is also less accurate there.
- Two optimizer lessons are built in. Gradient search from random shapes stalled about 6 counts above the best design, while differential evolution reached it from two seeds. An early version also exploited interpolation past stall and returned negative drag.

## Review Focus

1. A polar that peaks below the target Cl -> infeasible, never interpolated past the peak (Task 2 test).
2. Optimizer seeds disagree -> the run fails unless all five end within 0.3 counts (Task 3 test).
3. The refitted `transfer` differs from the one scored in Phase 4 -> stop before optimizing (Task 1 test).
4. Real XFOIL does not converge on a finalist -> it is dropped and the next one is used (Task 3 test).
5. RANS Cl misses a target because the predicted Cl was off -> one added alpha, never extrapolation (Task 4 test).

### Task 1: Rebuild and save the Phase 4 model (PC)

No script saves the fitted `transfer` weights, so they must be refitted with the same data, settings and seeds. That is a rebuild, not a retune.

**Files:** Modify `airfoilnet/mf/models.py`; create `scripts/save_transfer.py`; test `tests/mf/test_models.py`

**Produces:** `TransferNet.save(path)`, `TransferNet.load(path, lf, device)`; `data/raw/mf/transfer_n100_s{0..9}.pt`

- [ ] Test: `predict` after `save`/`load` equals the original to 1e-6. See it fail, implement, see it pass.
- [ ] Re-sync the PC worktree `~/airfoilnet-mf` to the remote branch first (its history is stale), keeping `data/raw`.
- [ ] Refit seeds 0-9 on the 100 pool airfoils. Gate: median |dCd| against the saved Phase 4 test predictions <= 0.2 counts per seed. Compare predictions only; do not rescore against RANS.
- [ ] Commit `feat: save and reload the frozen transfer model`

The MF arm pools the ten fits (150 members). By the triangle inequality the pooled mean error cannot exceed the 10-seed average reported in Phase 4.

### Task 2: Objective and constraints

**Files:** Create `airfoilnet/design/__init__.py`, `airfoilnet/design/problem.py`; test `tests/design/test_problem.py`

**Produces:** `Problem(cl_targets, re=3e6, tc_min=0.12, tc_max=0.18, cm_min=-0.1, stall_margin=4.0, max_dist=0.66, k_std=1.0)`; `evaluate(problem, members_fn, designs) -> DataFrame` with `j, s_j, cm_min, alpha_lo, alpha_hi, alpha_stall, tc, dist, violation`. `members_fn(df) -> (members, n, 3)`; Cl, ln Cd, Cm.

Method: alpha grid -4 to 18 deg in 1 deg steps, cut at the first Cl peak, monotone (PCHIP) interpolation of Cd, Cm and alpha against Cl, per member. `violation` is the sum of constraint excesses, each scaled by its limit; infinite when a target is not bracketed.

- [ ] Tests on an analytic polar (Cl = 0.11(alpha + 2), Cd = 0.008 + 0.004(Cl - 0.5)^2): J within 0.05 counts of the exact value; peak at Cl 0.7 gives `violation == inf`; t/c 0.119, Cm -0.101 and a 3.9 deg margin each give `violation > 0`; identical members give `s_j == 0`.
- [ ] Implement, pass, commit `feat: design objective with stall, distance and uncertainty limits`

### Task 3: Optimizer, candidate choice, frozen selection (PC)

**Files:** Create `airfoilnet/design/optimize.py`, `scripts/run_design.py`, `configs/phase5_candidates.json` (output); test `tests/design/test_optimize.py`

**Produces:** `optimize(problem, members_fn, seed, pop=64, gens=1000) -> archive DataFrame`; `pick(archive, n=4, slack=1.5, min_dist=0.2) -> DataFrame`

- Differential evolution, feasible designs always beat infeasible ones. Five seeds per arm and problem.
- `pick`: the best design first, then designs within 1.5 counts of it, each at least 0.2 (RMS half-widths) from those already chosen, best first. If fewer than four qualify, fewer are run.
- XFOIL arm: choose 12 with `pick`, run real tripped XFOIL (`run_polar`), drop unconverged or suspect ones, rank by real XFOIL J, keep four.
- Also run k_std = 0 and report how the optimum moves. Model-only, no RANS.

- [ ] Tests: `optimize` finds the known optimum of a quadratic toy objective from five seeds within 0.3 counts; `pick` respects both limits; a finalist with failed XFOIL is replaced by the next.
- [ ] Run both arms. Commit code and `configs/phase5_candidates.json` together: `config: freeze Phase 5 candidates before RANS`

### Task 4: RANS verification (Mac, after approval)

**Files:** Create `scripts/make_design_cases.py`, `airfoilnet/design/verify.py`; test `tests/design/test_verify.py`

**Produces:** cases tables for `scripts/run_hf.py`; `rans_j(points, cl_targets) -> dict` (`j, cm_min, bracketed`)

- [ ] Tests: `rans_j` within 0.5 counts on the analytic polar with alphas shifted by 0.5 deg; `bracketed` is false when a target lies outside the computed Cl range; one row per (airfoil, alpha).
- [ ] Check that the Phase 2 NACA 4412 sweep has the current template and code hashes. If not, add 6 L3 points.
- [ ] Pilot: one candidate, one alpha, L3. Then the L3 set into `data/raw/hf_phase5_L3`, then the L4 set into `data/raw/hf_phase5_L4`. Mac plugged in, lid open.
- [ ] Label with `build_labels`, commit the label tables.

### Task 5: Report and sign-off

**Files:** Create `scripts/design_report.py`, `docs/reviews/phase5.md`, `docs/figures/phase5/`

- [ ] Figures, axes with units: the airfoil shapes; Cd against Cl for both top picks and NACA 4412, RANS points with each model's prediction and band; predicted against RANS J for every candidate; L3 against L4 gap.
- [ ] Review doc states the primary result by the scoring rules above, including a tie or a loss, and the limits: fully turbulent, L3 drag bias, one Reynolds number, few candidates.
- [ ] Dohyun signs off.
