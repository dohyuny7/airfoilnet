# Phase 4: Multi-Fidelity Model Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** Approved by Dohyun 2026-12-23, with the label rule below.

**Goal:** Measure how many RANS points each of five model families needs to reach a given error on 24 unseen airfoils.

**Architecture:** New subpackage `airfoilnet/mf/`. An XFOIL surrogate (batched MLP ensemble) is trained once on tripped XFOIL; every RANS-trained model shares one `fit(df, seed)` / `predict(df)` interface and is run over nested, whole-airfoil budgets. Test rows are locked in the loader until the tuned settings are committed.

**Tech Stack:** Python 3.12, PyTorch (CUDA >= 12.8 wheels on the RTX 5070 Ti; the PyPI wheel is fine), NumPy/pandas, aerosandbox + neuralfoil (external baseline only).

**Spec:** `docs/superpowers/specs/2026-12-02-multifidelity-airfoil-design.md` sections 7.1, 7.4, 7.6, 8 (phase 4).

## Global Constraints

- Low fidelity is `lf_tripped` only (Stage 1, fully turbulent; no transition model).
- Splits by airfoil. Test = `split == "test"` rows of the RANS set (20 random + 4 named airfoils).
- Label rule (amends spec 7.1, decided 2026-12-23): a RANS point is usable if it converged, or if over its steadiest 1,000 iterations after the first 2,000 (Dohyun, 2026-12-24; first approved as the last 1,000) Cl stays within +/-0.002 and Cd within +/-1 count; the label of the latter is the window mean. Results under `rule="strict"` (converged only) are reported too.
- Budgets: 4, 7, 14, 29, 57, 100 airfoils x 7 points = 28, 49, 98, 203, 399, 700. Unusable points still count as spent.
- 10 seeds per budget, nested subsets, identical across models.
- The 100 RANS pool airfoils are excluded from XFOIL surrogate training.
- Errors in counts for Cd (1 count = 1e-4), split by regime; never R2 alone.
- Units and axes labelled on every figure; intervals resample airfoils, not points.

## Review Focus

1. A test airfoil reaches a fit -> `load_hf(part="test")` raises `TestLocked` until the settings file is committed and clean (Task 1 test).
2. A `max_iter` case carries its last iterate, not a mean -> the label comes from the history window (Task 1 test).
3. Tiny budgets (4 airfoils, some unusable points) -> every model still fits and returns finite, positive-std output (Task 4 test).
4. A polar whose Cl_max is at the last alpha -> regimes still assigned and the polar is marked unbracketed (Task 2 test).
5. XFOIL missing at a RANS point -> multi-fidelity models still predict, since they use the surrogate (Task 4 test).

### Task 1: Labels, loading, test lock

**Files:** Create `airfoilnet/mf/data.py`, `scripts/hf_labels.py`, `tests/mf/test_data.py`

**Produces:** `window_stats(history) -> dict` (`cl_w, cd_w, cm_w, cl_half, cd_half, n_iter`); `build_labels(hf_dir, work_dirs) -> DataFrame`; `load_hf(path, part, rule="flat", frozen=FROZEN)`; `load_lf(lf_dir, exclude_ids)`; `features(df) -> (n,16)`; `targets(df) -> (n,3)` = Cl, ln Cd, Cm; `draw_airfoils(ids, n, seed)`; `TestLocked`.

- [ ] Write tests, see them fail, implement, see them pass, commit `feat: RANS label rule, dataset loading and test lock`

### Task 2: Metrics and regimes

**Files:** Create `airfoilnet/mf/metrics.py`, `tests/mf/test_metrics.py`

**Produces:** `assign_regimes(df) -> Series` (`attached`: alpha < a_clmax - 4; `near_stall`: within 4 deg up to a_clmax; `post_stall`); `point_errors(df, mean)`; `summarize(err, by)`; `clmax_errors(df, mean)`; `cluster_bootstrap(err, col, n_boot, seed) -> (lo, hi)`; `coverage(y, mean, std, level)`; `budget_ratio(curve, target)`.

- [ ] Same cycle, commit `feat: regime-split error metrics`

### Task 3: Batched networks and the XFOIL surrogate

**Files:** Create `airfoilnet/mf/nets.py`, `airfoilnet/mf/surrogate.py`, `scripts/train_lf.py`, `tests/mf/test_nets.py`

**Produces:** `EnsembleMLP(members, n_in, n_out, width, depth)`; `train_members(...)` with per-member masks and best-epoch restore; `LFSurrogate.fit/predict/save/load`.

- [ ] Same cycle, commit `feat: XFOIL surrogate`. Target on LF test airfoils, alpha <= 10: median |dCd| <= 1 count.

### Task 4: RANS-trained models

**Files:** Create `airfoilnet/mf/models.py`, `airfoilnet/mf/gp.py`, `tests/mf/test_models.py`

**Produces:** `MODELS: dict[str, type]` with keys `hf_nn, hf_gp, delta, transfer, cokriging`; each `Model(lf, device, **hp).fit(df, seed)`, `.predict(df) -> (mean, std)`, both `(n,3)`.

- [ ] Same cycle, commit `feat: RANS-only, delta, transfer and co-kriging models`

### Task 5: Learning-curve runner, tuning, report

**Files:** Create `scripts/run_curves.py`, `scripts/tune.py`, `scripts/mf_report.py`, `configs/phase4_frozen.json` (written by tune), `docs/reviews/phase4.md`

- [ ] `run_curves.py --eval pool` scores on pool airfoils outside the draw (development, partial data); `--eval test` needs the lock open.
- [ ] `tune.py`: equal random-search trials per model, 5-fold CV by airfoil on the full pool. Waits for all 700 pool points.
- [ ] One final test run, figures, review doc, sign-off.
