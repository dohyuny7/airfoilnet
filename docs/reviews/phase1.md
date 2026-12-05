# Phase 1 review: toolchain, CST design space, XFOIL dataset

Date: 2026-12-03. Branch `phase1`, code at `03a9e6b`. Nothing pushed.

Status when this was written: all Phase 1 code is done and reviewed (65 tests passing at `03a9e6b`). The full dataset run was relaunched at 03:40 PST (PID 6096, tripped first, then free) and is still going. Every number below is from the pilot (200 designs), from a task study, or from a single check run made while writing this doc, and is labelled as such. The full-dataset numbers go in the Results section, which is left empty on purpose.

Source of truth for every ruling and finding: `.superpowers/sdd/2026-12-02-phase1-tooling-xfoil/progress.md`. Task reports are in the same folder.

---

## 1. What Phase 1 built

Input: a random seed. Output: two parquet datasets of XFOIL polars over the same 10,000 random airfoils, one tripped (fully-turbulent stand-in) and one free-transition, with per-point convergence and quality flags and airfoil-level train/val/test labels.

```
sample_designs(N, seed)            14 CST coefficients per airfoil, LHS + rejection (validity rules)
        |
cst_coords(upper, lower)           321 Selig-order points, cosine spaced, 0.25% c TE gap
        |
3 Re per design (log-uniform 1e6-6e6, seeded per design id)
        |
run_polar(coords, Re, alphas, mode)   XFOIL 6.99, 280 panels, M 0.15, Ncrit 9, 200 iter
        |   two sweeps, each its own process: 0 -> 18 up, -1 -> -4 down
        |   hang watchdog (10 MB log / 30 s), skip-and-restart (max 3)
        |   suspect flag = trip ineffective OR not smooth in alpha
        |
build_lf_dataset                    9 workers, 200-design shards, atomic writes, resumable
        |
data/raw/lf_{tripped,free}/shard_*.parquet
   columns: design_id, split, c0..c13, re, alpha, cl, cd, cdp, cm, xtr_top, xtr_bot,
            converged, suspect, transition
```

Size per mode: 10,000 designs x 3 Re x 23 alpha = 690,000 points.

Also built: headless XFOIL 6.99 and SU2 8.6.0 (MPI) from source on macOS (`docs/setup.md`), `scripts/check_tools.py`, `scripts/lf_report.py` (figures + summary table), `scripts/run_full_lf.sh` (detached, locked, resumable launcher).

---

## 2. Design decisions

### 2.1 CST parameterization

| | |
|---|---|
| Chose | Kulfan CST, class function N1 = 0.5, N2 = 1.0, Bernstein order 6 (7 upper + 7 lower = 14 coefficients), fixed TE thickness 0.0025 c (split +/-0.00125 c) |
| Why | N1 = 0.5 gives a round leading edge (z ~ sqrt(x) near x = 0); N2 = 1.0 gives a finite TE wedge angle. That is the standard "airfoil" class. Order 6 matches the old project and NeuralFoil-style work: enough to fit the named airfoils to ~1e-3 c, few enough coefficients for a 14-D design space. The 0.0025 c TE gap equals the TE thickness of the standard (open-TE, -0.1015) NACA 4-digit formula, so NACA sections fit without a TE error, and a finite TE gives Phase 2 a blunt base to mesh instead of a zero-thickness cusp. Fixed (not a variable) so it does not add a dimension. |
| Cost | Sharp-TE airfoils (SD7037, and the TMR NACA 0012, which uses the closed-TE formula) are slightly misrepresented at the TE. SD7037 max fit error is 2.1e-3 c. Order is fixed by the spec, so this is accepted, not tuned. |

### 2.2 XFOIL-convention normalization

CST pins the LE at (0, 0) and the TE midpoint at (1, 0). Coordinate files do not always obey that: the SD7037 file's min-x point is (0.00021, 0.00185), which leaves the TE 0.1 deg off-axis, and a cambered NACA 4412 built with the normal-offset thickness formula has its true nose at x < 0 on the upper side, so "min-x point" is not the LE. The least-squares fit then soaks up a rigid-body mismatch as shape error.

| | |
|---|---|
| Chose | Same convention as XFOIL: LE = point farthest from the TE midpoint; translate it to the origin; rotate so the TE midpoint lies on +x; scale chord to 1. One code path for NACA and file airfoils. |
| Why | Removes the rotation/offset error, and the CST shape now has the same chord line and alpha reference XFOIL uses. |
| Cost | None found. One more fix round at the time. |

Max fit error |z_fit - z_true| at the original x stations, in chord units:

| Airfoil | Before (LE = min-x, no rotation) | After (XFOIL convention) |
|---|---|---|
| NACA 0012 | ~1.4e-4 | 1.36e-4 |
| NACA 4412 | 3.48e-3 | 7.23e-4 |
| SD7037 | 3.10e-3 | 2.10e-3 |

SD7037 is still above the plan's 1.5e-3 target. Cause: coarse 61-point source file and the LE region. Test tolerances are set to the measured values rounded up.

### 2.3 Design-space bounds

| | |
|---|---|
| Chose | Per-coefficient [min, max] of the fitted NACA 0012, NACA 4412, SD7037, each side padded by max(50% of range, 0.05). Values are hard-coded ("frozen") in `airfoilnet/geometry/sampling.py`. Sampling is LHS batches of 14-D points with rejection by the validity rules (Section 2.4). Acceptance ~43%. |
| Why | Anchors the space to real airfoils (symmetric, cambered high-lift, low-Re laminar) and pads it so random shapes go beyond them. Frozen because the reviewer found BOUNDS was computed from the named list at import: re-adding S809 would have silently changed the design space and every sample. Verified that the frozen values reproduce the earlier 10,000 designs exactly. |
| Cost | Three anchors is a narrow basis; the space is a padded box, not a model of "all airfoils". LHS stratification is broken by rejection, so the sample is space-filling but not stratified. |

S809 deferred to Phase 2: UIUC was refusing connections on 2026-12-02 and the AeroSandbox wheel (where SD7037 came from) does not bundle S809. S809 is also 21% thick, outside the 8-18% t/c rule, so it should not shape the bounds anyway. It is a validation case (Delft data), not a design-space anchor.

### 2.4 Validity rules

A sample is kept only if:
- max t/c in [0.08, 0.18]
- upper surface strictly above lower at all interior stations (no crossover)
- at most 2 sign changes of z'' per surface on x in [0.05, 0.95] (200 cosine points), ignoring |z''| < 0.05

Why: keeps shapes physically plausible and meshable, and inside the range where 2D RANS without transition modelling is credible. Cost: the curvature threshold (0.05) was sanity-checked, not tuned; most rejections come from t/c and crossover. Pilot t/c spans 0.080-0.180, median 0.122.

### 2.5 Splits by airfoil, via hash

| | |
|---|---|
| Chose | Label = splitmix64 hash of (design_id, seed), thresholded at 0.8 / 0.9 -> train / val / test. All Re and alpha of one airfoil share its label. |
| Why | Spec anti-goal: never split by point, or the model sees the test airfoil at a neighbouring alpha. The first version used a seeded permutation of the id list, so a design's label depended on which other ids were present. The pilot (200 designs) and the full run (10,000), or any subset, would label the same airfoil differently: an airfoil could be "train" in one dataset and "test" in another. That is leakage across datasets. The hash makes the label a function of (id, seed) only; a test checks stability across subsets and shuffles. |
| Cost | Proportions are approximate (pilot: 160 / 24 / 16 train / test / val). Float or negative ids are cast to uint64 silently (deferred minor). |

### 2.6 Mach 0.15

Same as the NASA TMR NACA 0012 case and Ladson's data, and the same in XFOIL and SU2, so the XFOIL-to-RANS gap is not confounded by a Mach difference. Compressibility at M 0.15 is about 1% on lift slope (Prandtl-Glauert factor 1.011). Cost: a single Mach; nothing about compressibility is learned.

### 2.7 Reynolds range

1e6 to 6e6, log-uniform, 3 random values per design (seeded by design id, so reproducible and resume-safe). Why: fully turbulent RANS is credible here and the validation data sit here (TMR 6e6, Ladson 3e6/6e6). Log-uniform gives each decade equal weight. Cost: excludes small-UAV Reynolds numbers (1e5 to 5e5), where laminar separation bubbles dominate. Because Re is random per design, fixed-Re comparisons (named airfoils at 3e6) need separate XFOIL runs; `lf_report.py` does that.

### 2.8 Alpha grid and sweep order

-4 to 18 deg in 1 deg steps (23 points). Run as two sweeps in separate XFOIL processes: 0 -> 18 upward, -1 -> -4 downward. Each point starts from the converged boundary layer of its neighbour, and stall is approached from the attached side, the way a quasi-static tunnel sweep does it. XFOIL near stall has hysteresis (the solution depends on the previous state), so sweep order matters. A separate process per sweep gives each a clean BL state without relying on `INIT`.

Cost: 1 deg resolution on Clmax; no downward-from-stall branch, so hysteresis is not captured; points past stall are XFOIL's guess and are flagged, not modelled (spec non-goal). The smoothness check (Section 4) needs 1 deg spacing and at least 2 neighbours on each side.

Other fixed XFOIL settings: 280 panels (`PPAR N 280`; the default 160 blew up to NaN at alpha 6 on tripped NACA 0012 and poisoned the rest of the sweep), Ncrit 9, 200 iterations max.

---

## 3. The trip story

Stage 1 of the project compares XFOIL to fully-turbulent SA RANS. XFOIL has no "fully turbulent" switch, so the stand-in is a forced trip near the leading edge (`XTR top bot`). In STAR-CCM+ terms: SA RANS is turbulent from the stagnation point; we are trying to make XFOIL's boundary layer do the same by forcing transition as early as it will accept.

### 3.1 First version: 0.01 / 0.01 (both sides)

NACA 0012, Re 6e6, M 0.15 (re-run while writing this doc):

| alpha | Cl | Cd | xtr_bot |
|---|---|---|---|
| 5 | 0.576 | 0.00901 | 0.010 |
| 6 | 0.690 | 0.00939 | 0.010 |
| 7 | 0.787 | **0.00790** | **0.954** |
| 8 | 0.894 | 0.00852 | 0.984 |

Drag drops 15 counts between 6 and 7 deg, and the lower surface goes laminar to ~95% chord. Cause: at positive alpha the stagnation point moves back along the lower (pressure) surface. Once it is aft of x/c = 0.01, the lower-surface trip sits upstream of where the lower boundary layer starts, so the trip does nothing. The pressure side has a favourable gradient, so the BL stays laminar almost to the TE, and laminar skin friction is much lower. The point converged; it is a correct XFOIL answer to the wrong question. For a fully-turbulent dataset it is wrong data.

### 3.2 Second version: 0.01 suction / 0.05 pressure

Fixed the dip (same case: Cd 0.00939, 0.00985, 0.01040 at 6, 7, 8 deg). Trip sides are chosen per sweep: upward sweep (alpha >= 0) is `XTR 0.01 0.05`, downward sweep is `XTR 0.05 0.01`.

The final reviewer then found the same failure further up: at alpha >= 13 the stagnation point moves aft of 0.05 and xtr_bot goes back to 1.0. The `suspect` flag caught these points (Section 4), so the data were not silently wrong, but most near-stall tripped points became unusable. Usable share at alpha >= 13 was 48%. Near stall is the regime the whole project is about, so the run was stopped at ~03:45 (one shard done) to fix it before investing hours of CPU.

### 3.3 Study and choice: 0.01 / 0.10

30 pilot designs (one Re each), alpha -4 to 18, pressure-side trip in {0.05, 0.10, 0.15, 0.20}. "Ineffective" = converged point with xtr more than 0.005 aft of the trip on the trip side. Delta Cd is versus the 0.05 trip.

| Metric | 0.05 | 0.10 | 0.15 | 0.20 |
|---|---|---|---|---|
| Ineffective %, alpha <= 12 | 0.0 | 0.0 | 0.0 | 0.0 |
| Ineffective %, 13-15 | 11.7 | 0.0 | 0.0 | 0.0 |
| Ineffective %, 16-18 | 63.5 | 0.0 | 0.0 | 0.0 |
| Converged %, alpha <= 12 | 98.8 | 99.0 | 97.8 | 99.0 |
| Converged %, 13-15 | 85.6 | 91.1 | 93.3 | 93.3 |
| Converged %, 16-18 | 70.0 | 87.8 | 84.4 | 84.4 |
| Median abs dCd, alpha <= 12 (counts) | - | 0.6 | 1.6 | 2.5 |
| p95 abs dCd, alpha <= 12 (counts) | - | 1.9 | 4.0 | 6.2 |
| Usable %, alpha >= 13 | 48.3 | 86.7 | 85.6 | 85.6 |
| Usable %, alpha <= 12 | 98.8 | 98.8 | 96.5 | 98.4 |

Usable share by alpha 13..18: 0.05 gives 83/73/57/33/27/17%; 0.10 gives 90/83/87/90/87/83%.

Chosen: 0.10, the smallest value with zero ineffective trips through 16 deg and a sub-count drag shift at alpha <= 12. Larger values move more of the pressure side laminar for no gain at high alpha. NACA 0012 check at 16 deg: Cd 0.01992 with 0.05 (trip ineffective, xtr_bot 1.0) vs 0.02103 with 0.10 (trip holds). That 11-count difference is what the old setting was getting wrong near stall.

### 3.4 What is still not right

1. **Trip side is chosen by the sign of alpha.** At alpha = 0 (upward sweep) the top is tripped at 0.01 and the bottom at 0.10; at alpha = -1 they swap. A symmetric airfoil therefore gets slightly asymmetric answers around 0: NACA 0012 at alpha 0 gives Cl = -0.0018 with the 0.10 trip. Expect a small kink at alpha = 0 in Cl, Cd, Cm.
2. **Pressure side is laminar from the stagnation point to 0.10 c.** That lowers Cd relative to a fully-turbulent wall. Single check run, NACA 0012 Re 6e6 alpha 0: Cd 0.00787 (0.10 trip) vs 0.00806 (0.05 trip) vs 0.00809 (TMR SA reference). About -2 counts at zero lift. Over alpha <= 12 the median shift vs 0.05 is 0.6 counts.
3. **Ladson's tripped NACA 0012 data used grit at 0.05 c on both sides.** Our pressure side is at 0.10. Phase 2 validation against Ladson must either re-run XFOIL with Ladson's trip or quote the difference.
4. **Bias vs SA RANS is systematic, not noise.** XFOIL tripped is not SA. Some of the "XFOIL to RANS" gap the Phase 4 model learns is this trip modelling choice, not just XFOIL's integral-BL physics. It is smooth and consistent across the dataset, which is the property a Delta-model needs, but it should be named in the write-up.

---

## 4. XFOIL failures and how they are handled

### 4.1 Hangs

Some points make XFOIL's transition-check Newton loop (TRCHEK2) fail and spin forever, printing warning lines at ~23 MB/s while burning 100% of a core. It is not a crash and not a timeout of a slow case; it never returns. Tripped mode hangs far more than free.

**10 s timeout era** (Task 5, pilot): `subprocess` timeout 10 s, then parse whatever polar rows were written, skip the hung alpha, restart the rest of the sweep.
- Serial probe, 30 tripped polars: 95 XFOIL launches, 28 timeouts, 17/30 polars hit at least one.
- ~73% of tripped CPU time was spent waiting out timeouts.
- 12.6 s per tripped polar (in-worker), full tripped run projected at 11.9 h.
- Normal (non-hung) runs took up to 9.3 s under 8-way load, so a 10 s limit was also cutting off some legitimate slow sweeps.

**Watchdog** (Task 5b): poll the child every 0.05 s and kill it when its stdout log passes 10 MB, or after a 30 s backstop.
- Measured on 40 designs x 2 modes: normal runs never exceeded 0.9 MB of output (10 MB is 11x margin). A log-flooding hang reaches 10 MB in ~0.45 s.
- 30 s backstop is ~3x the slowest normal run seen, and only catches "slow spin" hangs that do not flood the log (3 of 160 processes).
- Hung output is parsed the same way, so the skip/restart logic did not change.

| 50 designs x 3 Re, tripped (0.05 trip), 9 workers | s/polar (in-worker) | converged | suspect of converged |
|---|---|---|---|
| Before (10 s timeout) | 12.6 | 92.6% | 7.2% |
| After (watchdog) | 4.0 | 92.5% | 7.2% |

Projected full tripped run: ~3.7 h instead of ~12 h. The tripped dataset was regenerated from scratch with the watchdog so every shard uses the same setting; the 10 s shards are kept in `data/raw/lf_tripped_t10` for comparison only.

STAR-CCM+ analogy: the 10 s timeout was a "maximum physical time" stopping criterion alone; the watchdog adds a criterion on a symptom (log growth) that only a diverged run shows.

### 4.2 Restarts

Each sweep gets a fresh XFOIL process. On a hang: keep the rows written so far, skip the alpha after the last converged one (the one that hung), and rerun the rest of that sweep in a new process. On an ordinary non-convergence: rerun the later unconverged points from a clean start, because they may have started from a bad BL state. Max 3 restarts per polar, shared by both sweeps. Polars that use them up stay partly NaN.

### 4.3 Why converged-but-wrong points exist

XFOIL's "converged" means the viscous-inviscid Newton residual fell below tolerance. It says nothing about whether the answer is on the right branch:
- the 0.01 trip dip in Section 3.1 converged;
- an XFOIL script cannot branch on convergence, so after a failed point the same process carries on from whatever BL state it was left in (accepted deviation, ruling R1); later points can converge onto a different solution;
- near stall, XFOIL's integral BL can converge to a separated or attached branch depending on history.

Same lesson as in STAR: residuals dropping is not convergence; you also watch the monitors (Cl, Cd) and check they make sense against their neighbours.

### 4.4 The `suspect` flag

`suspect` = (a) OR (b). Suspect rows keep their coefficients; they are excluded from training by default.

- (a) **Trip ineffective** (tripped mode only): xtr_top or xtr_bot more than 0.005 aft of its trip location. Recoverable after the fact from the `xtr_top`, `xtr_bot`, `alpha` columns.
- (b) **Not smooth in alpha** (both modes): for each converged point, fit a quadratic in alpha through its converged neighbours within +/-2 deg (leave the point out; needs at least 2 on each side) and compare. Flag if |residual| > 0.04 in Cl, 0.01 in Cm, or max(4 counts, 10%) in Cd. Calibrated on clean polars (NACA 0012/4412, SD7037, both modes, Re 1e6/6e6, alpha <= 12): largest clean residuals were 0.016 Cl, 0.0034 Cm, 5.2% Cd, so thresholds are 2-3x above clean. A 20% single-point Cd glitch is flagged in the tests. Recoverable by re-running `flag_unsmooth` on the polar.

The two reasons are merged into one boolean. That was a mistake in hindsight (see 4.6), but nothing is lost.

What the smoothness check catches: single-point glitches, branch switches, stall-onset kinks. What it misses: the edges (alpha -4, -3, 17, 18 never have 2 neighbours on both sides), points whose neighbours did not converge, and errors that are smooth (a whole polar offset by a consistent bias, like the trip bias in 3.4).

### 4.5 Free-mode finding: most flags are real transition jumps

Pilot, free mode: suspect rate has a bump of 8-24% at alpha -2 to 5 (peak ~23% at 3 deg), ~1% at 8-12, ~11% at 15-16.

Looking at flagged free polars with Cl, Cd, Cm and xtr plotted together (pilot designs 59, 107): the flags at 2-4 deg coincide with xtr_top jumping from ~0.55 to ~0.1 within one degree. Cl looks smooth, Cd and Cm show a kink. That is the upper-surface transition point running forward toward the nose as the suction peak builds: physics that XFOIL's e^N model produces as a near-step, which the quadratic check reads as "unsmooth". The flags at 15-16 deg sit on the stall-onset kink in Cm and Cd. A few (design 169, alpha 4) are small kinks of unclear origin.

So in free mode the smoothness flag mostly marks real, sharp physics, not solver errors.

### 4.6 Recommendation for Phase 4

- Do not blanket-exclude free-mode suspect points. That would cut the transition-jump region (the part that rewards laminar designs in the design demo) out of the training set.
- Split `suspect` into two columns, `trip_ineffective` and `unsmooth`, at load time (both recoverable from existing columns, no re-run needed).
- In free mode, treat `unsmooth` together with an xtr jump as physics, `unsmooth` without one as a candidate error. Decide after looking at more examples.

---

## 5. Process and engineering

| Item | What it does | Why it was needed |
|---|---|---|
| Resumable shards | 200 designs per parquet shard; written to `.tmp` then `os.replace` (atomic); finished shards skipped on rerun | A multi-hour run on a laptop will be interrupted. A kill mid-write cannot leave a half shard that looks complete. |
| `meta.json` guard | Seed, shard size, mode, Re count, alpha list, n_designs saved on first run; resume with different values raises | Resuming with changed parameters would mix two datasets under one directory. STAR analogy: continuing a run after changing the physics continuum. |
| `designs.npy` | Written atomically, length checked against `--n-designs`; free run copies the tripped run's file | Both modes use identical airfoils, so free-minus-tripped differences are per airfoil. |
| Fail-fast on missing XFOIL | `xfoil_path()` before anything is written; OSErrors counted per polar; shard refused if > 50% errored | Before this, a missing binary was recorded as "did not converge" and shards were written as complete. Silent garbage. |
| Clean SIGTERM shutdown | Parent turns SIGTERM into SystemExit -> `pool.terminate()`; workers turn SIGTERM into SystemExit so `run_polar`'s `finally` kills its XFOIL child; launcher traps TERM and forwards it to python | Found at 03:10 when the 10 s run was stopped: killing the parent left spawn workers and spinning XFOILs orphaned. Tested by sending SIGTERM to a live CLI run. |
| Launcher lock | `mkdir data/raw/full_lf.lock` (atomic), removed on exit | Two launches would write the same shards. Earlier versions also had a `cp -n` bug that broke resume. |
| macOS spawn bug | `scripts/build_lf_dataset.py` now runs inside `main()` behind `if __name__ == "__main__"` | macOS starts multiprocessing workers with spawn, which re-imports the main script in every worker. Without the guard each worker re-executes the CLI. The unit tests used `workers=1`, which skips the pool, so they passed. The Task 6 reviewer found it by running the actual CLI with several workers. On Linux (fork) it would not show at all. A subprocess test with 2 workers now covers it. |

---

## 6. Results (full dataset)

From `python scripts/lf_report.py data/raw/lf_tripped data/raw/lf_free docs/figures/phase1`, run 2026-12-05 on the finished data (50/50 shards per mode, 0 errored polars in any shard).

Code `03a9e6b`, 10,000 designs, 3 Re per design, alpha -4..18 (23), 690,000 points per mode.

| Metric | Tripped (0.01 / 0.10) | Free (Ncrit 9) |
|---|---|---|
| Points | 690,000 | 690,000 |
| Converged % | 96.6 | 94.2 |
| Converged %, alpha <= 12 | 98.8 | 95.6 |
| Suspect % of converged | 1.8 | 7.1 |
| Usable % (converged and not suspect, of all) | 94.9 (~655k points) | 87.5 (~604k points) |
| s/polar (in-worker) | 4.1 | 5.7 |
| Wall time | 4 h 04 min (one session, 9 workers) | 5 h 33 min (two sessions, paused once for you; 9 workers) |
| Designs per split (train / val / test) | 8,012 / 982 / 1,006 | 8,012 / 982 / 1,006 |

Named-airfoil Cl-alpha slope, 0..6 deg, Re 3e6 (per deg; thin-airfoil 2 pi with Prandtl-Glauert at M 0.15 gives ~0.111):

| Airfoil | Tripped | Free |
|---|---|---|
| NACA 0012 | 0.114 | 0.111 |
| NACA 4412 | 0.110 | 0.111 |
| SD7037 | 0.111 | 0.110 |

Figures (`docs/figures/phase1/`):

- `convergence_vs_alpha.png`: Tripped converges ~100% up to 5 deg; past that, convergence falls with alpha and falls fastest at low Re (77% at 18 deg for Re 1-1.8M, 91% for 3.3-6M). Free sits at ~95-96% even in the attached range (laminar bubbles are XFOIL's hard case) and joins the same stall-driven drop above 9 deg.
- `suspect_vs_alpha.png`: Tripped: ~0% below 6 deg, a 9% peak at 15 deg (stall onset), versus 25% at 15 deg in the 0.05-trip pilot, so the trip fix held across the full design space. Free: an 18% peak at 3 deg (transition jumps at the edge of the laminar bucket) plus the same stall hump. The zeros at -4, -3, 17 and 18 deg are by construction: the smoothness check needs two converged neighbours on each side (limitation 8).
- `thickness_hist.png`: Fills 0.08-0.18, peaked near 0.12, no pile-up at either bound; thin and thick ends are sparser (~25-150 designs per 0.0025 bin), so expect larger model error there.
- `named_polars.png`: Slopes 0.110-0.114/deg against the 0.111 estimate. Clmax ~1.6 (NACA 0012, ~17 deg), ~1.8 (NACA 4412), ~1.65 (SD7037) at Re 3M, all plausible. Free polars show the laminar drag bucket (Cd ~50-60 counts vs ~90 tripped) and short gaps where single points failed.
- `cd_free_minus_tripped.png`: Free drag is 15-40 counts below tripped in the attached range, as expected from laminar runs, and the gap shrinks toward 0 near stall for most designs; one design (5111) diverges to -100 counts at 17 deg, where both solutions are post-stall XFOIL estimates.
- `free_suspect_examples.png`: Every flagged point sits where xtr_top or xtr_bot steps (0.5 -> 0.1 within 1 deg), i.e. real transition movement, not a numerical fault. Design 8522 also shows the blind spot: its Cl drop from 1.68 to 1.03 at 18 deg is not flagged because 18 deg is an end point.

For reference only, **pilot** numbers (200 designs, 13,800 points per mode; the tripped pilot used the old 0.05 pressure trip and both used the 10 s timeout, so they are not comparable to the full run):

| Pilot | Tripped (0.05, old) | Free |
|---|---|---|
| Converged % | 92.6 | 93.9 |
| Converged %, alpha <= 12 | 98.9 | 95.3 |
| Suspect % of converged | 7.2 | 7.2 |
| Usable % | 86.0 | 87.1 |
| s/polar (in-worker) | 12.6 | 4.7 |
| Wall time | 853 s | 324 s |
| Cl-alpha slope NACA 0012 / 4412 / SD7037 | 0.114 / 0.110 / 0.111 | 0.111 / 0.111 / 0.110 |

---

## 7. Known limitations

1. Tripped XFOIL is a stand-in for fully-turbulent SA, with a laminar run up to 0.10 c on the pressure side (Section 3.4). The bias is systematic.
2. Small kink at alpha = 0 from choosing trip sides by the sign of alpha.
3. Re 1e6-6e6 only. Not representative of small UAVs.
4. Design space built from three airfoils and a padded box. Space-filling, not stratified. Curvature threshold untuned.
5. Fixed 0.25% TE gap; sharp-TE airfoils fit with up to 2.1e-3 c error (SD7037).
6. Points after a failed point in the same XFOIL process start from an uncontrolled BL state (ruling R1); the smoothness flag is the only net.
7. Converged-but-wrong points can pass both checks if the error is smooth. No ground truth until RANS.
8. Smoothness check cannot evaluate alpha -4, -3, 17, 18, or points with unconverged neighbours. In free mode it over-flags real transition jumps.
9. `suspect` merges two reasons into one boolean.
10. Post-stall points (roughly 15-18 deg) are XFOIL's integral-BL estimate. Flagged, not modelled.
11. One upward sweep only: no stall hysteresis.
12. The trip study used 30 designs at one Re each, and defined "ineffective" from xtr, not from the actual stagnation point location.
13. A SIGKILL of the parent still orphans workers (cannot be caught).
14. The hang tests depend on one specific hang reproducing (pilot design 9, Re 5.84e6, alpha 6). If XFOIL or seeds change, a new case must be found.
15. SU2 built but `mpirun` not yet exercised on this machine.
16. Deferred minors (from reviews): resume checks `designs.npy` length, not content; `meta.json` written non-atomically; asserts disappear under `python -O`; `is_valid` is a slow row loop; no test for curvature rejection or the t/c span; the silent-spin 30 s backstop has no test; launcher exits 143 on Ctrl-C instead of 130.

---

## 8. For you to check

### 8.1 Rulings made on your behalf (confirm or overrule)

Ordered by how much it costs if wrong.

| # | Ruling | Cost if wrong | Status |
|---|---|---|---|
| 1 | Pressure-side trip 0.10 (Section 3.3), suction 0.01, sides by sign of alpha | Tripped dataset regeneration (~4 h); near-stall data or low-alpha drag biased | **Confirmed by you 2026-12-03** (option A) |
| 2 | Stopped the run at ~03:45 and relaunched from scratch with all final-review fixes, instead of patching later | ~1 h delay (already paid) | Done |
| 3 | Final tripped dataset regenerated from scratch with the watchdog, so all shards share one setting | ~35 min (already paid) | Done |
| 4 | Suspect rows kept in the data, excluded from training; new columns xtr_top, xtr_bot, suspect | Schema change later if wrong | Active |
| 5 | Free-mode smoothness flags stay flags; exclusion decided in Phase 4 after inspection | None now; flag is non-destructive | Active |
| 6 | Normalization = XFOIL convention (LE farthest from TE midpoint, TE midpoint on +x) | One more fix round | Active |
| 7 | NACA 4-digit uses standard normal-offset thickness; SD7037 fit error accepted; CST order stays 6 | SD7037 slightly misrepresented in the named test set | Active |
| 8 | S809 dropped from the named set, deferred to Phase 2 validation | Re-add one file and one entry (bounds are frozen, so no design-space change) | Active |
| 9 | S809/SD7037 coordinates from the AeroSandbox wheel's bundled UIUC copies (you approved) | Swap files when UIUC is back | Active |
| 10 | Accepted the "no INIT after a failed point" deviation (R1): later converged points in the same process are kept | Slight contamination after failed points | Active |
| 11 | Python: existing Homebrew 3.12 venv, no conda | Recreate venv | Active |
| 12 | Timeout 10 s (Task 5), then "keep 10 s, pilot measures" | None: superseded by your call at 03:10 and the watchdog (10 MB / 30 s) | Superseded |
| 13 | Pressure trip 0.05 (Task 5) | None: superseded by 0.10 | Superseded |
| 14 | Task 7 split into 7a (pilot, launch) and 7b (report on full data) | None | Done |
| 15 | Printed Cd counts finding resolved (all Cd axes in counts) | None | Done |
| 16 | Task 1 SU2 version check: any invocation printing "SU2 vX" | None (`--help` prints it) | Done |

Not a formal ruling but chosen without you: N = 10,000 designs per mode and 3 Re per design (Task 7a picked 10,000 as a cap from the time projection; reviewer noted it is hard-coded without justification).

Housekeeping you should decide: `data/raw/lf_tripped_t10` (10 s timeout, 0.05 trip, 8 shards) and `data/raw/lf_tripped_watchdog_trip05` (watchdog, 0.05 trip, 1 shard) are stale and kept only for comparison. Delete or keep?

### 8.2 What to look at in the figures

1. `convergence_vs_alpha`: tripped should be near 99% below 12 deg; the drop above 13 deg should be smaller than the pilot's (pilot used the 0.05 trip).
2. `suspect_vs_alpha`, tripped: the pilot's steep rise above 12 deg (25% at 15, 69% at 18) should mostly be gone. If it is not, the trip fix did not carry over to the full design space.
3. `suspect_vs_alpha`, free: expect the 2-5 deg bump again. Confirm it is transition jumps in `free_suspect_examples` (xtr_top step at the flagged point).
4. `named_polars`: NACA 0012 tripped near alpha 0: check the size of the kink; Cl slope ~0.11/deg; Clmax and stall alpha plausible for each section.
5. `cd_free_minus_tripped`: free Cd should be lower at low alpha (laminar runs) and the gap should shrink toward stall.
6. `thickness_hist`: should fill 0.08-0.18 without piling up at a bound.

### 8.3 Interview questions you should be able to answer

| Question | One-line answer |
|---|---|
| Why CST and not B-splines or PARSEC? | Few smooth coefficients, guaranteed round LE and finite TE by construction, linear least-squares fit, and standard in surrogate work (NeuralFoil). |
| What do N1 = 0.5 and N2 = 1.0 mean? | Class function exponents: sqrt(x) at the nose gives a round LE, (1-x)^1 gives a finite TE angle. |
| Why a fixed TE gap of 0.0025 c? | It is the NACA 4-digit open-TE thickness, so NACA sections fit cleanly, and RANS gets a blunt base to mesh. |
| Why did you need to renormalize coordinates? | CST pins LE at the origin and TE on the x-axis; files that don't obey that turned rigid-body misalignment into fit error (NACA 4412: 3.5e-3 -> 7.2e-4 c). |
| Why split by airfoil? | Neighbouring alphas of one airfoil are almost the same sample; a per-point split leaks the test airfoil into training. |
| Why hash ids instead of shuffling? | A shuffle's labels depend on which ids are present, so the pilot and full datasets disagreed; the hash depends only on (id, seed). |
| Why trip XFOIL at all? | Stage 1 compares to fully-turbulent SA RANS; tripping near the LE is the closest XFOIL gets to that. |
| Why not 0.01 on both sides? | Stagnation moves onto the pressure side with alpha; a trip upstream of it does nothing and the lower BL stays laminar (15-count Cd dip at 7 deg on NACA 0012). |
| Why 0.10 and not 0.05? | 0.05 fails above 13 deg (usable 48%); 0.10 holds through 16 deg (usable 87%) for a median 0.6-count change at low alpha. |
| What does that cost? | Up to ~0.10 c laminar run on the pressure side, about -2 counts Cd vs SA at zero lift on NACA 0012, and a mismatch with Ladson's 0.05 c grit. |
| Why sweep upward from 0 in separate processes? | Warm start from the converged neighbour; approach stall from the attached side like a tunnel sweep; clean BL state for each sweep. |
| What is a converged-but-wrong point? | XFOIL's residual met tolerance but the solution is on the wrong branch or answers the wrong problem (the 0.01 trip dip converged). |
| How do you catch them? | Trip check from xtr, plus a leave-one-out quadratic smoothness check in alpha, thresholds 2-3x above clean polars. |
| Why aren't all suspect points errors? | In free transition, xtr jumps ~0.55 -> 0.1 in one degree; that's real e^N behaviour that looks unsmooth. |
| How did you handle XFOIL hangs? | Watched the log size: hung runs flood stdout at ~23 MB/s, so kill at 10 MB; 30 s backstop; skip the hung alpha and restart. 12.6 -> 4.0 s/polar, convergence unchanged. |
| Why Mach 0.15? | Matches the NASA TMR NACA 0012 case and Ladson data, same in both solvers; ~1% compressibility effect. |
| Why Re 1-6 million? | Fully-turbulent RANS is credible there and the validation data are there; it does exclude small-UAV Re. |
| Cl-alpha slope check? | ~0.11/deg: thin-airfoil 2 pi/rad = 0.1097/deg times Prandtl-Glauert 1.011 at M 0.15. |
| What would you change? | Split the suspect reasons into two columns, choose trip sides by stagnation point rather than alpha sign, and run a downward sweep near stall to see hysteresis. |

---

## 9. Open items for Phase 2

1. **TMR verification geometry:** the TMR NACA 0012 uses the closed-TE formula. Build that geometry directly for verification; do not route it through CST with the 0.25% gap.
2. **Ladson validation:** Ladson tripped at 0.05 c on both sides; our XFOIL pressure trip is 0.10. Decided 2026-12-03: re-run XFOIL with Ladson's 0.05 trip for that comparison only; the dataset keeps 0.10.
3. **Quantify the trip bias** vs SA on NACA 0012 at several alpha once SU2 runs (expect ~-2 counts at alpha 0).
4. **`mpirun` with SU2** has never been run on this machine. First Phase 2 task, together with benchmarking wall time per case.
5. **S809 coordinates** from UIUC when it is reachable; S809 is a validation case only.
6. **Split `suspect`** into `trip_ineffective` and `unsmooth` (derivable, no re-run).
7. **Delete or archive** the stale 0.05-trip tripped datasets.
8. Optional: test the 30 s silent-spin backstop; check `designs.npy` content (not just length) on resume.
