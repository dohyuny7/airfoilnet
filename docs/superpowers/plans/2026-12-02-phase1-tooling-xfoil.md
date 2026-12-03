# Phase 1 — Tooling, CST Geometry, XFOIL Dataset — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A reproducible macOS toolchain (XFOIL + SU2), a tested CST airfoil geometry library, and a resumable XFOIL pipeline that produces the low-fidelity dataset (tripped and free-transition) with a Phase 1 review write-up.

**Architecture:** One Python package `airfoilnet` with a `geometry` subpackage (CST, NACA, named airfoils, design-space sampling) and an `lf` subpackage (XFOIL subprocess runner, parallel dataset builder writing Parquet shards). Scripts in `scripts/` are thin CLIs over the package. Later phases add `hf/` (SU2) and `models/`.

**Tech Stack:** Python 3.12 (user's existing Homebrew install, in `.venv`), NumPy, SciPy (`scipy.stats.qmc`), pandas + pyarrow, matplotlib, pytest; XFOIL 6.99; SU2 ≥ 8.0 (installed and smoke-tested only in this phase).

**Spec:** `docs/superpowers/specs/2026-12-02-multifidelity-airfoil-design.md`

**Scope:** Phase 1 of the spec's §8 only. Phases 2–6 get their own plans after each phase's review gate (§8a), because they depend on results from earlier phases (wall-time benchmark, transition gate).

## Global Constraints

- Platform: macOS, Apple M5 (arm64), 10 cores, 16 GB RAM. Everything must run locally.
- Mach = 0.15 for every XFOIL run.
- Re range 1×10⁶ – 6×10⁶. α grid for LF: −4° to 18° in 1° steps (points past stall simply fail to converge and are flagged).
- CST: Kulfan, class function N1 = 0.5, N2 = 1.0, Bernstein order 6 → 7 upper + 7 lower coefficients (14 total). Fixed trailing-edge thickness Δz_TE = 0.0025 c (split ±0.00125 c).
- Valid designs: max t/c in [0.08, 0.18]; upper surface strictly above lower for 0 < x < 1.
- XFOIL transition: `tripped` = forced at x/c = 0.01 both surfaces (Stage 1); `free` = natural, Ncrit = 9 (Stage 2).
  - Amendment 2026-12-03: tripped = suction side at x/c = 0.01, pressure side at x/c = 0.10 (sides chosen by sign of alpha). A pressure-side trip at 0.01 or 0.05 ends up ahead of the stagnation point at alpha >= 13 and does nothing; 0.10 chosen by a 30-design study (see final-fix-report.md). XFOIL hang handling: 30 s backstop timeout plus a 10 MB stdout-log watchdog (hung processes spew ~23 MB/s), instead of the 60 s timeout above.
- Splits are by airfoil (`design_id`), never by point: train/val/test = 80/10/10, deterministic from seed 0.
- Non-converged points are stored with `converged = False` and NaN coefficients, never dropped.
- Raw data goes in `data/raw/` (git-ignored). Never commit datasets.
- Commit messages carry no attribution lines. Real commit times only; never backdate.
- **Never `git push`.** Commit locally only; the controller tells the user and gets their OK before any push.

## Review Focus

1. **XFOIL hangs** (stalls in an interactive prompt or never finishes on a bad case) → the run is killed at `timeout_s` and its points come back `converged=False`; the batch keeps going. *Test in Task 5.*
2. **Parallel workers colliding** (two workers writing the same polar or input file) → each run uses its own temporary directory; results under 4 parallel workers match serial results. *Test in Task 6.*
3. **Partial or reordered polar output** (XFOIL skips α values that fail to converge, so the polar file has fewer rows than requested) → results are matched back to the requested α by value (tolerance 1e-3), never by row position. *Test in Task 5.*
4. **Geometry XFOIL can't panel** (very thin leading edge, kinks) → the run returns all `converged=False` without raising. *Test in Task 5.*
5. **Batch killed midway** (laptop sleeps, Ctrl-C) → re-running skips designs already in completed shards, does not duplicate rows, and never leaves a half-written shard that reads as valid. *Test in Task 6.*

---

### Task 1: Project scaffold and toolchain

**Files:**
- Create: `pyproject.toml`, `airfoilnet/__init__.py`, `airfoilnet/tools.py`, `docs/setup.md`, `scripts/check_tools.py`, `tests/test_tools.py`, `README.md`

**Interfaces:**
- Produces: `airfoilnet.tools.xfoil_path() -> pathlib.Path` and `airfoilnet.tools.su2_path() -> pathlib.Path` in `airfoilnet/tools.py`, which resolve the binaries (env vars `AIRFOILNET_XFOIL` / `AIRFOILNET_SU2` override PATH) and raise `FileNotFoundError` with an install hint if they're missing.

- [ ] **Step 1: Install the toolchain.** Use the user's existing Homebrew Python 3.12 (`/opt/homebrew/bin/python3.12`) — do NOT install conda or any other Python. Create `.venv` with it and `pip install -e .[dev]` (numpy, scipy, pandas, pyarrow, matplotlib, pytest). Build XFOIL 6.99 from the official MIT source tarball with `gfortran` from Homebrew `gcc` (plotting library stubbed or built against XQuartz), and SU2 ≥ 8.0 from its GitHub release source via its `meson.py`/`ninja` build with Homebrew `open-mpi` and Python wrapper disabled. Install binaries under `~/opt/` (outside the repo). User has approved these downloads/installs. Record the exact commands and versions in `docs/setup.md`. `environment.yml` is not created.
- [ ] **Step 2: Write the failing test** `tests/test_tools.py`:

```python
def test_xfoil_found():
    assert xfoil_path().exists()

def test_su2_version_at_least_8():
    out = subprocess.run([su2_path(), "--help"], capture_output=True, text=True, timeout=30)
    assert int(re.search(r"SU2 v(\d+)", out.stdout + out.stderr).group(1)) >= 8

def test_missing_binary_raises(monkeypatch):
    monkeypatch.setenv("AIRFOILNET_XFOIL", "/nonexistent/xfoil")
    with pytest.raises(FileNotFoundError):
        xfoil_path()
```

- [ ] **Step 3: Run** `pytest tests/test_tools.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4: Implement** `airfoilnet/tools.py` and `pyproject.toml` (package `airfoilnet`, pytest config). `scripts/check_tools.py` prints both paths and versions.
- [ ] **Step 5: Run** `pytest tests/test_tools.py -v` → PASS. Run `python scripts/check_tools.py`, which should print both binaries and SU2 v8.x.
- [ ] **Step 6: README skeleton.** Problem / input / output, copied in substance from spec §1, plus a "Status: Phase 1" line.
- [ ] **Step 7: Commit (local only)** `feat: project scaffold and toolchain setup`.

### Task 2: CST geometry

**Files:**
- Create: `airfoilnet/geometry/__init__.py`, `airfoilnet/geometry/cst.py`, `tests/geometry/test_cst.py`

**Interfaces:**
- Produces:
  - `cst_coords(upper: np.ndarray, lower: np.ndarray, n_points: int = 161, te_thickness: float = 0.0025) -> np.ndarray` returns shape `(2*n_points-1, 2)`, Selig order (upper TE → LE → lower TE), cosine-spaced x.
  - `cst_surfaces(upper, lower, x: np.ndarray, te_thickness=0.0025) -> tuple[np.ndarray, np.ndarray]` returns (z_upper, z_lower) at x.
  - `fit_cst(coords: np.ndarray, order: int = 6, te_thickness: float = 0.0025) -> tuple[np.ndarray, np.ndarray]` fits by linear least squares on each surface.
  - `max_thickness(upper, lower) -> float` returns max over x of (z_u − z_l), in chords.

Formula (spec-pinned): ψ = x, C(ψ) = ψ^0.5 (1−ψ)^1.0, S(ψ) = Σᵢ₌₀⁶ Aᵢ·binom(6,i)·ψⁱ(1−ψ)^(6−i); z_u = C·S_u + ψ·Δz_TE/2; z_l = C·S_l − ψ·Δz_TE/2.

- [ ] **Step 1: Write failing tests:**
  - `test_symmetric_coeffs_give_symmetric_airfoil`: `lower = -upper`, so z_u == −z_l to 1e-12.
  - `test_trailing_edge_gap`: z_u(1) − z_l(1) == 0.0025.
  - `test_leading_edge_at_origin`: the minimum-x point is (0, 0) to 1e-12.
  - `test_fit_roundtrip`: random coefficients → coords → `fit_cst` recovers the coefficients to 1e-8.
  - `test_coords_shape_and_order`: shape (321, 2); first and last x == 1; x decreases then increases.
- [ ] **Step 2: Run** `pytest tests/geometry/test_cst.py -v` → FAIL.
- [ ] **Step 3: Implement** `cst.py`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit (local only)** `feat: CST (Kulfan) airfoil geometry`.

### Task 3: NACA and named airfoils

**Files:**
- Create: `airfoilnet/geometry/naca.py`, `airfoilnet/geometry/named.py`, `data/airfoils/s809.dat`, `data/airfoils/sd7037.dat`, `tests/geometry/test_named.py`

**Interfaces:**
- Consumes: `fit_cst`, `cst_surfaces` (Task 2).
- Produces:
  - `naca4(code: str, n_points: int = 161) -> np.ndarray`: Selig-order coordinates using the standard open-TE thickness formula (−0.1015 last coefficient; TE gap ≈ 0.0025 c, consistent with the fixed CST TE thickness).
  - `load_named(name: str) -> np.ndarray` for `"naca0012"`, `"naca4412"`, `"s809"`, `"sd7037"`.
  - `named_cst(name: str) -> tuple[np.ndarray, np.ndarray]`
  - `NAMED: tuple[str, ...]`

- [ ] **Step 1: Get S809 and SD7037 coordinates** from the UIUC Airfoil Coordinates Database (ask the user before downloading). Store them unchanged in Selig format, with a source comment in `docs/setup.md`.
- [ ] **Step 2: Write failing tests:**
  - `test_naca0012_thickness`: `max_thickness(*named_cst("naca0012"))` within 0.002 of 0.12.
  - `test_naca4412_camber_positive`: the mean line at x = 0.4 is within 0.005 of 0.04.
  - `test_named_fit_error` (parametrized over `NAMED`): max |z_fit − z_true| at the original x stations < 1.5e-3 c (near-closed TEs differ from the fixed 0.0025 c gap by up to ~1.25e-3). If a fit misses this, record the actual error in the test and in `docs/setup.md`; don't raise the CST order (it is fixed at 6).
  - `test_unknown_name_raises`: `KeyError`.
- [ ] **Step 3: Run** → FAIL. **Step 4: Implement.** **Step 5: Run** → PASS.
- [ ] **Step 6: Commit (local only)** `feat: NACA generator and named reference airfoils`.

### Task 4: Design-space sampling and splits

**Files:**
- Create: `airfoilnet/geometry/sampling.py`, `tests/geometry/test_sampling.py`

**Interfaces:**
- Consumes: `cst_surfaces`, `max_thickness`, `named_cst`.
- Produces:
  - `BOUNDS: np.ndarray` of shape (14, 2), with columns lo and hi. Start from the min/max of the named airfoils' fitted coefficients, widened by 50% of each range (at least ±0.05). The implementer may widen further so that the acceptance rate is ≥ 20%; record the final values in the docstring.
  - `is_valid(upper, lower) -> bool`: t/c in [0.08, 0.18], z_u > z_l on 0 < x < 1 (checked on 200 cosine-spaced points), and each surface's z''(x) changes sign at most twice on x ∈ [0.05, 0.95] (the bounded-curvature rule).
  - `sample_designs(n: int, seed: int) -> np.ndarray`: shape (n, 14), columns `[upper0..6, lower0..6]`. Scaled Latin hypercube with rejection, drawn in batches until n are valid.
  - `assign_splits(design_ids: np.ndarray, seed: int = 0) -> np.ndarray`: strings `"train"`/`"val"`/`"test"` at 80/10/10, deterministic.

- [ ] **Step 1: Write failing tests:**
  - `test_all_samples_valid`: every row of `sample_designs(500, 0)` satisfies `is_valid`.
  - `test_reproducible`: the same seed gives identical arrays, and a different seed gives different ones.
  - `test_rejects_thick`: a NACA 0020 fit → False.
  - `test_rejects_crossover`: NACA 0012 fit with upper and lower arrays swapped (`is_valid(lower, upper)`) → False.
  - `test_named_airfoils_inside_bounds`: every named fit lies within `BOUNDS`.
  - `test_splits_by_design`: the proportions are within ±2% for 10,000 ids, and repeated calls are identical.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit (local only)** `feat: CST design-space sampler and airfoil-level splits`.

### Task 5: XFOIL runner

**Files:**
- Create: `airfoilnet/lf/__init__.py`, `airfoilnet/lf/xfoil.py`, `tests/lf/test_xfoil.py`

**Interfaces:**
- Consumes: `xfoil_path()` (Task 1); coordinates from Tasks 2–3.
- Produces: `run_polar(coords: np.ndarray, re: float, alphas: np.ndarray, transition: Literal["tripped", "free"], mach: float = 0.15, ncrit: float = 9.0, max_iter: int = 200, timeout_s: float = 60.0) -> pd.DataFrame`, with columns `alpha, cl, cd, cdp, cm, converged` and exactly one row per requested α, in the requested order.

Approach: write the coordinates and a command script into a fresh `tempfile.TemporaryDirectory`, run XFOIL with stdin piped and `subprocess.run(timeout=timeout_s)`, then parse the PACC polar file. Commands: `PANE`, `OPER`, `VISC re`, `MACH`, `VPAR` → `N ncrit` and `XTR 0.01 0.01` (tripped) or `XTR 1 1` (free), `ITER max_iter`, then sweep α upward from 0 and separately downward from 0 (re-initialising with `INIT` between the two sweeps) so each point starts from a converged neighbour. Match polar rows to requested α by value (|Δα| < 1e-3). On timeout or any parse failure, return all-NaN rows with `converged=False`.

- [ ] **Step 1: Write failing tests** (NACA 0012 from `naca4`, Re = 6e6):
  - `test_naca0012_zero_lift`: tripped, α = 0, so |cl| < 0.01 and |cm| < 0.005.
  - `test_naca0012_tripped_drag`: tripped, α = 0, so 0.0075 < cd < 0.0095. The NASA TMR SA value is 0.00809; XFOIL should land nearby.
  - `test_lift_slope`: tripped, α ∈ {0, 2, 4}, slope between 0.10 and 0.12 per degree.
  - `test_free_transition_less_drag`: at α = 0, cd_free < cd_tripped.
  - `test_rows_match_request`: `alphas = [-4, 0, 5, 30]` returns 4 rows in that order, and α = 30 has `converged=False` (Review Focus 3).
  - `test_timeout_returns_unconverged`: `timeout_s=0.01`, so every row is `converged=False` and no exception is raised (Review Focus 1).
  - `test_bad_geometry_no_raise`: coordinates with a zigzag kink → returns a DataFrame and does not raise (Review Focus 4).
- [ ] **Step 2: Run** `pytest tests/lf/test_xfoil.py -v` → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit (local only)** `feat: XFOIL polar runner with timeout and alpha matching`.

### Task 6: Parallel, resumable LF dataset builder

**Files:**
- Create: `airfoilnet/lf/dataset.py`, `scripts/build_lf_dataset.py`, `tests/lf/test_dataset.py`

**Interfaces:**
- Consumes: `sample_designs`, `assign_splits`, `cst_coords`, `run_polar`.
- Produces:
  - `build_lf_dataset(designs: np.ndarray, re_per_design: int, alphas: np.ndarray, transition: Literal["tripped","free"], out_dir: Path, workers: int = 9, seed: int = 0, shard_size: int = 200) -> None`
  - `load_lf_dataset(out_dir: Path) -> pd.DataFrame`
  - Parquet columns: `design_id:int, split:str, c0..c13:float, re:float, alpha:float, cl, cd, cdp, cm:float, converged:bool, transition:str`.

Approach: `design_id` is the row index into `designs`. For each design, draw `re_per_design` Re values log-uniform in [1e6, 6e6] (seeded per design_id) and run one polar per (design, Re). Use a `multiprocessing.Pool` with `workers` processes. Write one shard file per block of `shard_size` design ids: first to `shard_XXXX.parquet.tmp`, then `os.replace` it to the final name. On start, skip shards that already exist. Log progress and the running convergence rate.

CLI: `python scripts/build_lf_dataset.py --n-designs 10000 --re-per-design 3 --transition tripped --out data/raw/lf_tripped`. It saves `designs.npy` in the out dir and reuses it if present.

- [ ] **Step 1: Write failing tests** (with a tiny config: 4 designs, 2 Re, α ∈ {0, 4}, `shard_size=2`):
  - `test_row_count`: 4 × 2 × 2 = 16 rows, columns as specified.
  - `test_split_constant_per_design`: each design_id has exactly one split value.
  - `test_parallel_matches_serial`: `workers=4` against `workers=1` gives equal frames after sorting (Review Focus 2).
  - `test_resume_no_duplicates`: build, delete one shard, build again, and the row count is still 16 with no duplicate (design_id, re, alpha) keys (Review Focus 5).
  - `test_tmp_shard_ignored`: a stray `shard_0000.parquet.tmp` is neither loaded nor treated as complete (Review Focus 5).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit (local only)** `feat: parallel resumable LF dataset builder`.

### Task 7: Full LF run, report, Phase 1 review gate

**Files:**
- Create: `scripts/lf_report.py`, `docs/reviews/phase1.md`, `docs/figures/phase1/*.png`
- Modify: `README.md` (status line and headline numbers)

**Interfaces:**
- Consumes: `load_lf_dataset`, `run_polar`, `named_cst`.

- [ ] **Step 1: Pilot run.** Use `--n-designs 200`, tripped, and record the wall time. Extrapolate to 10,000 designs × 3 Re × 23 α for each transition mode. If the projected total is over 24 h, reduce `--n-designs` so each mode fits in about 12 h, and record the new number.
- [ ] **Step 2: Full runs**, in the background: tripped, then free, with the same `designs.npy` (copy it into the free out dir first). The target is roughly 0.7M points per mode, which is inside the spec's 100k–1M range.
- [ ] **Step 3: Write `scripts/lf_report.py`.** It produces the following figures and prints a summary table:
  - convergence rate against α, one line per Re bin, for each mode
  - a histogram of t/c across designs
  - tripped and free polars (Cl–α, Cl–Cd) for the four named airfoils at Re = 3e6
  - for 3 random designs, Cd(free) − Cd(tripped) against α

  The summary table holds point counts, convergence rate per mode, and per-split design counts.
- [ ] **Step 4: Verify.** Run `python scripts/lf_report.py data/raw/lf_tripped data/raw/lf_free docs/figures/phase1`. Expected: the figures are written, the overall convergence rate is ≥ 90% for α ≤ 12°, and the named-airfoil Cl–α slopes are about 0.11 per degree.
- [ ] **Step 5: Write `docs/reviews/phase1.md`**, the review gate walkthrough for the user. It covers:
  - what was built
  - why the CST settings were chosen (N1/N2, order, TE gap)
  - why XFOIL is tripped at 1% for Stage 1
  - how the α sweeps are run and why (hysteresis near stall)
  - the convergence results, with the figures
  - known limitations
  - open questions for Phase 2

  Write it plainly, so the user can explain each point in an interview.
- [ ] **Step 6: Update the README** status and numbers. Run the full suite with `pytest -v` → all PASS.
- [ ] **Step 7: Commit (local only)** `docs: Phase 1 LF dataset report and review`. **Stop here for the user's Phase 1 sign-off** before Phase 2 planning.
