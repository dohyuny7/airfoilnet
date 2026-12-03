# Multi-Fidelity Airfoil Aerodynamics — Design

Date: 2026-12-02
Status: approved 2026-12-02

## 1. Intent and why

A portfolio project for aircraft/UAV aerodynamics roles (target example: Anduril aero), rebuilding and replacing an earlier project ("AirfoilNet", an XFOIL surrogate that was lost with a wiped drive).

The old project had no answer to "why not just run XFOIL?" and only measured itself against XFOIL. This project solves a real design-cycle problem:

> **RANS CFD is trustworthy but expensive; XFOIL is cheap but wrong near stall and on drag. Design needs thousands of evaluations. Can a model trained on many XFOIL runs plus a small number of RANS runs give RANS-level accuracy at XFOIL cost, and does that change which airfoil a designer picks?**

- **Input:** airfoil shape (CST coefficients), Reynolds number, angle of attack.
- **Output:** Cl, Cd, Cm at RANS-level accuracy, with an uncertainty estimate.
- **Headline claim to earn:** "Within X% of RANS on Cd using N CFD runs — K× fewer than a RANS-only model needs — and an XFOIL-only optimizer picks an airfoil that underperforms in RANS by Y%."

The person building it is a MechE student; the project must show sound CFD practice (meshing, y+, convergence, verification vs validation) as much as ML. Automotive aero is a framing line in the write-up (same method transfers), not a deliverable.

## 2. Goals

1. Automated XFOIL pipeline (low fidelity, LF) over a CST design space.
2. Automated SU2 RANS pipeline (high fidelity, HF): shape → mesh → solve → coefficients, with convergence checks and failure flags.
3. Verification (mesh independence on NACA 0012 vs NASA TMR) and validation (vs wind-tunnel data) so the report can state how accurate "truth" itself is.
4. A controlled comparison of multi-fidelity methods at equal RANS budget, reported as error vs number of RANS runs.
5. A design demo: optimize an airfoil with XFOIL-only vs the multi-fidelity model, verify both optima in RANS.
6. Code-to-code cross-check of 10–20 cases in OpenFOAM.
7. Public, reproducible repo + technical write-up + resume bullets.

## 3. Non-goals

- 3D wings, planform design, VLM/lifting-line.
- Transonic flow, shocks, compressibility studies.
- Unsteady / post-stall flow (cases past stall are flagged, not modeled).
- Automotive bodies or ground effect.
- A GUI or web app (a static report page is fine).
- Novel ML architecture research.

## 4. Anti-goals (fails even if it "works")

- Reporting R² alone. Errors must be in engineering units (Cd in drag counts, 1 count = 0.0001) and split by regime (attached vs near-stall).
- Train/test split by individual points. Splits are **by airfoil**; test airfoils are never seen in any form.
- Calling RANS "truth" without the validation step quantifying RANS-vs-experiment error.
- Hiding a negative result. If a multi-fidelity method doesn't beat the RANS-only baseline in some regime, the report says so and explains why.
- Time sunk into model tuning while the CFD pipeline is unverified.

## 5. Constraints

- Hardware: Apple M5, 10 cores, 16 GB RAM, macOS. No cluster. 2D only.
- Open-source tools only. Nothing is installed yet (no XFOIL, SU2, OpenFOAM).
- Time: no deadline; scope is the full plan below. Each phase must end in something presentable on its own.

## 6. Approaches considered

| Problem framing | Trade-off | Decision |
|---|---|---|
| 1. Trustworthy surrogate (uncertainty + active learning) | Natural sequel to old project; little CFD | Uncertainty kept as a component |
| 2. Robust multi-point design | Core design skill; still only XFOIL-deep | Folded in as the design demo |
| **3. Multi-fidelity XFOIL → RANS** | Shows real CFD skill; CFD pipeline is most of the work | **Chosen** |
| 4. Degraded surfaces (erosion/roughness) | Niche; XFOIL models roughness poorly | Dropped |

Solver: **SU2** (chosen by user) over OpenFOAM as main solver — external-aero native, one config per run (easy to automate), TMR-verified SA model, adjoint solver available, LM transition model built in. OpenFOAM used only for the cross-check, for industry keyword value and code-to-code verification.

## 7. Decided design

### 7.1 Operating envelope
- Re = 1×10⁶ – 6×10⁶ (fully turbulent RANS is credible here; matches validation data).
- Mach = 0.15 for both XFOIL and SU2 (matches NASA TMR NACA 0012 case and Ladson data). *(my call)*
- α from −4° to stall. Cases where steady RANS does not converge are stored as flagged, not dropped silently, and excluded from training.

### 7.2 Geometry
- CST (Kulfan) parameterization, 7 upper + 7 lower coefficients (14 total, matching old project), plus fixed small trailing-edge thickness. *(my call on TE handling)*
- Sampling bounds chosen so shapes are physically sensible: t/c roughly 8–18%, no surface crossover, bounded curvature. Named airfoils (NACA 0012, NACA 4412, S809, SD7037-class) are fitted to CST and kept as a separate named test set.

### 7.2a Transition strategy (decided by user: staged)
- **Stage 1 — fully turbulent.** SU2 with SA, XFOIL tripped at x/c ≈ 0.01. Used to build and verify the pipeline against NASA TMR (clean reference) and validate against tripped/high-Re data (e.g., Ladson tripped NACA 0012).
- **Stage 2 — transitional (main dataset).** Once Langtry-Menter (γ-Reθ) RANS in SU2 runs reliably on the verified pipeline, the main HF dataset is generated with it, and LF is XFOIL with free transition (Ncrit = 9 default). This is the realistic setting designers actually use and lets the design demo reward laminar flow. Validate the transitional setup against free-transition wind-tunnel data (S809 Delft, NACA 4412) and redo a mesh study with the streamwise refinement transition needs.
- **Gate between stages:** transitional RANS must converge on ≥ ~90% of a pilot set (~50 cases) with credible validation. If not, fall back to Stage 1 for the whole project and state it as a limitation.
- The method comparison (§7.6) and design demo (§7.7) run on whichever stage passes; the fully turbulent dataset is kept and may be reported as a secondary result.
- Amendment 2026-12-03: XFOIL tripped mode trips the suction side at x/c = 0.01 and the pressure side at x/c = 0.10 (sides chosen by sign of alpha), not 0.01 on both. At alpha >= 13 the stagnation point moves aft of 0.05, so a pressure-side trip there has no effect; 0.10 was chosen by a 30-design study.

### 7.3 Low fidelity: XFOIL
- Viscous mode. Tripped at x/c ≈ 0.01 in Stage 1; free transition in Stage 2 (see §7.2a).
- Amendment 2026-12-03: XFOIL hang handling is a 30 s backstop timeout plus a 10 MB stdout-log watchdog (hung processes print ~23 MB/s of TRCHEK2 lines), instead of a 60 s timeout; each alpha sweep runs in its own process and a hung point is skipped and the sweep restarted (max 3 restarts).
- Target 100k–1M cases. Convergence rate and failure modes logged.

### 7.4 High fidelity: SU2 RANS
- Steady compressible RANS: Spalart-Allmaras in Stage 1; SST k-ω + Langtry-Menter (γ-Reθ, STAR-CCM+ "Gamma-ReTheta") in Stage 2 (§7.2a). Stage 2 sets freestream TI so the value at the leading edge matches XFOIL Ncrit = 9 (~0.07%), accounting for decay.
- Mesh: Gmsh (Python API), structured C-mesh, first cell sized for y+ < 1 at the case's Re, far-field ≥ 100 chords. Mesh resolution set by the verification study.
- Automated: convergence criteria (residual drop + coefficient stability over last N iterations), y+ check, mesh-quality check; each run's status recorded.
- **One HF case = one (airfoil, Re, α) point.** Training airfoils get partial polars (~6–10 α at 1–2 Re each), warm-started along α. *(my call)*
- Budget: ~500–800 HF **training-pool** points, sampled space-filling first, then concentrated near stall onset. The RANS test set (~20 held-out random airfoils + the named airfoils, full α sweeps at 2–3 Re) is **separate from and in addition to** that budget. Learning-curve N_HF counts points, but subsets are drawn by whole airfoils. *(my call)*
- First task in this phase is benchmarking wall time per case on the M5. **If the budget doesn't fit, cut in this order:** α points per airfoil → number of training points (learning curves still work at smaller N) → Re levels (keep the 1M and 6M ends) → mesh level last (never below the level that passes verification). *(my call)*
- AirfRANS is comparison-only, never mixed into HF training; its different solver/setup would confound the fidelity comparison. *(my call)*

### 7.5 Verification and validation
- **Verification:** NACA 0012, Re = 6M, M = 0.15, 3+ mesh levels, compare Cl/Cd vs NASA TMR SU2/CFL3D/FUN3D results; report grid-convergence (Richardson extrapolation / GCI).
- **Validation:** NACA 0012 vs Ladson; NACA 4412 and S809 vs published wind-tunnel data. Report RANS-vs-experiment error per coefficient, especially Cd and Cl_max.
- **Cross-check:** 10–20 cases rerun in OpenFOAM (simpleFoam, SA, same Gmsh meshes); report solver-to-solver spread.

### 7.6 Models compared (equal HF budget)
1. HF-only model (RANS-only baseline).
2. LF-only (raw XFOIL, no correction) — and NeuralFoil as an external LF reference point.
3. Δ-model: RANS = XFOIL + learned correction.
4. Transfer learning: network pretrained on XFOIL, fine-tuned on RANS.
5. Co-kriging / multi-fidelity GP (classic baseline).

All neural models use deep ensembles for uncertainty; uncertainty calibration is reported.

**Key result:** learning curves — test error vs N_HF ∈ {25, 50, 100, 200, 400, max}, multiple seeds, per coefficient, split by regime.

### 7.7 Design demo
- Problem: minimize weighted Cd over Cl ∈ {0.4, 0.6, 0.8} at Re = 3M, subject to t/c ≥ 12% and Cm ≥ −0.1. *(my call; representative cruise/loiter design)*
- Optimize twice: with XFOIL-only, and with the best multi-fidelity model. Verify both optima with fresh RANS runs. Report the gap.

### 7.8 Deliverables
- Repo: README with problem/input/output up front, reproducible pipelines, tests (pipelines checked on NACA 0012 end-to-end).
- Technical report (markdown/PDF or static page) with: problem, V&V, method comparison, learning curves, design demo, limitations.
- Resume bullets written from real numbers at the end.

## 8. Phases (each ends presentable)

1. **Tooling + XFOIL pipeline** — install/build XFOIL and SU2 on macOS; CST sampler; LF dataset (tripped and free-transition).
2. **SU2 pipeline + V&V, Stage 1 (fully turbulent)** — meshing, automation, NACA 0012 verification, validation cases. *(Standalone portfolio piece.)*
2b. **Transition pilot (Stage 2 gate)** — Langtry-Menter on ~50 cases, mesh study, validation vs free-transition data; decide Stage 1 or 2 for the rest.
3. **HF dataset** — benchmarked budget, space-filling + near-stall sampling, on the stage chosen at 2b.
4. **Method comparison** — the five models, learning curves, uncertainty calibration.
5. **Design demo** — the two optimizations and RANS verification.
6. **OpenFOAM cross-check + write-up.**

Stretch (after phase 6): SU2 adjoint shape optimization compared with surrogate-based optimization.

## 8a. How it gets built (decided by user)

- Coding agents write the code; the student reviews and must be able to explain every piece in an interview.
- Work is split into agent-sized tasks with a **review gate** at the end of each phase: a short written walkthrough of what was built and why (the CFD reasoning especially: mesh/y+, convergence criteria, GCI, transition setup), the key figures, and the open questions. The student signs off before the next phase starts.
- Git history reflects the real work: small commits per task, pushed to GitHub as phases progress. No backdated or fabricated commits.

## 9. Left to the builder

- Exact sampling bounds and sampling scheme for CST.
- Mesh sizes, growth rates, far-field distance beyond the minimum (set by verification).
- Convergence thresholds.
- Network architecture and hyperparameters (keep modest; the comparison matters more than the architecture).
- Data storage format, repo layout, how XFOIL/SU2 are installed (source build vs package manager).
- Python stack: Python, PyTorch, NumPy/SciPy, Gmsh Python API *(my calls)*.

## 10. Prior art

- NeuralFoil / AeroSandbox (Sharpe, MIT): XFOIL-trained surrogate on CST — the LF-only state of the art; this project goes beyond it by correcting toward RANS.
- AirfRANS (NeurIPS 2022): RANS airfoil flow-field dataset (incompressible, OpenFOAM) — comparison only.
- NASA Turbulence Modeling Resource: NACA 0012 verification case.
- Multi-fidelity methods: Kennedy & O'Hagan co-kriging; Meng & Karniadakis multi-fidelity neural networks.
