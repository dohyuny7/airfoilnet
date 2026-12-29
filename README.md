# airfoilnet: multi-fidelity airfoil aerodynamics

Train on many cheap XFOIL runs plus a few RANS runs, and predict airfoil Cl, Cd, Cm at RANS-level accuracy.

## Status

| Phase | What | State |
|---|---|---|
| 1 | XFOIL low-fidelity dataset | Done, awaiting review: [docs/reviews/phase1.md](docs/reviews/phase1.md) |
| 2 | SU2 RANS pipeline, verification and validation | Done, awaiting review: [docs/reviews/phase2.md](docs/reviews/phase2.md) |
| 3 | SU2 high-fidelity dataset (1,420 cases at L3) | Run finished 2026-12-28: 1,053 converged, 367 hit the iteration cap (325 of them steady enough to use) |
| 4 | Multi-fidelity model comparison | Done, signed off 2026-12-28: [docs/reviews/phase4.md](docs/reviews/phase4.md) |
| 5 | Airfoil ranking test on existing RANS | Done, signed off 2026-12-29: [docs/reviews/phase5.md](docs/reviews/phase5.md) |
| Demo | Interactive airfoil page, [web/](web/) | Built |
| 6 | OpenFOAM cross-check, report | Not started |

## Results so far

**Phase 1, XFOIL dataset.** 10,000 CST airfoils x 3 Re (1-6M) x 23 alpha (-4 to 18 deg) in two transition modes, 1.38M points. Tripped: 96.6% converged, 94.9% usable. Free transition (Ncrit 9): 94.2% converged, 87.5% usable.

**Phase 2, SU2 pipeline.** Gmsh structured C-mesh in four levels (L1-L4, about 25k/49k/98k/197k cells), SU2 8.6.0 with the SA turbulence model.

- Verification, NACA 0012 vs NASA TMR at Re 6M: the grid-extrapolated result is within 0.03% on Cl and 0.2 counts on Cd at alpha 10, with observed order about 2.
- No single mesh level meets the 1-count drag target at alpha 10: L2 is +9.2 counts, L3 +4.4, L4 +2.1. L3 GCI is 4.5% against a 2% limit. L3 is the provisional production level.
- Validation, NACA 0012 vs Ladson's tripped wind-tunnel data, alpha <= 10: Cl +0.016, Cd +5.6 counts. Cl_max 1.648 vs 1.635 measured; XFOIL gives at least 1.74. Neither code captures the abrupt stall at 18 deg and above.
- NACA 4412 vs NASA's reference CFD: within 0.022 on Cl and 2.2 counts on Cd. S809: SU2 vs XFOIL only, no experimental data in the repo.
- Cost for 1,500 cases on the Mac (9 single-core jobs): about 24 h at L2, 67-128 h at L3, 170 h at L4.

Details: [phase2_validation.md](docs/reviews/phase2_validation.md), [phase2_benchmark.md](docs/reviews/phase2_benchmark.md).

![NACA 0012 grid convergence](docs/figures/phase2/naca0012_grid_convergence.png)
![NACA 0012 validation vs Ladson](docs/figures/phase2/naca0012_validation.png)

**Phase 4, multi-fidelity model.** An XFOIL surrogate fine-tuned on 100 RANS airfoils predicts pre-stall Cd on 20 unseen airfoils with a mean error of 8.5 counts (2.8 %) against our L3 RANS. NeuralFoil: 18.3, raw XFOIL: 23.4, best RANS-only model: 29.3. Its uncertainty bands are wider than needed, and near stall the mean error is still 22 counts.

![Cd learning curves](docs/figures/phase4/flat/learning_curve_cd.png)

**Phase 5, airfoil ranking.** At cruise lift (Cl 0.4-0.8), the RANS-corrected model puts 1.5 % of unseen airfoil pairs in the wrong drag order, against 8.3 % for both XFOIL and NeuralFoil. The swapped airfoils are nearly tied, so the drag at stake is small. At higher lift (Cl 0.8-1.2) there is no clear difference (7.4 % against 13.7 %). Optimized new shapes were not checked in RANS.

![Pairs ranked wrongly](docs/figures/phase5/wrong_pairs.png)

## Problem
RANS CFD is trustworthy but expensive; XFOIL is cheap but wrong near stall and on drag. Design needs thousands of evaluations. Can a model trained on many XFOIL runs plus a small number of RANS runs give RANS-level accuracy at XFOIL cost, and does that change which airfoil a designer picks?

## Input
Airfoil shape (CST coefficients), Reynolds number, angle of attack.

## Output
Cl, Cd, Cm at RANS-level accuracy, with an uncertainty estimate.

## Headline claim to earn
Within X% of RANS on Cd using N CFD runs (K times fewer than a RANS-only model needs), and an XFOIL-only optimizer picks an airfoil that underperforms in RANS by Y%.

## Setup
See [docs/setup.md](docs/setup.md). Then `pip install -e '.[dev]'`, `python scripts/check_tools.py`, `pytest`.

Slow tests (L3/L4 meshes, about 9 min): `pytest -m slow`.

## Running

Each script's docstring has the full command, including how to run it in the background and stop it. All are resumable.

| Script | Does |
|---|---|
| `scripts/build_lf_dataset.py` | XFOIL dataset (Phase 1) |
| `scripts/verify_naca0012.py` | NACA 0012 grid-convergence study vs NASA TMR; `--report` rebuilds the table and figures |
| `scripts/validate.py` | SU2 vs XFOIL vs experiment; `--report` rebuilds the error table and figures |
| `scripts/benchmark_su2.py` | SU2 wall-time benchmark |
| `scripts/run_hf.py` | SU2 dataset from a cases table (Phase 3) |

SU2 runs: keep ranks x jobs <= 9 on the Mac; 1 rank x 9 jobs is the fastest measured setup.

## Interactive demo

`web/` is a static page: drag an airfoil (or load a NACA code or .dat file), set Re and alpha, and see Cl, Cd and Cm with 95 % bands, next to the XFOIL surrogate and, for the test airfoils, the RANS points. The networks run in the browser, so it needs no server code.

    python -m http.server 8000 -d web     # then open http://localhost:8000

`scripts/save_transfer.py` refits the Phase 4 model and checks it against the saved Phase 4 predictions. `scripts/export_web.py` packs the weights for the page. `node --test tests/web/model.test.mjs` compares the JavaScript with PyTorch.

## Layout

- `airfoilnet/geometry/`: CST parameterization, NACA and named airfoils, sampling
- `airfoilnet/lf/`: XFOIL runner and dataset builder
- `airfoilnet/hf/`: mesh, SU2 runner, pipeline, GCI, validation metrics
- `data/reference/`: NASA TMR and experimental reference data
- `web/`: interactive demo
- `data/raw/`: run output (git-ignored)
- `docs/reviews/`: per-phase review docs
