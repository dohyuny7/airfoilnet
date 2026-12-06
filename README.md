# airfoilnet: multi-fidelity airfoil aerodynamics

**Status: Phase 1 complete (awaiting review).** Low-fidelity XFOIL dataset: 10,000 CST airfoils x 3 Re (1-6M) x 23 alpha (-4 to 18 deg) in two transition modes, 1.38M points. Tripped: 96.6% converged, 94.9% usable; free (Ncrit 9): 94.2% converged, 87.5% usable. Review doc: [docs/reviews/phase1.md](docs/reviews/phase1.md). Next: SU2 RANS pipeline and V&V (Phase 2).

**Phase 2 (awaiting review):** SU2 RANS pipeline verified on NACA 0012 vs NASA TMR (extrapolated Cl -0.03%, Cd +0.19 counts at alpha 10; no mesh level within 1 count, L3 GCI 4.5% vs 2% limit); vs Ladson Cl_max 1.65 vs 1.64, Cd +5.6 counts at alpha<=10; about 24/67/170 h for 1,500 cases at L2/L3/L4 on the Mac. Review: [docs/reviews/phase2.md](docs/reviews/phase2.md).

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
