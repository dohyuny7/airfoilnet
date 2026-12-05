# airfoilnet: multi-fidelity airfoil aerodynamics

**Status: Phase 1 complete (awaiting review).** Low-fidelity XFOIL dataset: 10,000 CST airfoils x 3 Re (1-6M) x 23 alpha (-4 to 18 deg) in two transition modes, 1.38M points. Tripped: 96.6% converged, 94.9% usable; free (Ncrit 9): 94.2% converged, 87.5% usable. Review doc: [docs/reviews/phase1.md](docs/reviews/phase1.md). Next: SU2 RANS pipeline and V&V (Phase 2).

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
