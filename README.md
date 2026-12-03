# airfoilnet: multi-fidelity airfoil aerodynamics

**Status: Phase 1 code complete; full XFOIL dataset (tripped and free, 10,000 airfoils each) generating. No dataset numbers yet.** Review doc: [docs/reviews/phase1.md](docs/reviews/phase1.md).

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
