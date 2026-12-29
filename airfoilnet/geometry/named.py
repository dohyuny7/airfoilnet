from pathlib import Path

import numpy as np

from airfoilnet.geometry.cst import fit_cst
from airfoilnet.geometry.naca import naca4

NAMED = ("naca0012", "naca4412", "sd7037")
VALIDATION = ("s809", "naca0012_tmr")  # outside the frozen design space; V&V only, kept out of NAMED
_DATA = Path(__file__).resolve().parents[2] / "data" / "airfoils"


def _normalize(c: np.ndarray) -> np.ndarray:
    """XFOIL convention: LE (farthest point from TE midpoint) to origin, TE midpoint on +x, chord 1."""
    te = (c[0] + c[-1]) / 2
    c = c - c[np.argmax(np.hypot(*(c - te).T))]
    te = (c[0] + c[-1]) / 2
    a = np.arctan2(te[1], te[0])
    rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return c @ rot.T / np.hypot(*te)


def load_named(name: str) -> np.ndarray:
    """Selig-order coords, LE at (0,0), TE midpoint at (1,0)."""
    if name not in NAMED + VALIDATION:
        raise KeyError(name)
    if name in NAMED and name.startswith("naca"):
        c = naca4(name[4:])
    else:
        c = np.loadtxt(_DATA / f"{name}.dat", skiprows=1)  # Selig format, 1 header line
    return _normalize(c)


def named_cst(name: str):
    return fit_cst(load_named(name))
