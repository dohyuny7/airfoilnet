from pathlib import Path

import numpy as np

from airfoilnet.geometry.cst import fit_cst
from airfoilnet.geometry.naca import naca4

NAMED = ("naca0012", "naca4412", "sd7037")
_DATA = Path(__file__).resolve().parents[2] / "data" / "airfoils"


def load_named(name: str) -> np.ndarray:
    """Selig-order coords, LE at (0,0), chord 1 (translate/scale only)."""
    if name not in NAMED:
        raise KeyError(name)
    if name.startswith("naca"):
        c = naca4(name[4:])
    else:
        c = np.loadtxt(_DATA / f"{name}.dat", skiprows=1)  # Selig format, 1 header line
    c = c - c[np.argmin(c[:, 0])]
    return c / c[:, 0].max()


def named_cst(name: str):
    return fit_cst(load_named(name))
