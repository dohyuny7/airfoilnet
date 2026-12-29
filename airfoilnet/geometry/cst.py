"""CST (Kulfan) airfoil geometry: N1=0.5, N2=1.0, Bernstein order 6."""
import numpy as np
from scipy.special import comb

N1, N2 = 0.5, 1.0


def _basis(x: np.ndarray, order: int = 6) -> np.ndarray:
    """(len(x), order+1) matrix: class function times Bernstein polynomials."""
    x = np.asarray(x, dtype=float)
    i = np.arange(order + 1)
    bern = comb(order, i) * x[:, None] ** i * (1 - x[:, None]) ** (order - i)
    return (x**N1 * (1 - x)**N2)[:, None] * bern


def cst_surfaces(upper, lower, x, te_thickness: float = 0.0025):
    x = np.asarray(x, dtype=float)
    b = _basis(x, len(upper) - 1)
    return b @ upper + x * te_thickness / 2, b @ lower - x * te_thickness / 2


def cst_coords(upper, lower, n_points: int = 161, te_thickness: float = 0.0025) -> np.ndarray:
    """Selig order (upper TE -> LE -> lower TE), cosine-spaced; LE shared."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_points)))
    zu, zl = cst_surfaces(upper, lower, x, te_thickness)
    return np.column_stack([np.r_[x[::-1], x[1:]], np.r_[zu[::-1], zl[1:]]])


def fit_cst(coords: np.ndarray, order: int = 6, te_thickness: float = 0.0025):
    coords = np.asarray(coords, dtype=float)
    i = int(np.argmin(coords[:, 0]))
    out = []
    for pts, sign in ((coords[: i + 1], 1), (coords[i:], -1)):
        x, z = pts[:, 0], pts[:, 1] - sign * pts[:, 0] * te_thickness / 2
        out.append(np.linalg.lstsq(_basis(x, order), z, rcond=None)[0])
    return out[0], out[1]


def max_thickness(upper, lower) -> float:
    x = np.linspace(0, 1, 1001)
    zu, zl = cst_surfaces(upper, lower, x)
    return float(np.max(zu - zl))
