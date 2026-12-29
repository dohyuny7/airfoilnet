"""Grid Convergence Index, Celik et al. 2008 (ASME J. Fluids Eng. 130, 078001), three grids, 2D."""
from typing import Sequence

import numpy as np
from scipy.optimize import brentq

P_MAX = 20.0


def gci(f: Sequence[float], n_cells: Sequence[int], fs: float = 1.25) -> dict:
    """f, n_cells ordered fine -> coarse (3 levels); r = (N_fine / N_coarse)^(1/2).

    Returns p (observed order), f_ext (Richardson extrapolation from the two finest), gci_fine (relative,
    Fs * |(f1 - f2) / f1| / (r21^p - 1); NaN when f1 = 0), r21, r32, monotonic (eps32 / eps21 > 0; else
    oscillatory, and p, f_ext and gci_fine are computed with Celik's s = -1 and are only indicative), and
    converged (False: the change grows on refinement (p <= 0), or no p solves Celik's equation in (0, P_MAX]; p, f_ext and gci_fine are then NaN).
    p: Celik's fixed-point iteration; if it does not converge (it can fail when r32 != r21), a bracketed root of
    the same equation.
    """
    f1, f2, f3 = map(float, f)
    n1, n2, n3 = map(float, n_cells)
    r21, r32 = (n1 / n2) ** 0.5, (n2 / n3) ** 0.5
    e21, e32 = f2 - f1, f3 - f2
    out = {"r21": r21, "r32": r32, "monotonic": bool(e21 * e32 > 0) or e21 == e32 == 0}
    if e21 == 0:  # fine pair identical: nothing to extrapolate
        return {**out, "p": np.nan, "f_ext": f1, "gci_fine": 0.0 if e32 == 0 else np.nan, "converged": e32 == 0}
    if e32 == 0:  # coarse pair plateaued while the fine pair still changes: no estimate
        return {**out, "p": np.nan, "f_ext": np.nan, "gci_fine": np.nan, "converged": False}
    s = np.sign(e32 / e21)
    # monotone but |e32/e21| <= ln r32 / ln r21 (the p -> 0 limit): the change grows on refinement, true p <= 0;
    # Celik's |.| would report a spurious positive p
    if s > 0 and abs(e32 / e21) <= np.log(r32) / np.log(r21):
        return {**out, "p": np.nan, "f_ext": np.nan, "gci_fine": np.nan, "converged": False}
    lr = np.log(abs(e32 / e21))
    step = lambda p: abs(lr + np.log((r21**p - s) / (r32**p - s))) / np.log(r21)
    p, converged = 1.0, False  # start away from p = 0, where q(p) is 0/0
    with np.errstate(all="ignore"):
        for _ in range(200):
            p_new = step(p)
            if not np.isfinite(p_new):
                break
            if abs(p_new - p) < 1e-12 * max(1.0, p):
                p, converged = p_new, True
                break
            p = p_new
        if not converged:
            grid = np.geomspace(1e-3, P_MAX, 400)
            res = np.array([g - step(g) for g in grid])
            i = np.flatnonzero(np.isfinite(res[:-1]) & np.isfinite(res[1:]) & (np.sign(res[:-1]) != np.sign(res[1:])))
            if len(i):
                p, converged = brentq(lambda g: g - step(g), grid[i[0]], grid[i[0] + 1], xtol=1e-14), True
    if not converged:
        return {**out, "p": np.nan, "f_ext": np.nan, "gci_fine": np.nan, "converged": False}
    f_ext = (r21**p * f1 - f2) / (r21**p - 1)
    gci_fine = fs * abs(e21 / f1) / (r21**p - 1) if f1 != 0 else np.nan
    return {**out, "p": float(p), "f_ext": float(f_ext), "gci_fine": float(gci_fine), "converged": True}
