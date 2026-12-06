"""Grid Convergence Index, Celik et al. 2008 (ASME J. Fluids Eng. 130, 078001), three grids, 2D."""
from typing import Sequence

import numpy as np


def gci(f: Sequence[float], n_cells: Sequence[int], fs: float = 1.25) -> dict:
    """f, n_cells ordered fine -> coarse (3 levels); r = (N_fine / N_coarse)^(1/2).

    Returns p (observed order), f_ext (Richardson extrapolation from the two finest), gci_fine (relative,
    Fs * |(f1 - f2) / f1| / (r21^p - 1)), r21, r32, monotonic (eps32 / eps21 > 0; else oscillatory, and
    p, f_ext and gci_fine are computed with Celik's s = -1 and are only indicative).
    """
    f1, f2, f3 = map(float, f)
    n1, n2, n3 = map(float, n_cells)
    r21, r32 = (n1 / n2) ** 0.5, (n2 / n3) ** 0.5
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0 or e32 == 0:  # converged to round-off on a pair: nothing to extrapolate
        return {"p": np.nan, "f_ext": f1, "gci_fine": 0.0, "r21": r21, "r32": r32, "monotonic": e21 == e32 == 0}
    s = np.sign(e32 / e21)
    p = p_new = 1.0  # start away from p = 0, where q(p) is 0/0
    for _ in range(200):  # fixed point p = |ln|e32/e21| + q(p)| / ln r21
        p_new = abs(np.log(abs(e32 / e21)) + np.log((r21**p - s) / (r32**p - s))) / np.log(r21)
        if abs(p_new - p) < 1e-10:
            break
        p = p_new
    p = p_new
    f_ext = (r21**p * f1 - f2) / (r21**p - 1)
    return {"p": float(p), "f_ext": float(f_ext), "gci_fine": float(fs * abs(e21 / f1) / (r21**p - 1)),
            "r21": r21, "r32": r32, "monotonic": bool(s > 0)}
