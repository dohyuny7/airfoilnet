"""Validation error metrics (Phase 2, Task 7): source curve vs reference at the reference's alphas."""
import numpy as np
import pandas as pd


def clmax(df: pd.DataFrame) -> tuple[float, float]:
    """(max cl, alpha of it) over finite points."""
    d = df.dropna(subset=["cl"])
    i = d.cl.idxmax()
    return float(d.cl[i]), float(d.alpha[i])


def curve_errors(src: pd.DataFrame, ref: pd.DataFrame, amax: float = 10.0, near_span: float = 4.0) -> dict:
    """Mean (src - ref) per coefficient over ref points with alpha <= amax, and over `near`: ref points within
    near_span deg below the ref's Cl_max alpha, up to and including it. The src curve is linearly interpolated at
    the ref alphas; ref points outside the src alpha range are skipped. Cd in counts (1e4), Cl/Cm absolute.
    Keys: <col>_lo, <col>_near, n_lo, n_near (NaN when no point)."""
    s = src.dropna(subset=["alpha"]).sort_values("alpha")
    a_stall = ref.alpha[ref.cl.idxmax()]
    out = {}
    for tag, m in (("lo", ref.alpha <= amax), ("near", (ref.alpha >= a_stall - near_span) & (ref.alpha <= a_stall))):
        r = ref[m & (ref.alpha >= s.alpha.min()) & (ref.alpha <= s.alpha.max())]
        out[f"n_{tag}"] = len(r)
        for c, k in (("cl", 1), ("cd", 1e4), ("cm", 1)):
            if c not in r or c not in s:
                continue
            ok = r[c].notna()
            ss = s.dropna(subset=[c])
            out[f"{c}_{tag}"] = (k * (np.interp(r.alpha[ok], ss.alpha, ss[c]) - r[c][ok])).mean() if ok.any() and len(ss) else np.nan
    return out
