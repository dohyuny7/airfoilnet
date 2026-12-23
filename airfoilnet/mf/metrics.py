"""Phase 4 metrics: stall regimes, point and Cl_max errors, airfoil-level bootstrap, interval coverage, budget ratio.

Means and stds are in model units: Cl, ln Cd, Cm. Errors are reported in Cl, counts (and %) of Cd, and Cm.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

NEAR_SPAN = 4.0  # deg below the RANS Cl_max angle, as in Phase 2 (hf/vv.py)
POLAR = ["design_id", "re"]
ERR = ["dcl", "dcd", "dcd_pct", "dcm"]


def assign_regimes(df: pd.DataFrame) -> pd.Series:
    """attached / near_stall / post_stall per row, from each polar's RANS Cl_max angle.

    Every finite Cl locates the peak, usable or not; a polar with none gets "unknown".
    """
    out = pd.Series("unknown", index=df.index)
    for _, g in df.groupby(POLAR):
        cl = g.cl.where(np.isfinite(g.cl))
        if cl.notna().any():
            a = g.alpha[cl.idxmax()]
            out[g.index] = np.select([g.alpha > a, g.alpha >= a - NEAR_SPAN], ["post_stall", "near_stall"], "attached")
    return out


def point_errors(df: pd.DataFrame, mean: np.ndarray) -> pd.DataFrame:
    """Model minus RANS per row: dcl, dcd (counts), dcd_pct, dcm, with design_id, re, alpha."""
    cd = np.exp(mean[:, 1])
    return df[[*POLAR, "alpha"]].assign(dcl=mean[:, 0] - df.cl, dcd=1e4 * (cd - df.cd), dcd_pct=100 * (cd / df.cd - 1),
                                        dcm=mean[:, 2] - df.cm)


def summarize(err: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per group: point and airfoil counts, then <err>_mae and <err>_bias for each error column."""
    g = err.groupby(by)
    return pd.concat([g.size().rename("n"), g.design_id.nunique().rename("n_airfoils"),
                      err[ERR].abs().groupby([err[b] for b in by]).mean().add_suffix("_mae"),
                      g[ERR].mean().add_suffix("_bias")], axis=1)


def clmax_errors(df: pd.DataFrame, mean: np.ndarray) -> pd.DataFrame:
    """Per polar, over the rows given: errors in Cl_max and its angle. bracketed=False: RANS peak at the last alpha."""
    rows = []
    d = df.assign(m=mean[:, 0])
    for k, g in d.groupby(POLAR):
        i, j = g.cl.idxmax(), g.m.idxmax()
        rows.append({**dict(zip(POLAR, k)), "dclmax": g.m[j] - g.cl[i], "dalpha": g.alpha[j] - g.alpha[i],
                     "bracketed": bool(g.alpha[i] < g.alpha.max())})
    return pd.DataFrame(rows)


def cluster_bootstrap(err: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0, level: float = 0.95,
                      stat: str = "mae") -> tuple[float, float]:
    """Percentile interval of the pooled MAE ("mae") or mean ("mean") of col, resampling airfoils with replacement.

    For two models on the same points, pass their per-point |error| difference with stat="mean".
    """
    v = err[col].abs() if stat == "mae" else err[col]
    g = v.groupby(err.design_id).agg(["sum", "size"]).to_numpy(float)
    i = np.random.default_rng(seed).integers(len(g), size=(n_boot, len(g)))
    s = g[i].sum(1)
    lo, hi = np.quantile(s[:, 0] / s[:, 1], [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def coverage(y: np.ndarray, mean: np.ndarray, std: np.ndarray, level: float) -> np.ndarray:
    """Share of rows whose y lies in the central Gaussian interval, per output column."""
    return (np.abs(y - mean) <= norm.ppf((1 + level) / 2) * std).mean(0)


def budget_ratio(n: np.ndarray, base: np.ndarray, n_model: float, target: float) -> tuple[float, bool]:
    """(K, reached): baseline budget with error <= target, over n_model. Log-log interpolated at the first crossing.

    Never reached: K = max(n) / n_model with reached=False, i.e. "more than K".
    """
    n, base = np.asarray(n, float), np.asarray(base, float)
    hit = np.flatnonzero(base <= target)
    if not len(hit):
        return float(n[-1] / n_model), False
    i = hit[0]
    if i == 0:
        return float(n[0] / n_model), True
    t = np.log(base[i - 1] / target) / np.log(base[i - 1] / base[i])
    return float(np.exp(np.log(n[i - 1]) + t * np.log(n[i] / n[i - 1])) / n_model), True
