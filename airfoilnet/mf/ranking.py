"""Phase 5: does a model rank airfoils by design drag the way RANS does?

J is the mean Cd (counts) at fixed target Cl values, read off a polar up to its first Cl peak. Pairs are two different
airfoils at similar Re. A pair is wrong for a model when it puts the higher-drag airfoil first; a tie counts half.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

CASES = {"cruise": (0.4, 0.6, 0.8), "higher_lift": (0.8, 1.0, 1.2)}
MAX_GAP = 2.0  # deg, the coarsest alpha spacing of the test sweeps


def design_j(alpha, cl, cd, targets, max_gap: float = MAX_GAP) -> float:
    """Mean Cd in counts at the target Cl values; NaN if they are not covered before the first Cl peak.

    Missing (NaN) points are dropped. An alpha gap above max_gap between the points around the targets also gives NaN.
    """
    alpha, cl, cd = (np.asarray(v, float) for v in (alpha, cl, cd))
    ok = np.isfinite(cl) & np.isfinite(cd)
    order = np.argsort(alpha[ok])
    alpha, cl, cd = alpha[ok][order], cl[ok][order], cd[ok][order]
    drop = np.flatnonzero(np.diff(cl) <= 0)
    n = drop[0] + 1 if len(drop) else len(cl)
    alpha, cl, cd = alpha[:n], cl[:n], cd[:n]
    lo, hi = min(targets), max(targets)
    if n < 2 or cl[0] > lo or cl[-1] < hi:
        return np.nan
    i, j = np.searchsorted(cl, lo, "right") - 1, np.searchsorted(cl, hi, "left")
    if np.diff(alpha[i:j + 1]).max() > max_gap + 1e-9:
        return np.nan
    return float(1e4 * PchipInterpolator(cl, cd)(targets).mean())


def pair_table(polars: pd.DataFrame, models: list[str], re_ratio: float = 1.25) -> pd.DataFrame:
    """One row per pair of different airfoils with Re within re_ratio: id_a, id_b, gap (RANS counts), wrong_<m>,
    loss_<m> (RANS counts given up by following the model; half the gap for a tie).

    polars: design_id, re, j (RANS) and one J column per model, all finite.
    """
    p = polars.reset_index(drop=True)
    a, b = np.triu_indices(len(p), 1)
    i, r, j = p.design_id.to_numpy(), p.re.to_numpy(float), p.j.to_numpy(float)
    keep = (i[a] != i[b]) & (np.maximum(r[a], r[b]) <= re_ratio * np.minimum(r[a], r[b]))
    a, b = a[keep], b[keep]
    d = j[a] - j[b]
    out = pd.DataFrame({"id_a": i[a], "id_b": i[b], "gap": np.abs(d)})
    for m in models:
        v = p[m].to_numpy(float)
        s = np.sign(d) * np.sign(v[a] - v[b])
        out[f"wrong_{m}"] = np.where(d == 0, 0.5, (1 - s) / 2)
        out[f"loss_{m}"] = out[f"wrong_{m}"] * out.gap
    return out


def bootstrap_mean(pairs: pd.DataFrame, value: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % percentile interval of the pair mean of value, resampling airfoils. A pair weighs the product of its two
    airfoils' draw counts, so an airfoil drawn twice is never paired with its own copy."""
    ids, k = np.unique(pairs[["id_a", "id_b"]].to_numpy(), return_inverse=True)
    k, value = k.reshape(-1, 2), np.asarray(value, float)
    w = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot)
    w = w[:, k[:, 0]] * w[:, k[:, 1]]
    s = w.sum(1)
    return tuple(float(q) for q in np.quantile((w @ value)[s > 0] / s[s > 0], [0.025, 0.975]))
