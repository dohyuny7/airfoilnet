"""Diagnostic: how much of the near-stall Cd error comes from predicting stall at the wrong angle?

    .venv/bin/python scripts/stall_check.py --points data/raw/mf/report_test_flat/points.parquet --out docs/figures/phase4/flat

Each predicted polar is slid along alpha by its own stall-angle error, d = alpha_stall(model) - alpha_stall(RANS), so both
stall at the same angle: Cd is read at alpha + d. The stall angle is the vertex of the parabola through the Cl peak and
its two neighbours. A polar counts only if both peaks are bracketed, and a point only if alpha + d is inside the polar;
before and after use the same points. Two references: `permuted`, the shifts dealt out to the wrong polars (what a shift
does by chance), and `best`, the shift that minimises each polar's near-stall ln Cd error (the most any shift can do).
Nothing here selects or changes a model.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from airfoilnet.mf.metrics import cluster_bootstrap

NAMED_ID0 = 100000
POLAR = ["design_id", "re"]
SHIFTS = np.linspace(-4, 4, 161)


def stall_angle(alpha: np.ndarray, cl: np.ndarray) -> float:
    """Alpha of the Cl peak from a parabola through it and its neighbours; NaN if the peak is the first or last point."""
    i = int(np.argmax(cl))
    if i in (0, len(cl) - 1):
        return np.nan
    a, b, _ = np.polyfit(alpha[i - 1:i + 2] - alpha[i], cl[i - 1:i + 2], 2)
    return float(alpha[i] - b / (2 * a)) if a < 0 else float(alpha[i])


def shift_points(p: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """(near-stall points with |dCd| in counts before / after / permuted / best, counts) for one model and budget."""
    polars = []
    for k, g in p.groupby(["seed", *POLAR]):
        g = g.sort_values("alpha")
        a = g.alpha.to_numpy()
        d = stall_angle(a, g.cl_mean.to_numpy()) - stall_angle(a, g.cl.to_numpy()) if len(g) > 2 else np.nan
        polars.append((k, g, d))
    kept = [v for v in polars if np.isfinite(v[2])]
    rng, rows = np.random.default_rng(seed), []
    perm = rng.permutation([v[2] for v in kept])
    for (k, g, d), wrong in zip(kept, perm):
        a, near = g.alpha.to_numpy(), g[g.regime == "near_stall"]
        f = PchipInterpolator(a, g.lncd_mean.to_numpy(), extrapolate=False)
        x, y = near.alpha.to_numpy(), np.log(near.cd.to_numpy())
        sse = [np.mean((f(x + s) - y) ** 2) for s in SHIFTS]  # NaN when a point would leave the polar
        best = SHIFTS[np.nanargmin(sse)] if np.isfinite(sse).any() else np.nan
        err = {n: 1e4 * np.abs(np.exp(f(x + s)) - near.cd.to_numpy()) for n, s in
               (("before", 0.0), ("after", d), ("permuted", wrong), ("best", best))}
        rows.append(near[[*POLAR, "alpha"]].assign(seed=k[0], shift=d, **err))
    r = pd.concat(rows, ignore_index=True)
    ok = r[["before", "after", "permuted", "best"]].notna().all(axis=1)
    info = {"polars": len(polars), "polars_kept": len(kept), "points_near": int((p.regime == "near_stall").sum()),
            "points_kept": int(ok.sum()), "abs_shift_mean": float(np.mean([abs(v[2]) for v in kept])),
            "shift_mean": float(np.mean([v[2] for v in kept]))}
    return r[ok].reset_index(drop=True), info


def summary(r: pd.DataFrame) -> dict:
    """Seed-averaged means and the drop from before to each shift, with 95 % intervals over airfoils."""
    m = r.groupby([*POLAR, "alpha"])[["before", "after", "permuted", "best"]].mean().reset_index()
    out = {"n_points": len(m), "n_airfoils": m.design_id.nunique(), "before": m.before.mean(),
           "before_median": m.before.median(), "after_median": m.after.median()}
    for c in ("after", "permuted", "best"):
        lo, hi = cluster_bootstrap(m.assign(d=m.before - m[c]), "d", stat="mean")
        out |= {c: m[c].mean(), f"drop_{c}": (m.before - m[c]).mean(), f"drop_{c}_lo": lo, f"drop_{c}_hi": hi}
    return out | {"drop_after_pct": 100 * out["drop_after"] / out["before"]}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--points", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    p = pd.read_parquet(a.points)
    p = p[np.isfinite(p[["cl_mean", "lncd_mean"]]).all(axis=1)]
    n = int(p.n_airfoils.max())
    rows = []
    for group, g in (("random", p[p.design_id < NAMED_ID0]), ("named", p[p.design_id >= NAMED_ID0])):
        for m, k in (("transfer", n), ("neuralfoil", 0), ("xfoil_surrogate", 0)):
            r, info = shift_points(g[(g.model == m) & (g.n_airfoils == k)])
            rows.append({"group": group, "model": m, "n_airfoils": k, **info, **summary(r)})
    t = pd.DataFrame(rows)
    t.to_csv(a.out / "stall_check.csv", index=False, float_format="%.5g")
    print(t.set_index(["group", "model"]).T.to_string(float_format="{:.4g}".format))


if __name__ == "__main__":
    main()
