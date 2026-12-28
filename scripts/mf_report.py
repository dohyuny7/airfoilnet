"""Score learning-curve predictions (run_curves.py) and the no-RANS baselines, and write the Phase 4 tables.

    .venv/bin/python scripts/mf_report.py --curves data/raw/mf/curves_test --labels data/raw/hf_labels_L3.parquet \
        --lf data/raw/mf/lf_surrogate.pt --lf-dir data/raw/lf_tripped --out docs/figures/phase4

Tables (CSV): errors (model x budget x regime; `pre_stall` = attached + near_stall is the headline), clmax, coverage.
Values are means over seeds; *_sd is the spread between seeds. Every model is scored on the same usable points; raw
XFOIL has no answer where it did not converge, so its n is smaller. Named airfoils are kept apart from random ones.
points.parquet holds every scored prediction with its RANS label; mf_figures.py needs nothing else.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from airfoilnet.mf.baselines import neuralfoil, raw_xfoil
from airfoilnet.mf.data import KEY, Y, load_hf, targets
from airfoilnet.mf.metrics import ERR, assign_regimes, clmax_errors, coverage, point_errors
from airfoilnet.mf.surrogate import LFSurrogate

NAMED_ID0 = 100000  # make_hf_cases.py
LEVELS = (0.5, 0.8, 0.95)


def score_one(df: pd.DataFrame, mean: np.ndarray, std: np.ndarray | None) -> tuple[pd.DataFrame, dict, list]:
    """(errors by regime, Cl_max row, coverage rows) of one prediction set on usable points."""
    ok = np.isfinite(mean).all(1)
    df, mean, std = df[ok].reset_index(drop=True), mean[ok], None if std is None else std[ok]
    e = point_errors(df, mean).assign(regime=df.regime)
    pre = e[e.regime.isin(["attached", "near_stall"])].assign(regime="pre_stall")
    g = pd.concat([e, pre]).groupby("regime")
    err = pd.concat([g.size().rename("n"), g.design_id.nunique().rename("n_scored_airfoils"),
                     g[ERR].agg(lambda s: s.abs().mean()).add_suffix("_mae"),
                     g[ERR].agg(lambda s: s.abs().median()).add_suffix("_median"),
                     g[ERR].mean().add_suffix("_bias")], axis=1).reset_index()
    c = clmax_errors(df, mean)
    c = c[c.bracketed]
    peak = {"n_polars": len(c), "dclmax_mae": c.dclmax.abs().mean(), "dclmax_bias": c.dclmax.mean(),
            "dalpha_mae": c.dalpha.abs().mean()}
    cov = []
    if std is not None:
        y, m = targets(df), (df.regime != "post_stall").to_numpy()
        for lv in LEVELS:
            cov.append({"level": lv, **dict(zip(Y, coverage(y[m], mean[m], std[m], lv)))})
    return err, peak, cov


def over_seeds(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = rows.drop(columns="seed").groupby(by)
    return g.mean().join(g.std(ddof=1).drop(columns=["n", "n_scored_airfoils", "n_polars"], errors="ignore")
                         .add_suffix("_sd")).reset_index()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--curves", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--lf", type=Path, required=True)
    p.add_argument("--lf-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    meta = json.loads((a.curves / "meta.json").read_text())
    hf = load_hf(a.labels, "test" if meta["eval"] == "test" else "pool", meta["rule"])
    hf["regime"] = assign_regimes(hf)
    lf = LFSurrogate.load(a.lf, a.device)
    base = {"xfoil_surrogate": lf.predict(hf), "xfoil_raw": raw_xfoil(hf, a.lf_dir), "neuralfoil": neuralfoil(hf)}
    base = {k: hf[KEY].join(pd.DataFrame(v, columns=[f"{y}_mean" for y in Y])) for k, v in base.items()}
    curves = pd.concat([pd.read_parquet(f) for f in sorted(a.curves.glob("shard_*.parquet"))], ignore_index=True)
    out, scored = {"errors": [], "clmax": [], "coverage": []}, []

    def add(name, n, seed, pred, points):
        d = points.merge(pred, on=KEY, how="left", validate="one_to_one")
        std = d[[f"{y}_std" for y in Y]].to_numpy() if f"{Y[0]}_std" in d else None
        mean = d[[f"{y}_mean" for y in Y]].to_numpy()
        scored.append(d[[*KEY, "regime", "cl", "cd", "cm", *[c for c in d if c.endswith(("_mean", "_std"))]]].assign(
            model=name, n_airfoils=n, seed=seed))
        for group, m in (("random", d.design_id < NAMED_ID0), ("named", d.design_id >= NAMED_ID0)):
            if not m.any():
                continue
            err, peak, cov = score_one(d[m], mean[m], None if std is None else std[m])
            tag = {"model": name, "n_airfoils": n, "group": group, "seed": seed}
            out["errors"].append(err.assign(**tag))
            out["clmax"].append(pd.DataFrame([peak | tag]))
            if cov:
                out["coverage"].append(pd.DataFrame(cov).assign(**tag))

    for seed, s in curves.groupby("seed"):
        points = hf[hf.usable].merge(s[KEY].drop_duplicates(), on=KEY)  # what this seed held out
        for name, pred in base.items():
            add(name, 0, seed, pred, points)
        for (name, n), pred in s.groupby(["model", "n_airfoils"]):
            add(name, n, seed, pred[[*KEY, *[f"{y}_{t}" for t in ("mean", "std") for y in Y]]], points)
    a.out.mkdir(parents=True, exist_ok=True)
    pd.concat(scored, ignore_index=True).to_parquet(a.out / "points.parquet", index=False)
    keys = {"errors": ["group", "regime"], "clmax": ["group"], "coverage": ["group", "level"]}
    tab = {k: over_seeds(pd.concat(v), [*keys[k], "model", "n_airfoils"]) for k, v in out.items()}
    for k, t in tab.items():
        t.to_csv(a.out / f"{k}.csv", index=False, float_format="%.5g")
    e = tab["errors"]
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        for r in ("attached", "near_stall", "post_stall", "pre_stall"):
            for c in ("dcd_mae", "dcd_median", "dcl_mae", "dcm_mae"):
                t = e[(e.group == "random") & (e.regime == r)].pivot(index="model", columns="n_airfoils", values=c)
                print(f"\n{r} {c}\n{t.to_string(float_format='%.4g')}")
        print("\nclmax\n", tab["clmax"].to_string(float_format="%.4g"))
        print("\ncoverage\n", tab["coverage"].to_string(float_format="%.3g"))


if __name__ == "__main__":
    main()
