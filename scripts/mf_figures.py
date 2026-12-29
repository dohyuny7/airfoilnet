"""Learning-curve figures and error tables from mf_report.py's points.parquet.

    .venv/bin/python scripts/mf_figures.py --points data/raw/mf/report_test/points.parquet --out data/raw/mf/figures

|error| is averaged over seeds at each test point first; intervals then resample airfoils (95 %), never points.
Tables: mae.csv (every model, budget, regime), paired.csv (transfer against the no-RANS baselines, on shared points),
budget_ratio.csv (K: how many times more RANS airfoils the better RANS-only model needs to match transfer).
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from airfoilnet.mf.metrics import budget_ratio, cluster_bootstrap

PT = ["design_id", "re", "alpha"]
ERR = ["dcl", "dcd", "dcm"]
NAMED = {100000: "NACA 0012", 100001: "NACA 4412", 100002: "SD7037", 100003: "S809"}
NAMED_ID0 = 100000
RANS_ONLY = ("hf_nn", "hf_gp")
LABEL = {"transfer": "Transfer", "delta": "Delta", "cokriging": "Co-kriging", "hf_nn": "RANS-only net",
         "hf_gp": "RANS-only GP", "neuralfoil": "NeuralFoil", "xfoil_raw": "XFOIL", "xfoil_surrogate": "XFOIL surrogate"}
COLOR = {"transfer": "#257de0", "delta": "#f47230", "cokriging": "#00b894", "hf_nn": "#f2a600", "hf_gp": "#ee7fac"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
REGIMES = {"attached": "Attached", "near_stall": "Near stall (within 4° below Cl max)"}


def point_table(p: pd.DataFrame) -> pd.DataFrame:
    """|error| per test point and model, averaged over seeds: dcl, dcd (counts), dcm."""
    e = p.assign(dcl=(p.cl_mean - p.cl).abs(), dcd=1e4 * (np.exp(p.lncd_mean) - p.cd).abs(), dcm=(p.cm_mean - p.cm).abs())
    e = e[np.isfinite(e[ERR]).all(axis=1)]
    return e.groupby(["model", "n_airfoils", "regime", *PT])[ERR].mean().reset_index()


def _regime(e: pd.DataFrame, regime: str) -> pd.DataFrame:
    return e[e.regime.isin(["attached", "near_stall"])] if regime == "pre_stall" else e[e.regime == regime]


def mae_table(e: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in ("attached", "near_stall", "post_stall", "pre_stall"):
        for (m, n), g in _regime(e, r).groupby(["model", "n_airfoils"]):
            for c in ERR:
                lo, hi = cluster_bootstrap(g, c)
                rows.append({"regime": r, "err": c, "model": m, "n_airfoils": n, "n": len(g),
                             "n_scored_airfoils": g.design_id.nunique(), "mae": g[c].mean(), "median": g[c].median(),
                             "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def paired(e: pd.DataFrame, a: tuple, b: tuple, col: str, regime: str) -> dict:
    """MAE of a minus MAE of b over the points both answered; negative means a is better."""
    pick = lambda k: _regime(e[(e.model == k[0]) & (e.n_airfoils == k[1])], regime)[[*PT, col]]
    d = pick(a).merge(pick(b), on=PT, suffixes=("_a", "_b"))
    d["diff"] = d[f"{col}_a"] - d[f"{col}_b"]
    lo, hi = cluster_bootstrap(d, "diff", stat="mean")
    return {"regime": regime, "err": col, "a": a[0], "n_a": a[1], "b": b[0], "n": len(d), "mae_a": d[f"{col}_a"].mean(),
            "mae_b": d[f"{col}_b"].mean(), "diff": d["diff"].mean(), "lo": lo, "hi": hi}


def k_table(e: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """K per transfer budget against the better RANS-only model at each budget; reached=False reads "more than K"."""
    rows = []
    for r in ("attached", "near_stall", "pre_stall"):
        g = _regime(e[e.model.isin(["transfer", *RANS_ONLY])], r)
        s = g.groupby(["design_id", "model", "n_airfoils"])[col].agg(["sum", "size"]).unstack([1, 2])
        if s.empty:
            continue
        tot, cnt = s["sum"], s["size"]
        i = np.random.default_rng(seed).integers(len(s), size=(n_boot, len(s)))
        draws = [np.arange(len(s)), *i]
        mae = [tot.iloc[j].sum() / cnt.iloc[j].sum() for j in draws]

        def ratio(m, n):
            base = pd.concat([m[b] for b in RANS_ONLY], axis=1).min(axis=1).sort_index()
            return budget_ratio(base.index.to_numpy(), base.to_numpy(), n, m["transfer"][n])

        for n in sorted(tot["transfer"].columns):
            k = [ratio(m, n) for m in mae]
            lo, hi = np.quantile([v[0] for v in k[1:]], [0.025, 0.975])
            rows.append({"regime": r, "err": col, "n_airfoils": n, "k": k[0][0], "reached": k[0][1], "k_lo": lo,
                         "k_hi": hi, "share_reached": np.mean([v[1] for v in k[1:]])})
    return pd.DataFrame(rows)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, which="both", labelsize=9)


def _plain(axis, ticks):
    axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(matplotlib.ticker.NullLocator())


def fig_curves(t: pd.DataFrame, col: str, ylabel: str, title: str, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True)
    for ax, (r, name) in zip(axes, REGIMES.items()):
        d = t[(t.regime == r) & (t.err == col)]
        for m, c in COLOR.items():
            g = d[d.model == m].sort_values("n_airfoils")
            ax.fill_between(g.n_airfoils, g.lo, g.hi, color=c, alpha=0.12, lw=0)
            ax.plot(g.n_airfoils, g.mae, "-o", color=c, lw=2, ms=6, mec="white", mew=1, label=LABEL[m])
        for m, ls in (("neuralfoil", "--"), ("xfoil_raw", ":")):
            v = d[d.model == m].mae
            if len(v):
                ax.axhline(v.iloc[0], color=INK, lw=1.3, ls=ls, label=f"{LABEL[m]} (no RANS)")
        ax.set(xscale="log", yscale="log", title=name, xlabel="RANS training airfoils (7 points each)", ylabel=ylabel)
        ticks = [v for k in range(-4, 4) for v in (10.0**k, 2 * 10.0**k, 5 * 10.0**k)]
        _plain(ax.xaxis, sorted(d[d.n_airfoils > 0].n_airfoils.unique()))
        lim = ax.get_ylim()
        _plain(ax.yaxis, ticks)
        ax.set_ylim(lim)
        _style(ax)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.text(0.01, 0.075, "Bands: 95% interval from resampling test airfoils.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.09, 1, 0.98))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_calibration(p: pd.DataFrame, n: int, out: Path):
    """Observed against nominal coverage at budget n, before stall, one panel per output."""
    p = p[(p.n_airfoils == n) & p.regime.isin(["attached", "near_stall"])]
    truth = {"cl": p.cl, "lncd": np.log(p.cd), "cm": p.cm}
    lv = np.linspace(0.05, 0.99, 48)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharex=True, sharey=True)
    for ax, (y, name) in zip(axes, {"cl": "Cl", "lncd": "ln Cd", "cm": "Cm"}.items()):
        z = ((truth[y] - p[f"{y}_mean"]) / p[f"{y}_std"]).abs()
        ax.plot([0, 100], [0, 100], color=MUTED, lw=1.2, ls="--", label="Ideal")
        for m, c in COLOR.items():
            v = z[p.model == m].to_numpy()
            ax.plot(100 * lv, [100 * (v <= norm.ppf((1 + q) / 2)).mean() for q in lv], color=c, lw=2, label=LABEL[m])
        ax.set(title=name, xlabel="Stated interval (%)", xlim=(0, 100), ylim=(0, 100))
        _style(ax)
    axes[0].set_ylabel("Test points inside it (%)")
    fig.suptitle(f"Uncertainty calibration before stall, {n} RANS airfoils", x=0.01, ha="left", fontsize=13, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.text(0.01, 0.085, "Above the dashed line: intervals wider than needed.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 0.98))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_named(p: pd.DataFrame, n: int, out: Path):
    """Cl and Cd polars of the named airfoils at their highest Re: RANS, transfer (seed 0, 95 % band), XFOIL."""
    p = p[(p.design_id >= NAMED_ID0) & (p.seed == p.seed.min())]
    ids = sorted(p.design_id.unique())
    fig, axes = plt.subplots(2, len(ids), figsize=(3.1 * len(ids) + 0.6, 6.4), sharex=True, squeeze=False)
    for ax, i in zip(axes.T, ids):
        g = p[p.design_id == i]
        g = g[g.re == g.re.max()].sort_values("alpha")
        t, x = g[(g.model == "transfer") & (g.n_airfoils == n)], g[g.model == "xfoil_raw"]
        ax[0].fill_between(t.alpha, t.cl_mean - 1.96 * t.cl_std, t.cl_mean + 1.96 * t.cl_std, color=COLOR["transfer"], alpha=0.18, lw=0)
        ax[1].fill_between(t.alpha, 1e4 * np.exp(t.lncd_mean - 1.96 * t.lncd_std), 1e4 * np.exp(t.lncd_mean + 1.96 * t.lncd_std),
                           color=COLOR["transfer"], alpha=0.18, lw=0)
        for a, tr, tm, xm in ((ax[0], t.cl, t.cl_mean, x.cl_mean), (ax[1], 1e4 * t.cd, 1e4 * np.exp(t.lncd_mean), 1e4 * np.exp(x.lncd_mean))):
            a.plot(x.alpha, xm, color=COLOR["delta"], lw=2, ls="--", label="XFOIL (tripped)")
            a.plot(t.alpha, tm, color=COLOR["transfer"], lw=2, label="Transfer, 95% band")
            a.plot(t.alpha, tr, "o", color=INK, ms=5, label="RANS")
            _style(a)
        ax[0].set_title(f"{NAMED.get(i, i)}, Re {g.re.iloc[0] / 1e6:.2g}M", fontsize=10.5)
        ax[1].set(yscale="log", xlabel="α (deg)")
        lim = ax[1].get_ylim()
        _plain(ax[1].yaxis, [50, 100, 200, 500, 1000, 2000, 5000])
        ax[1].set_ylim(lim)
    axes[0, 0].set_ylabel("Cl")
    axes[1, 0].set_ylabel("Cd (counts, 1 count = 1e-4)")
    fig.suptitle(f"Named airfoils, never trained on ({n} RANS training airfoils)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--points", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(a.points)
    e = point_table(p[p.design_id < NAMED_ID0])
    n = int(e.n_airfoils.max())
    t = mae_table(e)
    pr = pd.DataFrame([paired(e, ("transfer", k), (b, 0), c, r) for r in ("attached", "near_stall", "pre_stall") for c in ERR
                       for b in ("neuralfoil", "xfoil_raw") for k in sorted(e[e.model == "transfer"].n_airfoils.unique())])
    k = pd.concat([k_table(e, c) for c in ERR])
    named = mae_table(point_table(p[p.design_id >= NAMED_ID0])) if (p.design_id >= NAMED_ID0).any() else None
    for f, d in (("mae", t), ("paired", pr), ("budget_ratio", k), ("mae_named", named)):
        if d is not None:
            d.to_csv(a.out / f"{f}.csv", index=False, float_format="%.5g")
    fig_curves(t, "dcd", "Mean |ΔCd| vs RANS (counts)", "Cd error on unseen airfoils", a.out / "learning_curve_cd.png")
    fig_curves(t, "dcl", "Mean |ΔCl| vs RANS", "Cl error on unseen airfoils", a.out / "learning_curve_cl.png")
    fig_curves(t, "dcm", "Mean |ΔCm| vs RANS", "Cm error on unseen airfoils", a.out / "learning_curve_cm.png")
    fig_calibration(p[p.design_id < NAMED_ID0], n, a.out / "calibration.png")
    if named is not None:
        fig_named(p, n, a.out / "named_polars.png")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(t[(t.regime == "pre_stall") & (t.err == "dcd")].to_string(index=False, float_format="%.4g"))
        print(pr[pr.err == "dcd"].to_string(index=False, float_format="%.4g"))
        print(k[k.err == "dcd"].to_string(index=False, float_format="%.4g"))


if __name__ == "__main__":
    main()
