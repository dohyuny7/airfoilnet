"""The three README and report figures, from files committed in the repo: no training, no solver runs, no torch.

    .venv/bin/python scripts/portfolio_figures.py

method_comparison.png, learning_curve.png: docs/figures/phase4/flat/mae.csv (made by mf_figures.py).
example_polar.png: models/phase4_transfer_n100_s0.parquet and data/hf_labels_L3.parquet; the XFOIL surrogate runs from
web/data. The polar is picked by rule, not by eye: the middle one of the 40 random test polars, ranked by pre-stall Cd
error.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from airfoilnet.geometry.cst import cst_coords
from airfoilnet.mf.data import C, KEY, features, load_hf
from airfoilnet.mf.metrics import assign_regimes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "portfolio"
NAMED_ID0 = 100000
INK, MUTED, GRID, REST = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
COLOR = {"transfer": "#257de0", "delta": "#f47230", "cokriging": "#00b894", "hf_nn": "#f2a600", "hf_gp": "#ee7fac"}
LABEL = {"transfer": "Transfer (XFOIL + RANS)", "delta": "Delta (XFOIL + RANS)", "cokriging": "Co-kriging (XFOIL + RANS)",
         "hf_nn": "Network (RANS only)", "hf_gp": "Gaussian process (RANS only)", "neuralfoil": "NeuralFoil (no RANS)",
         "xfoil_raw": "XFOIL (no RANS)"}


def pre_stall_cd(mae: pd.DataFrame) -> pd.DataFrame:
    return mae[(mae.regime == "pre_stall") & (mae.err == "dcd") & mae.model.isin(LABEL)]


def xfoil_surrogate(df: pd.DataFrame, data: Path = ROOT / "web" / "data") -> np.ndarray:
    """(n, 3) Cl, ln Cd, Cm: ensemble mean of the surrogate packed by export_web.py (half precision)."""
    nets, raw, at = json.loads((data / "model.json").read_text())["nets"], np.fromfile(data / "weights.bin", "<f2"), 0
    layers = {}
    for name, d in nets.items():
        s = d["shape"]
        sizes, layers[name] = [s["n_in"], *[s["width"]] * s["depth"], s["n_out"]], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            for shape in ((s["members"], a, b), (s["members"], 1, b)):
                layers[name].append(raw[at:at + np.prod(shape)].reshape(shape).astype(float))
                at += np.prod(shape)
    assert at == len(raw), "weights.bin does not match model.json"
    x, wb = features(df), layers["xfoil"]
    for i in range(0, len(wb), 2):
        x = x @ wb[i] + wb[i + 1]
        if i < len(wb) - 2:
            x = x / (1 + np.exp(-x))  # SiLU
    return x.mean(0) * nets["xfoil"]["scale"] + nets["xfoil"]["shift"]


def middle_polar(d: pd.DataFrame) -> tuple[int, float]:
    """(design_id, re) of the middle polar by mean pre-stall |dCd|; the higher-error one of the two middle polars."""
    e = (np.exp(d.lncd_mean) - d.cd).abs()[d.regime.isin(["attached", "near_stall"])]
    e = e.groupby([d.design_id, d.re]).mean().sort_values()
    return e.index[len(e) // 2]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, which="both", length=0)


def _plain(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())


def _title(fig, title, sub):
    fig.text(0.015, 0.975, title, fontsize=13, color=INK, va="top", weight="bold")
    fig.text(0.015, 0.915, sub, fontsize=9.5, color=MUTED, va="top")


def fig_methods(t: pd.DataFrame, out: Path):
    g = t[t.n_airfoils.isin([0, 100])].sort_values("mae", ascending=False)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    y = np.arange(len(g))
    ax.barh(y, g.mae, 0.56, color=[COLOR["transfer"] if m == "transfer" else REST for m in g.model])
    ax.errorbar(g.mae, y, xerr=[g.mae - g.lo, g.hi - g.mae], fmt="none", ecolor=INK, lw=1.1, capsize=3)
    for i, r in enumerate(g.itertuples()):
        ax.text(r.hi + 1.2, i, f"{r.mae:.1f}", va="center", color=INK, fontsize=10.5,
                weight="bold" if r.model == "transfer" else "normal")
    ax.set(yticks=y, xlim=(0, 70), xlabel="Mean |ΔCd| against RANS before stall (counts, 1 count = 1e-4)")
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    _style(ax)
    ax.set_yticklabels([LABEL[m] for m in g.model], color=INK, fontsize=10)
    _title(fig, "Drag error on 20 airfoils no model has seen",
           "RANS-trained models use 100 airfoils. Whiskers: 95% interval from resampling test airfoils.")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_curve(t: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for k, (m, c) in enumerate(reversed(COLOR.items())):
        g = t[t.model == m].sort_values("n_airfoils")
        if m == "transfer":
            x = g.n_airfoils
            ax.fill_between(x, g.lo, g.hi, color=c, alpha=0.15, lw=0)
        else:
            x = g.n_airfoils * 1.025 ** (k - 1.5)  # side by side, so the whiskers stay readable
            ax.errorbar(x, g.mae, [g.mae - g.lo, g.hi - g.mae], fmt="none", ecolor=c, lw=1, alpha=0.7)
        ax.plot(x, g.mae, "-o", color=c, lw=2.6 if m == "transfer" else 1.8, ms=7, mec="white", mew=1.2, label=LABEL[m],
                zorder=4 if m == "transfer" else 3)
    for m, name in (("neuralfoil", "NeuralFoil"), ("xfoil_raw", "XFOIL")):
        v = t[t.model == m].mae.iloc[0]
        ax.axhline(v, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=2)
        ax.text(118, v, f"{name} {v:.1f}", va="center", fontsize=9.5, color=INK)
    end = t[(t.model == "transfer") & (t.n_airfoils == 100)].mae.iloc[0]
    ax.text(118, end, f"Transfer {end:.1f}", va="center", fontsize=9.5, color=INK, weight="bold")
    ax.set(xscale="log", yscale="log", xlim=(3.6, 112), ylim=(5, 160), xlabel="RANS training airfoils (7 points each)",
           ylabel="Mean |ΔCd| before stall (counts)")
    _plain(ax.xaxis, sorted(t[t.n_airfoils > 0].n_airfoils.unique()))
    _plain(ax.yaxis, [5, 10, 20, 50, 100])
    ax.grid(True, color=GRID, lw=0.8)
    _style(ax)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False, fontsize=9)
    _title(fig, "How much RANS data each method needs",
           "20 unseen airfoils, 10 seeds. Band and whiskers: 95% interval from resampling test airfoils.")
    fig.tight_layout(rect=(0, 0.1, 1, 0.9))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_polar(g: pd.DataFrame, out: Path):
    g = g.sort_values("alpha")
    x, blue = xfoil_surrogate(g), COLOR["transfer"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9))
    cl, cd = g.cl_mean, 1e4 * np.exp(g.lncd_mean)
    band = lambda y, s: (y - 1.96 * s, y + 1.96 * s)
    axes[0].fill_between(g.alpha, *band(cl, g.cl_std), color=blue, alpha=0.18, lw=0)
    axes[1].fill_between(g.alpha, *(1e4 * np.exp(v) for v in band(g.lncd_mean, g.lncd_std)), color=blue, alpha=0.18, lw=0)
    for ax, truth, model, xf in ((axes[0], g.cl, cl, x[:, 0]), (axes[1], 1e4 * g.cd, cd, 1e4 * np.exp(x[:, 1]))):
        ax.plot(g.alpha, xf, color=COLOR["delta"], lw=2, ls=(0, (5, 3)), label="XFOIL surrogate (before fine-tuning)")
        ax.plot(g.alpha, model, color=blue, lw=2.4, label="Transfer, with 95% band")
        ax.plot(g.alpha, truth, "o", color=INK, ms=6, mec="white", mew=1, label="RANS (never shown to the model)", zorder=5)
        ax.set_xlabel("α (deg)")
        ax.grid(True, color=GRID, lw=0.8)
        _style(ax)
    axes[0].set_ylabel("Cl")
    axes[1].set(ylabel="Cd (counts, 1 count = 1e-4)", yscale="log")
    lim = axes[1].get_ylim()
    _plain(axes[1].yaxis, [50, 100, 200, 500, 1000, 2000])
    axes[1].set_ylim(lim)
    c = g[C].iloc[0].to_numpy(float)
    xy = cst_coords(c[:7], c[7:])
    a = axes[0].inset_axes([0.5, 0.04, 0.48, 0.2])
    a.fill(xy[:, 0], xy[:, 1], color="#dddddd", ec=INK, lw=1)
    a.set_aspect("equal")
    a.axis("off")
    _title(fig, f"A typical unseen airfoil at Re {g.re.iloc[0] / 1e6:.1f}M",
           "The middle one of the 40 random test polars, ranked by drag error before stall.")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.89))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = pre_stall_cd(pd.read_csv(ROOT / "docs" / "figures" / "phase4" / "flat" / "mae.csv"))
    fig_methods(t, OUT / "method_comparison.png")
    fig_curve(t, OUT / "learning_curve.png")
    d = load_hf(ROOT / "data" / "hf_labels_L3.parquet", "test")
    d = d.assign(regime=assign_regimes(d))[d.usable & (d.design_id < NAMED_ID0)]
    d = d.merge(pd.read_parquet(ROOT / "models" / "phase4_transfer_n100_s0.parquet"), on=KEY, validate="one_to_one")
    did, re = middle_polar(d)
    print(f"example polar: airfoil {did}, Re {re:.4g}")
    fig_polar(d[(d.design_id == did) & (d.re == re)], OUT / "example_polar.png")


if __name__ == "__main__":
    main()
