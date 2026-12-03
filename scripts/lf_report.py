"""LF dataset report: python scripts/lf_report.py TRIPPED_DIR FREE_DIR FIG_DIR"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from airfoilnet.geometry.cst import max_thickness
from airfoilnet.geometry.named import NAMED, load_named
from airfoilnet.lf.dataset import load_lf_dataset
from airfoilnet.lf.xfoil import run_polar

MODES = ("tripped", "free")
RE_EDGES = np.logspace(0, np.log10(6), 4) * 1e6  # 3 equal log bins over 1e6..6e6
RE_EDGES[-1] *= 1.0001


def conv_vs_alpha(dfs, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, m in zip(axs, MODES):
        d = dfs[m]
        b = np.digitize(d.re, RE_EDGES) - 1
        for k in range(3):
            g = d[b == k].groupby("alpha").converged.mean()
            ax.plot(g.index, 100 * g.values, marker="o", ms=3, label=f"Re {RE_EDGES[k]:.1e}-{RE_EDGES[k+1]:.1e}")
        ax.set(title=m, xlabel="alpha (deg)", ylim=(0, 102))
        ax.legend(fontsize=7)
    axs[0].set_ylabel("converged (%)")
    fig.tight_layout()
    fig.savefig(out / "convergence_vs_alpha.png", dpi=130)
    plt.close(fig)


def suspect_vs_alpha(dfs, out):
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in MODES:
        d = dfs[m]
        g = d[d.converged].groupby("alpha").suspect.mean()  # share of converged points flagged
        ax.plot(g.index, 100 * g.values, marker="o", ms=3, label=m)
    ax.set(xlabel="alpha (deg)", ylabel="suspect (% of converged)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "suspect_vs_alpha.png", dpi=130)
    plt.close(fig)


def thickness_hist(dfs, out):
    d = next(iter(dfs.values())).drop_duplicates("design_id")
    tc = [max_thickness(r[:7], r[7:]) for r in d[[f"c{k}" for k in range(14)]].to_numpy()]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(tc, bins=40)
    ax.set(xlabel="t/c", ylabel="designs")
    fig.tight_layout()
    fig.savefig(out / "thickness_hist.png", dpi=130)
    plt.close(fig)


def named_polars(alphas, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    slopes = {}
    for name, col in zip(NAMED, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        for m, ls in zip(MODES, ("-", "--")):
            p = run_polar(load_named(name), 3e6, alphas, m)
            axs[0].plot(p.alpha, p.cl, ls, color=col, label=f"{name} {m}")
            axs[1].plot(p.cd * 1e4, p.cl, ls, color=col)
            q = p[p.converged & ~p.suspect & p.alpha.between(0, 6)]
            slopes[(name, m)] = np.polyfit(q.alpha, q.cl, 1)[0] if len(q) > 2 else np.nan
    axs[0].set(xlabel="alpha (deg)", ylabel="Cl")
    axs[1].set(xlabel="Cd (counts)", ylabel="Cl")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "named_polars.png", dpi=130)
    plt.close(fig)
    return slopes


def cd_difference(dfs, out, seed=0):
    t, f = (dfs[m][dfs[m].converged & ~dfs[m].suspect].set_index(["design_id", "re", "alpha"]) for m in MODES)
    both = t.cd.dropna().index.intersection(f.cd.dropna().index)
    keys = both.droplevel("alpha").unique()
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i in rng.choice(len(keys), 3, replace=False):
        k = keys[i]
        idx = [j for j in both if j[:2] == k]
        a = np.array([j[2] for j in idx])
        ax.plot(a, 1e4 * (f.cd.loc[idx].to_numpy() - t.cd.loc[idx].to_numpy()), marker="o", ms=3,
                label=f"design {k[0]}, Re {k[1]:.1e}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="alpha (deg)", ylabel="Cd(free) - Cd(tripped) (counts)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "cd_free_minus_tripped.png", dpi=130)
    plt.close(fig)


def free_examples(d, out, seed=0):
    """4 random free-mode polars (with some flagged point), suspect points circled in red."""
    g = d.groupby(["design_id", "re"]).suspect.any()
    keys = g[g].index.to_numpy()
    rng = np.random.default_rng(seed)
    if not len(keys):
        return
    pick = keys[rng.choice(len(keys), min(4, len(keys)), replace=False)] if len(keys) else []
    fig, axs = plt.subplots(len(pick), 4, figsize=(15, 3 * len(pick)), squeeze=False)
    for row, (i, re) in zip(axs, pick):
        p = d[(d.design_id == i) & (d.re == re)].sort_values("alpha")
        sp = p[p.suspect]
        for ax, (cols, lab) in zip(row, ((["cl"], "Cl"), (["cd"], "Cd (counts)"), (["cm"], "Cm"),
                                         (["xtr_top", "xtr_bot"], "x_tr/c (top, bot)"))):
            for c in cols:
                k = 1e4 if c == "cd" else 1
                ax.plot(p.alpha, p[c] * k, "-o", ms=3, label=c)
                ax.plot(sp.alpha, sp[c] * k, "o", mfc="none", mec="r", ms=10)
            ax.set(xlabel="alpha (deg)", ylabel=lab)
        row[0].set_title(f"free: design {i}, Re {re:.2e}", fontsize=8, loc="left")
        row[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "free_suspect_examples.png", dpi=130)
    plt.close(fig)


def main():
    tdir, fdir, out = map(Path, sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    dfs = {"tripped": load_lf_dataset(tdir), "free": load_lf_dataset(fdir)}
    alphas = np.sort(dfs["tripped"].alpha.unique())
    conv_vs_alpha(dfs, out)
    suspect_vs_alpha(dfs, out)
    thickness_hist(dfs, out)
    cd_difference(dfs, out)
    free_examples(dfs["free"], out)
    slopes = named_polars(alphas, out)
    print(f"{'mode':8} {'points':>9} {'conv %':>7} {'conv% a<=12':>11} {'suspect % (of conv)':>19} "
          f"{'usable %':>8}  designs per split")
    for m, d in dfs.items():
        sp = d.drop_duplicates("design_id").split.value_counts().to_dict()
        c = d.converged
        print(f"{m:8} {len(d):9d} {100*c.mean():7.1f} {100*d[d.alpha <= 12].converged.mean():11.1f} "
              f"{100*d.suspect[c].mean():19.1f} {100*(c & ~d.suspect).mean():8.1f}  {sp}")
    print("named-airfoil Cl-alpha slope, 0..6 deg, Re=3e6 (per deg):")
    for (n, m), s in slopes.items():
        print(f"  {n:9} {m:8} {s:.4f}")


if __name__ == "__main__":
    main()
