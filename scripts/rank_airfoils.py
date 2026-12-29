"""Phase 5 ranking test from saved Phase 4 predictions: no training, no solver runs.

    .venv/bin/python scripts/rank_airfoils.py --points data/raw/mf/report_test_flat/points.parquet \
        --out docs/figures/phase5

--points: mf_report.py's points.parquet (usable RANS test points with every model's prediction). Rules are fixed in
docs/superpowers/plans/2026-12-29-phase5-design-demo.md. transfer: each seed is scored alone, then averaged.
Writes polars.csv (J per airfoil, Re and case), ranking.csv, differences.csv, sensitivity.csv and two figures.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from airfoilnet.mf.ranking import CASES, bootstrap_mean, design_j, pair_table

NAMED_ID0 = 100000
BUDGET = 100  # training airfoils of the transfer model
LABEL = {"xfoil_raw": "XFOIL", "neuralfoil": "NeuralFoil", "transfer": "Transfer"}
COLOR = {"xfoil_raw": "#8a5cd6", "neuralfoil": "#f47230", "transfer": "#257de0"}
TITLE = {"cruise": "Cruise: mean Cd at Cl 0.4, 0.6, 0.8", "higher_lift": "Higher lift: mean Cd at Cl 0.8, 1.0, 1.2"}
CLOSE = 5.0  # counts: pairs nearer than this in RANS are also reported alone


def polar_table(p: pd.DataFrame) -> pd.DataFrame:
    """One row per case, airfoil and Re: j (RANS) and one J column per model and seed ("transfer:3")."""
    p = p[(p.design_id < NAMED_ID0) & p.model.isin(LABEL)]
    p = p[(p.model != "transfer") | (p.n_airfoils == BUDGET)]
    first = p.seed.min()  # the no-RANS models repeat for every seed
    p = p[(p.model == "transfer") | (p.seed == first)]
    rows = []
    for (d, re), g in p.groupby(["design_id", "re"]):
        for case, t in CASES.items():
            row = {"case": case, "design_id": d, "re": re}
            for (m, s), q in g.groupby(["model", "seed"]):
                row.setdefault("j", design_j(q.alpha, q.cl, q.cd, t))
                row[f"{m}:{s}" if m == "transfer" else m] = design_j(q.alpha, q.cl_mean, np.exp(q.lncd_mean), t)
            rows.append(row)
    return pd.DataFrame(rows)


def score(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(ranking per case and model, transfer minus each reference, pair table)."""
    seeds = [c for c in t if c.startswith("transfer:")]
    runs = {"xfoil_raw": ["xfoil_raw"], "neuralfoil": ["neuralfoil"], "transfer": seeds}
    rank, diff, all_pairs = [], [], []
    for case, g in t.groupby("case"):
        has = g[g.j.notna()]
        ok = has.dropna(subset=["xfoil_raw", "neuralfoil", *seeds])
        pairs = pair_table(ok, ["xfoil_raw", "neuralfoil", *seeds])
        for m, c in runs.items():
            for v in ("wrong", "loss"):
                pairs[f"{v}_{m}"] = pairs[[f"{v}_{k}" for k in c]].mean(axis=1)
            e = ok[c].sub(ok.j, axis=0).abs().to_numpy()
            near = pairs.gap < CLOSE
            lo, hi = bootstrap_mean(pairs, pairs[f"wrong_{m}"])
            rank.append({"case": case, "model": m, "n_polars": len(ok), "n_airfoils": ok.design_id.nunique(),
                         "n_rans": len(has), "n_no_answer": int(has[c].isna().any(axis=1).sum()), "j_mae": e.mean(),
                         "j_median": np.median(e, axis=0).mean(), "n_pairs": len(pairs),
                         "wrong_pct": 100 * pairs[f"wrong_{m}"].mean(), "wrong_lo": 100 * lo, "wrong_hi": 100 * hi,
                         "n_close": int(near.sum()), "wrong_close_pct": 100 * pairs[f"wrong_{m}"][near].mean(),
                         "loss_counts": pairs[f"loss_{m}"].mean()})
        for b in ("xfoil_raw", "neuralfoil"):
            for v, k in (("wrong", 100), ("loss", 1)):
                d = k * (pairs[f"{v}_transfer"] - pairs[f"{v}_{b}"])
                lo, hi = bootstrap_mean(pairs, d)
                diff.append({"case": case, "minus": b, "metric": "wrong_pct" if v == "wrong" else "loss_counts",
                             "diff": d.mean(), "lo": lo, "hi": hi, "clear": bool(lo > 0 or hi < 0)})
        all_pairs.append(pairs.assign(case=case))
    return pd.DataFrame(rank), pd.DataFrame(diff), pd.concat(all_pairs, ignore_index=True)


def sensitivity(t: pd.DataFrame) -> pd.DataFrame:
    """Added after scoring: each transfer seed against each reference on every polar those two answer, then averaged
    over seeds. The main rule drops a polar for everyone when one seed has no answer there."""
    seeds, rows = [c for c in t if c.startswith("transfer:")], []
    for case, g in t[t.j.notna()].groupby("case"):
        for b in ("xfoil_raw", "neuralfoil"):
            for s in seeds:
                q = g.dropna(subset=[s, b])
                p = pair_table(q, [s, b])
                rows.append({"case": case, "reference": b, "n_pairs": len(p),
                             **{f"{k}_{n}": v for k, c in (("transfer", s), ("reference", b)) for n, v in (
                                 ("wrong_pct", 100 * p[f"wrong_{c}"].mean()), ("loss_counts", p[f"loss_{c}"].mean()),
                                 ("j_mae", (q[c] - q.j).abs().mean()))}})
    return pd.DataFrame(rows).groupby(["case", "reference"]).mean().reset_index()


def figures(t: pd.DataFrame, rank: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    seeds = [c for c in t if c.startswith("transfer:")]
    t = t.assign(transfer=t[seeds].mean(axis=1, skipna=False)).dropna(subset=["j", *LABEL])
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.4), constrained_layout=True)
    for a, case in zip(ax, CASES):
        g = t[t.case == case]
        lim = [0.95 * g[["j", *LABEL]].min().min(), 1.05 * g[["j", *LABEL]].max().max()]
        a.plot(lim, lim, color="#999999", lw=1)
        for m, mk in zip(LABEL, "s^o"):
            a.scatter(g.j, g[m], s=22, marker=mk, color=COLOR[m], alpha=0.75, lw=0, label=LABEL[m])
        a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, aspect="equal", title=TITLE[case],
              xlabel="RANS mean Cd (counts)", ylabel="Predicted mean Cd (counts)")
        for x in (a.xaxis, a.yaxis):
            ticks = [v for v in (80, 100, 120, 150, 200, 300, 400) if lim[0] <= v <= lim[1]]
            x.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            x.set_major_formatter("{x:.0f}")
            x.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].legend(frameon=False)
    fig.savefig(out / "design_drag.png", dpi=180)
    fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
    for k, m in enumerate(LABEL):
        r = rank[rank.model == m].set_index("case").loc[list(CASES)]
        x = np.arange(2) + (k - 1) * 0.25
        ax.bar(x, r.wrong_pct, 0.22, color=COLOR[m], label=LABEL[m])
        ax.errorbar(x, r.wrong_pct, [r.wrong_pct - r.wrong_lo, r.wrong_hi - r.wrong_pct], fmt="none", ecolor="#191919",
                    lw=1, capsize=3)
    ax.set(xticks=[0, 1], xticklabels=["Cruise", "Higher lift"], ylabel="Airfoil pairs ranked wrongly (%)",
           title="Bars: 95 % interval from resampling airfoils")
    ax.legend(frameon=False)
    fig.savefig(out / "wrong_pairs.png", dpi=180)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--points", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t = polar_table(pd.read_parquet(a.points))
    rank, diff, _ = score(t)
    for n, d in (("polars", t), ("ranking", rank), ("differences", diff), ("sensitivity", sensitivity(t))):
        d.to_csv(a.out / f"{n}.csv", index=False, float_format="%.5g")
    figures(t, rank, a.out)
    print(rank.round(2).to_string(), "\n\n", diff.round(2).to_string())


if __name__ == "__main__":
    main()
