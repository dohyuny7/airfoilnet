"""Build the Phase 3 HF cases table (spec 7.4) from the Phase 1 LF designs.

    .venv/bin/python scripts/make_hf_cases.py --lf data/raw/lf_tripped --out data/hf_cases_phase3_points.parquet

Training pool: N_TRAIN designs from the LF train+val splits, picked by greedy maximin in standardized CST space
(space-filling; the stall-concentrated second batch needs a model and comes later). One polar per design at one of
its three LF Reynolds numbers (so every HF point has an XFOIL partner at the same Re), 7 alphas stratified over
-4..18 deg on the LF integer grid.
Test set: N_TEST designs from the LF test split (same maximin), plus the named airfoils (CST fits), full sweeps of
TEST_ALPHAS at two Re: the lowest and highest of the design's LF Re (named: 1e6 and 6e6).
Order = run priority: a first tier (half the training pool, half the test designs, named) so a partial run is usable,
then the rest.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from airfoilnet.geometry.cst import fit_cst
from airfoilnet.geometry.named import load_named
from airfoilnet.lf.dataset import load_lf_dataset

N_TRAIN, N_TEST = 100, 20
TRAIN_N_ALPHA = 7
LF_ALPHAS = np.arange(-4.0, 19.0)
TEST_ALPHAS = [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0]
NAMED = ["naca0012", "naca4412", "sd7037", "s809"]
NAMED_RE = [1e6, 6e6]
NAMED_ID0 = 100000
C = [f"c{k}" for k in range(14)]


def maximin(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of n rows of x chosen by greedy farthest-point sampling (standardized), random first point."""
    z = (x - x.mean(0)) / x.std(0)
    idx = [int(rng.integers(len(z)))]
    d = np.linalg.norm(z - z[idx[0]], axis=1)
    for _ in range(n - 1):
        idx.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(z - z[idx[-1]], axis=1))
    return np.array(idx)


def stratified_alphas(rng: np.random.Generator, n: int = TRAIN_N_ALPHA) -> list[float]:
    """One alpha from each of n equal-count bins of the LF grid."""
    return sorted(float(rng.choice(b)) for b in np.array_split(LF_ALPHAS, n))


def build(lf: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    des = lf.groupby("design_id").agg({**{c: "first" for c in C}, "split": "first"}).reset_index()
    res = lf.groupby("design_id").re.unique()
    rows = []
    pool = des[des.split.isin(["train", "val"])].reset_index(drop=True)
    for k, i in enumerate(maximin(pool[C].to_numpy(), N_TRAIN, rng)):
        d = pool.iloc[i]
        re = float(rng.choice(np.sort(res[d.design_id])))
        rows.append({"tier": 1 if k < N_TRAIN // 2 else 2, "role": "train_pool", **d.to_dict(), "re": re,
                     "alphas": stratified_alphas(rng)})
    test = des[des.split == "test"].reset_index(drop=True)
    for k, i in enumerate(maximin(test[C].to_numpy(), N_TEST, rng)):
        d = test.iloc[i]
        r = np.sort(res[d.design_id])
        for re in (r[0], r[-1]):
            rows.append({"tier": 1 if k < N_TEST // 2 else 2, "role": "test", **d.to_dict(), "re": float(re),
                         "alphas": TEST_ALPHAS})
    for j, name in enumerate(NAMED):
        up, lo = fit_cst(load_named(name))
        cst = dict(zip(C, np.concatenate([up, lo])))
        for re in NAMED_RE:
            rows.append({"tier": 1, "role": f"named_{name}", "design_id": NAMED_ID0 + j, "split": "test", **cst,
                         "re": re, "alphas": TEST_ALPHAS})
    df = pd.DataFrame(rows)
    df["design_id"] = df.design_id.astype(int)
    # one row per point: shards are per row, so a stopped run loses only the points in flight, not whole polars
    df = df.explode("alphas")
    df["case_key"] = [f"d{r.design_id}_re{r.re:.0f}_a{r.alphas:g}" for r in df.itertuples()]
    df["alphas"] = df.alphas.map(lambda a: [a])
    df = df.sort_values("tier", kind="stable").reset_index(drop=True)
    return df[["case_key", "design_id", "split", "role", "tier", *C, "re", "alphas"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    df = build(load_lf_dataset(a.lf), a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(df.groupby("role").size().to_string())
    print(f"{len(df.groupby(['design_id', 're']))} polars, {len(df)} points")


if __name__ == "__main__":
    main()
