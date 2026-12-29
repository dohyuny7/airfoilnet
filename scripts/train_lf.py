"""Train the XFOIL surrogate (Phase 4, low-fidelity level) and report its error on unseen airfoils.

    .venv/bin/python scripts/train_lf.py --lf data/raw/lf_tripped --cases data/hf_cases_phase3.parquet \
        --out data/raw/mf/lf_surrogate.pt --device cuda

The RANS training-pool airfoils (role train_pool in --cases) are left out of training and validation, so the surrogate
is as wrong on them as on any new airfoil. Scores: XFOIL test-split airfoils (no RANS data involved), written next to
--out as .json. Target: median |dCd| <= 1 count at alpha <= 10.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from airfoilnet.mf.data import load_lf
from airfoilnet.mf.metrics import point_errors
from airfoilnet.mf.surrogate import LFSurrogate


def score(df: pd.DataFrame, mean: np.ndarray) -> dict:
    e = point_errors(df, mean)
    out = {}
    for tag, m in (("a<=10", e.alpha <= 10), ("a>10", e.alpha > 10)):
        a = e.loc[m, ["dcl", "dcd", "dcd_pct", "dcm"]]
        out[tag] = {"n": int(m.sum())} | {f"{c}_{k}": float(v) for c in a for k, v in (
            ("median", a[c].abs().median()), ("mae", a[c].abs().mean()), ("p95", a[c].abs().quantile(0.95)),
            ("bias", a[c].mean()))}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lf", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=8192)
    a = p.parse_args()
    cases = pd.read_parquet(a.cases)
    pool = cases.design_id[cases.role == "train_pool"].unique()
    df = load_lf(a.lf, exclude_ids=pool)
    train, val, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    print(f"excluded {len(pool)} RANS pool airfoils; points train/val/test: {len(train)}/{len(val)}/{len(test)}", flush=True)
    t0 = time.time()
    log = lambda ep, best: ep % 20 == 0 and print(
        f"epoch {ep}: best val MAE (std units) {best.mean().item():.5f}, {time.time() - t0:.0f} s", flush=True)
    lf = LFSurrogate(a.device, a.members, a.width, a.depth).fit(train, val, a.epochs, a.lr, a.batch, log=log)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    lf.save(a.out)
    settings = {k: v for k, v in vars(a).items() if not isinstance(v, Path)}
    res = {"settings": settings, "train_s": time.time() - t0, "val": score(val, lf.predict(val)),
           "test": score(test, lf.predict(test))}
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
