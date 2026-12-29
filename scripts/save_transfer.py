"""Refit the Phase 4 `transfer` model on all 100 training airfoils and save its weights.

    .venv/bin/python scripts/save_transfer.py --labels data/raw/hf_labels_L3.parquet --lf data/raw/mf/lf_e600.pt \
        --curves data/raw/mf/curves_test --out data/raw/mf/transfer --device cuda

Phase 4 kept predictions, not weights. This is a rebuild with the frozen settings, not a retune: each seed's predictions
must match its saved Phase 4 test predictions (median |dCd| <= 0.2 counts), or nothing is written for it. It compares
predictions with predictions and never looks at the test labels.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from airfoilnet.mf.curves import fit_budget, predict_frame
from airfoilnet.mf.data import FROZEN, KEY, load_hf
from airfoilnet.mf.surrogate import LFSurrogate

N = 100
MAX_MEDIAN_DCD = 0.2  # counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--lf", type=Path, required=True)
    p.add_argument("--curves", type=Path, required=True, help="run_curves.py --eval test output")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    hp = json.loads(FROZEN.read_text())
    if hashlib.sha256(a.lf.read_bytes()).hexdigest() != hp["lf_sha256"]:
        raise SystemExit("--lf is not the surrogate the settings were tuned with")
    pool, test = (load_hf(a.labels, part, hp["rule"]) for part in ("pool", "test"))
    lf = LFSurrogate.load(a.lf, a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(a.seeds):
        m = fit_budget("transfer", hp["hp"]["transfer"], lf, pool, N, seed, a.device)
        old = pd.read_parquet(a.curves / f"shard_transfer_n{N}_s{seed}.parquet")
        d = predict_frame(m, test).merge(old, on=KEY, suffixes=("", "_old"), validate="one_to_one")
        if len(d) != len(test):
            raise SystemExit("the saved predictions cover other points")
        dcd = np.abs(np.exp(d.lncd_mean) - np.exp(d.lncd_mean_old)) * 1e4
        ok = bool(dcd.median() <= MAX_MEDIAN_DCD)
        rows.append({"seed": seed, "ok": ok, "dcd_median": dcd.median(), "dcd_max": dcd.max(),
                     "dcl_max": (d.cl_mean - d.cl_mean_old).abs().max(), "dcm_max": (d.cm_mean - d.cm_mean_old).abs().max(),
                     "std_ratio_max": max((d[f"{y}_std"] / d[f"{y}_std_old"] - 1).abs().max() for y in ("cl", "lncd", "cm"))})
        print(rows[-1], flush=True)
        if ok:
            m.save(a.out / f"transfer_n{N}_s{seed}.pt")
    pd.DataFrame(rows).to_csv(a.out / "refit_check.csv", index=False)
    if not all(r["ok"] for r in rows):
        raise SystemExit("some refits do not reproduce the Phase 4 predictions")


if __name__ == "__main__":
    main()
