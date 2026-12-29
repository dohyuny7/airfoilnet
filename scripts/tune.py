"""Hyperparameter search on the RANS training pool only (5-fold CV by airfoil), then write the frozen settings.

    .venv/bin/python scripts/tune.py --labels data/raw/hf_labels_L3.parquet --lf data/raw/mf/lf_surrogate.pt \
        --out configs/model_settings.json --device cuda

Committing --out opens the test lock (airfoilnet.mf.data). The script refuses an incomplete pool unless --partial is
given, and --partial cannot write to the lock file.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from airfoilnet.mf.curves import SPACE, cv_score, sample_hp
from airfoilnet.mf.data import FROZEN, load_hf
from airfoilnet.mf.surrogate import LFSurrogate

N_POOL = 700  # points of the full training pool


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--lf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--rule", choices=["flat", "strict"], default="flat")
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    pool = load_hf(a.labels, "pool", a.rule)
    if a.partial and a.out.resolve() == FROZEN.resolve():
        raise SystemExit("--partial must not write the lock file")
    if len(pool) != N_POOL and not a.partial:
        raise SystemExit(f"pool has {len(pool)} of {N_POOL} points; wait for the run or pass --partial")
    lf = LFSurrogate.load(a.lf, a.device)
    best, trials, t0 = {}, [], time.time()
    for name in SPACE:
        for hp in sample_hp(name, a.trials, 0):
            trials.append({"model": name, "hp": hp, **cv_score(name, hp, lf, pool, a.device)})
            print(f"{time.time() - t0:6.0f} s {name:9} {trials[-1]['score']:.4f} {hp}", flush=True)
        best[name] = min((t for t in trials if t["model"] == name), key=lambda t: t["score"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({
        "hp": {k: v["hp"] for k, v in best.items()}, "score": {k: v["score"] for k, v in best.items()},
        "rule": a.rule, "n_pool": len(pool), "lf_sha256": hashlib.sha256(a.lf.read_bytes()).hexdigest(),
        "trials": trials}, indent=1))


if __name__ == "__main__":
    main()
