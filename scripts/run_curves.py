"""Learning curves: fit every model on every budget and seed, and save its predictions (scored by mf_report.py).

    .venv/bin/python scripts/run_curves.py --labels data/raw/hf_labels_L3.parquet --lf data/raw/mf/lf_surrogate.pt \
        --hp configs/model_settings.json --out data/raw/mf/curves_test --eval test --device cuda

--eval dev holds out --n-dev pool airfoils instead of the test set (development, partial RANS data).
--eval test needs the committed settings file. Resumable: finished fits are skipped; other inputs are refused.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from airfoilnet.lf.dataset import check_meta, write_shard
from airfoilnet.mf.curves import BUDGETS, dev_split, fit_budget, predict_frame
from airfoilnet.mf.data import FROZEN, load_hf
from airfoilnet.mf.models import MODELS
from airfoilnet.mf.surrogate import LFSurrogate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--lf", type=Path, required=True)
    p.add_argument("--hp", type=Path, help="tune.py output; default settings when omitted (dev only)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--eval", choices=["dev", "test"], default="dev")
    p.add_argument("--n-dev", type=int, default=20)
    p.add_argument("--rule", choices=["flat", "strict"], default="flat")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.eval == "test" and (a.hp is None or a.hp.resolve() != FROZEN.resolve()):
        raise SystemExit(f"--eval test runs with --hp {FROZEN} only")
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest() if f else None
    hp = json.loads(a.hp.read_text()) if a.hp else {"hp": {}}
    if hp.get("lf_sha256") not in (None, sha(a.lf)):
        raise SystemExit("--lf is not the surrogate the settings were tuned with")
    pool = load_hf(a.labels, "pool", a.rule)
    test = load_hf(a.labels, "test", a.rule) if a.eval == "test" else None
    a.out.mkdir(parents=True, exist_ok=True)
    check_meta(a.out, {"labels": sha(a.labels), "lf": sha(a.lf), "hp": sha(a.hp), "eval": a.eval, "rule": a.rule,
                       "n_dev": a.n_dev if a.eval == "dev" else None})
    lf, t0 = LFSurrogate.load(a.lf, a.device), time.time()
    for seed in range(a.seeds):
        fit, held = (pool, test) if a.eval == "test" else dev_split(pool, a.n_dev, seed)
        for n in a.budgets:
            if n > fit.design_id.nunique():
                continue
            for name in a.models:
                f = a.out / f"shard_{name}_n{n}_s{seed}.parquet"
                if f.exists():
                    continue
                m = fit_budget(name, hp["hp"].get(name, {}), lf, fit, n, seed, a.device)
                write_shard(predict_frame(m, held).assign(model=name, n_airfoils=n, seed=seed), f)
                print(f"{time.time() - t0:6.0f} s {f.stem}", flush=True)


if __name__ == "__main__":
    main()
