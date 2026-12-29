"""Build an HF (SU2 SA) dataset.

    nohup caffeinate -is .venv/bin/python scripts/run_hf.py --cases cases.parquet --out data/raw/hf_L2 \
        --level 2 --ranks 1 --jobs 9 --pidfile data/raw/hf_L2.pid > hf_L2.log 2>&1 &
    kill $(cat data/raw/hf_L2.pid)   # stop: SIGTERM to python (not caffeinate), which takes SU2 down with it

cases.parquet: case_key, design_id, c0..c13, re, alphas (list), and optionally split (else assign_splits).
Resumable: rerun the same command; finished cases (shard_<case_key>.parquet) are skipped. ranks x jobs <= 9.
Chunking: cases_sha256 pins the whole cases table, so give each chunk its own --out or pass the full table every time.
Defaults: cold starts and residual stop (cheapest measured); --warm / --stop coeffs to change.
"""
import argparse
import logging
from pathlib import Path

import pandas as pd

from airfoilnet.geometry.sampling import assign_splits
from airfoilnet.hf.pipeline import build_hf_dataset, write_pidfile


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--stop", choices=["residual", "coeffs"], default="residual")
    p.add_argument("--warm", action="store_true", help="restart each alpha from its converged neighbour")
    p.add_argument("--pidfile", type=Path, help="write this process's PID here (kill it, not a wrapper)")
    p.add_argument("--seed", type=int, default=0, help="split seed when the cases file has no split column")
    a = p.parse_args()
    if a.pidfile:
        write_pidfile(a.pidfile)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cases = pd.read_parquet(a.cases)
    if "split" not in cases:
        cases["split"] = assign_splits(cases.design_id.to_numpy(), a.seed)
    build_hf_dataset(cases, a.out, a.level, a.ranks, a.jobs, a.max_iter, a.stop, a.warm)


if __name__ == "__main__":  # spawn-safe: workers re-import this module without running main()
    main()
