"""Build the LF (XFOIL) dataset: python scripts/build_lf_dataset.py --n-designs 10000 --transition tripped --out data/raw/lf_tripped"""
import argparse
import logging
from pathlib import Path

import numpy as np

from airfoilnet.geometry.sampling import sample_designs
from airfoilnet.lf.dataset import build_lf_dataset

p = argparse.ArgumentParser()
p.add_argument("--n-designs", type=int, default=10000)
p.add_argument("--re-per-design", type=int, default=3)
p.add_argument("--transition", choices=["tripped", "free"], required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--workers", type=int, default=9)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--shard-size", type=int, default=200)
a = p.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
a.out.mkdir(parents=True, exist_ok=True)
f = a.out / "designs.npy"
designs = np.load(f) if f.exists() else sample_designs(a.n_designs, a.seed)
if not f.exists():
    np.save(f, designs)
alphas = np.arange(-4, 18.1, 1.0)  # 23 points
build_lf_dataset(designs, a.re_per_design, alphas, a.transition, a.out, a.workers, a.seed, a.shard_size)
