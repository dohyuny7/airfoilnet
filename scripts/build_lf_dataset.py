"""Build the LF (XFOIL) dataset: python scripts/build_lf_dataset.py --n-designs 10000 --transition tripped --out data/raw/lf_tripped"""
import argparse
import logging
import os
from pathlib import Path

import numpy as np

from airfoilnet.geometry.sampling import sample_designs
from airfoilnet.lf.dataset import build_lf_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-designs", type=int, default=10000)
    p.add_argument("--re-per-design", type=int, default=3)
    p.add_argument("--transition", choices=["tripped", "free"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard-size", type=int, default=200)
    p.add_argument("--alphas", type=float, nargs="+", default=[float(a) for a in range(-4, 19)])  # 23 points
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / "designs.npy"
    if f.exists():
        designs = np.load(f)
        if len(designs) != a.n_designs:
            raise SystemExit(f"{f} has {len(designs)} designs, --n-designs is {a.n_designs}")
    else:
        designs = sample_designs(a.n_designs, a.seed)
        tmp = a.out / "designs.tmp.npy"  # np.save appends .npy unless the name already ends in it
        np.save(tmp, designs)
        os.replace(tmp, f)
    build_lf_dataset(designs, a.re_per_design, np.array(a.alphas), a.transition, a.out, a.workers, a.seed,
                     a.shard_size)


if __name__ == "__main__":
    main()
