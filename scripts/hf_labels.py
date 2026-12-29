"""Build the Phase 4 RANS label table (airfoilnet.mf.data label rule) from finished shards. Read-only on the run.

    .venv/bin/python scripts/hf_labels.py --hf data/raw/hf_phase3_L3_10k \
        --work data/raw/hf_phase3_L3_10k/work data/raw/hf_phase3_L3/work --out data/raw/hf_labels_L3.parquet

Needs the run's history.csv files, so run it on the machine that holds them. Safe while the run is going.
"""
import argparse
from pathlib import Path

from airfoilnet.mf.data import build_labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--work", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    df = build_labels(a.hf, a.work)
    df.to_parquet(a.out, index=False)
    lost = ~df.converged & ~df.flat
    print(f"{len(df)} points: {df.converged.sum()} converged, {df.flat.sum()} flat, {lost.sum()} unusable")
    print(f"unconverged points without a matching history: {(~df.converged & df.cl_half.isna()).sum()}")


if __name__ == "__main__":
    main()
