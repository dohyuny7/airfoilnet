#!/bin/bash
# Full LF runs, tripped then free, same designs. Resumable: re-running skips finished shards.
# Launch detached: nohup caffeinate -is bash scripts/run_full_lf.sh >> data/raw/full_lf.log 2>&1 & echo $! > data/raw/full_lf.pid
set -e
cd "$(dirname "$0")/.."
N=10000
PY=.venv/bin/python
$PY scripts/build_lf_dataset.py --n-designs $N --transition tripped --out data/raw/lf_tripped
mkdir -p data/raw/lf_free
cp -n data/raw/lf_tripped/designs.npy data/raw/lf_free/designs.npy
$PY scripts/build_lf_dataset.py --n-designs $N --transition free --out data/raw/lf_free
echo "FULL RUN DONE $(date)"
