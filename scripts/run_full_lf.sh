#!/bin/bash
# Full LF runs, tripped then free, same designs. Resumable: re-running skips finished shards.
# Launch detached: nohup caffeinate -is bash scripts/run_full_lf.sh >> data/raw/full_lf.log 2>&1 & echo $! > data/raw/full_lf.pid
set -e
cd "$(dirname "$0")/.."
PIDF=data/raw/full_lf.pid
# refuse a second instance (the launcher writes the PID file right after starting this script)
if [ -f "$PIDF" ] && kill -0 "$(cat $PIDF)" 2>/dev/null && [ "$(cat $PIDF)" != "$$" ] && pgrep -f build_lf_dataset >/dev/null; then
  echo "already running (PID $(cat $PIDF)); refusing to start"; exit 1
fi
N=10000
PY=.venv/bin/python
$PY scripts/build_lf_dataset.py --n-designs $N --transition tripped --out data/raw/lf_tripped
mkdir -p data/raw/lf_free
[ -f data/raw/lf_free/designs.npy ] || cp data/raw/lf_tripped/designs.npy data/raw/lf_free/
$PY scripts/build_lf_dataset.py --n-designs $N --transition free --out data/raw/lf_free
echo "FULL RUN DONE $(date)"
