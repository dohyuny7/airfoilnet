#!/bin/bash
# Full LF runs, tripped then free, same designs. Resumable: re-running skips finished shards.
# Launch detached: nohup caffeinate -is bash scripts/run_full_lf.sh >> data/raw/full_lf.log 2>&1 &
# The script takes the lock data/raw/full_lf.lock (mkdir is atomic) and writes its own PID to data/raw/full_lf.pid.
# NOTE: the run started before this lock existed (old script, PID 82493) holds no lock: it must finish or be
# killed before this version is launched, or two runs will write the same shards.
set -e
cd "$(dirname "$0")/.."
LOCK=data/raw/full_lf.lock
mkdir -p data/raw
mkdir "$LOCK" 2>/dev/null || { echo "already running (lock $LOCK exists; remove it only if no run is alive)"; exit 1; }
trap 'rmdir "$LOCK"' EXIT
# Stop the whole tree: TERM the python child (it terminates its pool workers and their xfoils) and wait for it.
stop() { [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null && wait "$CHILD" 2>/dev/null; exit "$1"; }
trap 'stop 143' TERM
trap 'stop 130' INT
CHILD=
echo $$ > data/raw/full_lf.pid
N=10000
PY=.venv/bin/python
$PY scripts/build_lf_dataset.py --n-designs $N --transition tripped --out data/raw/lf_tripped & CHILD=$!; wait $CHILD
mkdir -p data/raw/lf_free
[ -f data/raw/lf_free/designs.npy ] || cp data/raw/lf_tripped/designs.npy data/raw/lf_free/
$PY scripts/build_lf_dataset.py --n-designs $N --transition free --out data/raw/lf_free & CHILD=$!; wait $CHILD
echo "FULL RUN DONE $(date)"
