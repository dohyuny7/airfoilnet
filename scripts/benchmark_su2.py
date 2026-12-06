"""SU2 wall-time benchmark (Phase 2, Task 5). Resumable; raw output in data/raw/hf_benchmark/ (git-ignored).

    nohup caffeinate -is .venv/bin/python scripts/benchmark_su2.py --stage all --pidfile data/raw/hf_benchmark.pid \
        > data/raw/hf_benchmark.log 2>&1 &
Stages: smoke (L1, 2 cases); A config comparison on 12 L2 cases; B L2 (72) + L3 (24) at the winning config;
C warm vs cold alpha sweeps. Every (design, Re, alpha) is its own single-alpha case so that jobs stay busy.
Stage wall times (stages.json) are only exact for a stage run in one go; per-case wall_s is always exact.
"""
import argparse
import glob
import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from airfoilnet.geometry.cst import cst_coords
from airfoilnet.hf.pipeline import build_hf_dataset

OUT = Path("data/raw/hf_benchmark")
REYS = [1e6, 6e6]
ALPHAS = [0, 4, 8, 12, 14, 16]
CONFIGS = [(1, 9), (3, 3), (9, 1)]


def pick_designs(seed=0):
    """Training designs, seeded: [cambered, plain, cambered, plain, plain, plain]."""
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob("data/raw/lf_tripped/shard_*.parquet")))
    df = df[df.split == "train"].drop_duplicates("design_id").sample(frac=1, random_state=seed)
    cols = [f"c{k}" for k in range(14)]

    def camber(r):
        c = r[cols].to_numpy(float)
        x = cst_coords(c[:7], c[7:])
        return np.abs(x[:161][::-1, 1] + x[160:, 1]).max() / 2  # cosine x is shared by both surfaces

    df = df.assign(camber=df.apply(camber, axis=1)).head(60)
    cam, plain = df[df.camber > 0.02].head(2), df[df.camber <= 0.02].head(4)
    d = pd.concat([cam.iloc[[0]], plain.iloc[[0]], cam.iloc[[1]], plain.iloc[[1, 2, 3]]])
    return d[["design_id", "split", *cols, "camber"]].reset_index(drop=True)


def cases(designs, alphas, res, tag=""):
    rows = [{**d.drop("camber").to_dict(), "case_key": f"d{int(d.design_id)}_re{re:g}_a{a:g}{tag}", "re": re,
             "alphas": [float(a)]} for _, d in designs.iterrows() for re in res for a in alphas]
    return pd.DataFrame(rows)


def run(name, cs, level, ranks, jobs, warm=False):
    d = OUT / f"{name}_L{level}_r{ranks}j{jobs}{'_warm' if warm else ''}"
    t0 = time.time()
    build_hf_dataset(cs, d, level, ranks, jobs, stop="residual", warm=warm)
    st = json.loads((OUT / "stages.json").read_text()) if (OUT / "stages.json").exists() else {}
    st[d.name] = {"n_cases": len(cs), "wall_s": time.time() - t0}
    (OUT / "stages.json").write_text(json.dumps(st, indent=1))
    return d


def winner():
    st = json.loads((OUT / "stages.json").read_text())
    best = max((k for k in st if k.startswith("A_")), key=lambda k: st[k]["n_cases"] / st[k]["wall_s"])
    r, j = best.split("_r")[1].split("j")
    return int(r), int(j), best


def aggregate():
    frames = []
    for d in sorted(OUT.glob("[ABC]_L*")):
        stage, lvl, cfg, *w = d.name.split("_")
        for f in d.glob("shard_*.parquet"):
            frames.append(pd.read_parquet(f).assign(stage=stage, ranks=int(cfg[1:].split("j")[0]),
                                                    jobs=int(cfg.split("j")[1]), warm=bool(w), dir=d.name,
                                                    case_key=f.stem[6:]))
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(OUT / "results.parquet")
    st = json.loads((OUT / "stages.json").read_text())
    for k, v in st.items():
        if k.startswith(("smoke", "S_")):
            continue
        s = df[df.dir == k]
        print(f"{k:24s} {v['n_cases']:3d} polars  {v['wall_s'] / 60:7.1f} min  {3600 * v['n_cases'] / v['wall_s']:6.1f}/h "
              f"{s.status.value_counts().to_dict()}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["smoke", "A", "B", "C", "all", "report"], default="all")
    p.add_argument("--pidfile", type=Path)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.pidfile:
        a.pidfile.write_text(str(os.getpid()))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    des = pick_designs()
    des.to_csv(OUT / "designs.csv", index=False)
    if a.stage == "smoke":
        run("S", cases(des.iloc[[0]], [0, 4], [1e6]), 1, 1, 2)
    if a.stage in ("A", "all"):
        for r, j in CONFIGS:
            run("A", cases(des.iloc[:2], [0, 8, 14], REYS), 2, r, j)
    if a.stage in ("B", "C", "all"):
        r, j, best = winner()
        logging.info("winning config: %d ranks x %d jobs (%s)", r, j, best)
    if a.stage in ("B", "all"):
        dB = OUT / f"B_L2_r{r}j{j}"
        dB.mkdir(exist_ok=True)
        for f in (OUT / best).glob("shard_*.parquet"):  # reuse A's identical cases
            shutil.copy(f, dB / f.name)
        run("B", cases(des, ALPHAS, REYS), 2, r, j)
        run("B", cases(des.iloc[:2], ALPHAS, REYS), 3, r, j)
    if a.stage in ("C", "all"):
        cam = des.iloc[[0, 2]]
        for warm in (True, False):
            cs = cases(cam, [], [6e6], "_warm" if warm else "_cold")
            cs["alphas"] = [list(np.arange(0.0, 17.0, 2.0))] * len(cs)
            cs["case_key"] = [f"d{int(i)}_re6e+06_sweep" for i in cs.design_id]
            run("C", cs, 2, r, j, warm)
    if a.stage != "smoke":
        aggregate()


if __name__ == "__main__":
    main()
