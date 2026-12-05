"""Parallel, resumable low-fidelity (XFOIL) dataset builder. One parquet shard per block of design ids."""
import json
import logging
import multiprocessing as mp
import os
import signal
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from airfoilnet.geometry.cst import cst_coords
from airfoilnet.geometry.sampling import assign_splits
from airfoilnet.lf.xfoil import run_polar
from airfoilnet.tools import xfoil_path

log = logging.getLogger(__name__)
RE_RANGE = (1e6, 6e6)
MAX_ERRORED_FRAC = 0.5  # refuse to write a shard when more of its polars than this errored (broken environment)
POLAR_COLS = ["cl", "cd", "cdp", "cm", "xtr_top", "xtr_bot"]


def _re_values(design_id: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, design_id])
    return 10 ** rng.uniform(np.log10(RE_RANGE[0]), np.log10(RE_RANGE[1]), n)


def _die(signum, frame):
    raise SystemExit(128 + signum)


def _worker_init():
    """Parent owns Ctrl-C; SIGTERM (pool.terminate) unwinds so run_polar's finally kills its xfoil child."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, _die)


def check_meta(out_dir: Path, meta: dict) -> None:
    """Resume guard: write meta.json on the first run, refuse to resume a directory built with other parameters."""
    mf = Path(out_dir) / "meta.json"
    if mf.exists():
        old = json.loads(mf.read_text())
        if old != meta:
            raise ValueError(f"{mf} does not match this run (resume needs identical parameters): "
                             f"existing={old} requested={meta}")
    else:
        tmp = mf.with_name(mf.name + ".tmp")
        tmp.write_text(json.dumps(meta))
        os.replace(tmp, mf)


def write_shard(df: pd.DataFrame, final: Path) -> None:
    """Atomic: a killed write leaves only *.parquet.tmp, which loaders and the resume check ignore."""
    tmp = final.with_name(final.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, final)


def _polar_task(args):
    """Returns (polar DataFrame, seconds). A worker exception becomes an all-NaN, unconverged polar."""
    design, re, alphas, transition = args
    t0 = time.time()
    try:
        df = run_polar(cst_coords(design[:7], design[7:]), re, alphas, transition)
    except Exception:
        log.exception("polar failed (re=%.4g); emitting NaN rows", re)
        df = pd.DataFrame({"alpha": alphas, **{c: np.nan for c in POLAR_COLS}, "converged": False, "suspect": False})
        df.attrs["errored"] = True
    return df, time.time() - t0


def _shard_frame(designs, ids, res, alphas, transition, results, seed):
    parts = []
    for (i, re), (pol, _) in zip(((i, re) for i in ids for re in res[i]), results):
        pol = pol.copy()
        pol.insert(0, "re", re)
        pol.insert(0, "design_id", i)
        parts.append(pol)
    df = pd.concat(parts, ignore_index=True)
    df.insert(1, "split", assign_splits(df.design_id.to_numpy(), seed))
    for k in range(14):
        df.insert(2 + k, f"c{k}", designs[df.design_id.to_numpy(), k])
    df["transition"] = transition
    cols = ["design_id", "split", *[f"c{k}" for k in range(14)], "re", "alpha", "cl", "cd", "cdp", "cm",
            "xtr_top", "xtr_bot", "converged", "suspect", "transition"]
    return df[cols].astype({"converged": bool, "suspect": bool})


def build_lf_dataset(designs: np.ndarray, re_per_design: int, alphas: np.ndarray,
                     transition: Literal["tripped", "free"], out_dir: Path, workers: int = 9,
                     seed: int = 0, shard_size: int = 200) -> None:
    xfoil_path()  # fail fast on a missing XFOIL before anything is written
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alphas = np.asarray(alphas, float)
    meta = {"seed": seed, "shard_size": shard_size, "transition": transition, "re_per_design": re_per_design,
            "alphas": alphas.tolist(), "n_designs": len(designs)}
    check_meta(out_dir, meta)
    res = {i: _re_values(i, re_per_design, seed) for i in range(len(designs))}
    n_conv = n_susp = n_pol = 0
    secs = 0.0
    pool = mp.Pool(workers, _worker_init) if workers > 1 else None
    old_term = signal.signal(signal.SIGTERM, _die)  # SIGTERM -> SystemExit -> the terminate() path below
    ok = False
    try:
        for s, start in enumerate(range(0, len(designs), shard_size)):
            final = out_dir / f"shard_{s:04d}.parquet"
            if final.exists():
                continue
            ids = range(start, min(start + shard_size, len(designs)))
            tasks = [(designs[i], re, alphas, transition) for i in ids for re in res[i]]
            results = list(pool.imap(_polar_task, tasks)) if pool else [_polar_task(t) for t in tasks]
            n_err = sum(bool(pol.attrs.get("errored")) for pol, _ in results)
            if n_err > MAX_ERRORED_FRAC * len(results):
                raise RuntimeError(f"shard {s}: {n_err}/{len(results)} polars errored (XFOIL missing or process "
                                   f"spawn failing?); not writing it. See WARNING lines above.")
            df = _shard_frame(designs, ids, res, alphas, transition, results, seed)
            write_shard(df, final)
            n_conv += df.converged.sum()
            n_susp += df.suspect.sum()
            n_pol += len(results)
            secs += sum(t for _, t in results)
            log.info("shard %d done: designs %d-%d | convergence %.1f%% | suspect %.1f%% | %.1f s/polar | "
                     "errored polars %d/%d",
                     s, ids[0], ids[-1], 100 * n_conv / (n_pol * len(alphas)),
                     100 * n_susp / (n_pol * len(alphas)), secs / n_pol, n_err, len(results))
        ok = True
    finally:
        signal.signal(signal.SIGTERM, old_term)
        if pool:
            if ok:
                pool.close()
            else:  # Ctrl-C / error: don't wait for queued tasks
                pool.terminate()
            pool.join()


def load_lf_dataset(out_dir: Path) -> pd.DataFrame:
    files = sorted(Path(out_dir).glob("shard_*.parquet"))  # *.parquet.tmp does not match
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    assert not df.duplicated(["design_id", "re", "alpha"]).any(), "duplicate (design_id, re, alpha) keys"
    return df
