"""HF (SU2 SA) polars: warm-started alpha sweeps, and a parallel, resumable Parquet dataset (one shard per case).

Sweep: from the alpha nearest 0 outward in both directions; each case restarts from its neighbour's restart file
when that neighbour converged (and the file exists), otherwise it cold-starts. Solution/restart files are deleted
once no case will restart from them; history, surface CSV and su2.log stay in work/<case_key>/a<alpha>/.
"""
import atexit
import functools
import hashlib
import json
import logging
import multiprocessing as mp
import os
import re as regex
import signal
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from airfoilnet.geometry.cst import cst_coords
from airfoilnet.hf.mesh import build_cmesh
from airfoilnet.hf.su2 import TEMPLATE, run_case
from airfoilnet.lf.dataset import _die, _worker_init, check_meta, load_lf_dataset, write_shard
from airfoilnet.tools import su2_path

log = logging.getLogger(__name__)
MAX_CORES = int(os.environ.get("AIRFOILNET_MAX_CORES", 9))  # ranks x jobs; default 9 = the 10-core Mac minus one
# for the OS and the parent. Set AIRFOILNET_MAX_CORES on a bigger machine (e.g. the 20-core PC).
MODEL = "SA"
POLAR_COLS = ["alpha", "cl", "cd", "cm", "converged", "status", "iters", "wall_s", "yplus_max"]
CASE_COLS = ["design_id", "split", *[f"c{k}" for k in range(14)], "re"]
COLS = CASE_COLS + POLAR_COLS + ["level", "model"]

load_hf_dataset = load_lf_dataset  # same shard naming and (design_id, re, alpha) duplicate guard


def template_sha256() -> str:
    """Hash of su2_template.cfg: a resume must not mix results from different numerics."""
    return hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()


def code_sha256() -> str:
    """Hash of hf/mesh.py + hf/su2.py (mesh family, stop/classify thresholds): labels depend on them."""
    here = Path(__file__).parent
    return hashlib.sha256(b"".join((here / f).read_bytes() for f in ("mesh.py", "su2.py"))).hexdigest()


@functools.lru_cache(maxsize=1)
def su2_version() -> str:
    """First line of `SU2_CFD --help` (e.g. 'SU2 v8.6.0 "Harrier", ...')."""
    out = subprocess.run([str(su2_path()), "--help"], capture_output=True, text=True, timeout=60)
    return (out.stdout or out.stderr).splitlines()[0].strip()


def provenance() -> dict:
    """What a resume must hold fixed besides its own parameters: template, mesh/solver code, SU2 build."""
    return {"template_sha256": template_sha256(), "code_sha256": code_sha256(), "su2_version": su2_version()}


def legacy_meta(out_dir: Path, meta: dict) -> dict:
    """meta, minus any provenance key that out_dir's meta.json predates (template_sha256: Task 6; code_sha256 and
    su2_version: final-review fix).

    Legacy directories resume (with a warning) instead of failing, so runs started before the keys existed can
    finish; those inputs cannot be verified. Any other mismatch still fails in check_meta.
    """
    mf = Path(out_dir) / "meta.json"
    if not mf.exists():
        return meta
    old = json.loads(mf.read_text())
    missing = [k for k in ("template_sha256", "code_sha256", "su2_version") if k in meta and k not in old]
    if missing:
        log.warning("%s has no %s (legacy): resuming without checking them", mf, ", ".join(missing))
    return {k: v for k, v in meta.items() if k not in missing}


def write_pidfile(path: Path) -> None:
    """Write our PID; unlink at exit only if the file still holds it (a later run may have replaced it)."""
    path = Path(path)
    pid = str(os.getpid())
    path.write_text(pid)
    atexit.register(lambda: path.exists() and path.read_text() == pid and path.unlink())


def run_polar_hf(coords: np.ndarray, re: float, alphas: np.ndarray, level: int, workdir: Path, ranks: int = 1,
                 max_iter: int = 20000, stop: str = "residual", warm: bool = False) -> pd.DataFrame:
    """One row per alpha (ascending): alpha, cl, cd, cm, converged, status, iters, wall_s, yplus_max.

    warm=False cold-starts every alpha (same sweep order and directories).
    """
    workdir = Path(workdir)
    alphas = np.sort(np.asarray(alphas, float))
    mesh = build_cmesh(coords, re, level, workdir / f"mesh_L{level}.su2").path
    i0 = int(np.argmin(np.abs(alphas)))
    # (case, the neighbour it may restart from): up from i0, then down from i0
    order = ([(i0, None)] + [(i, i - 1) for i in range(i0 + 1, len(alphas))]
             + [(i, i + 1) for i in range(i0 - 1, -1, -1)])
    res = {}
    for i, j in order:
        prev = res.get(j)
        use_restart = warm and prev is not None and prev.status == "converged" and prev.solution.exists()
        r = res[i] = run_case(mesh, re, float(alphas[i]), workdir / f"a{alphas[i]:g}", ranks=ranks,
                              max_iter=max_iter, restart_from=prev.solution if use_restart else None, stop=stop)
        (r.solution.parent / "solution_flow.dat").unlink(missing_ok=True)  # the copied-in restart
        if prev is not None and (j != i0 or i < i0):  # i0 also seeds the downward branch
            prev.solution.unlink(missing_ok=True)
    for r in res.values():
        r.solution.unlink(missing_ok=True)
    mesh.unlink(missing_ok=True)  # rebuilt deterministically from (coords, re, level)
    return pd.DataFrame([asdict(res[i]) for i in range(len(alphas))])[POLAR_COLS]


def _polar_task(args):
    """Returns (case, polar). A worker exception becomes all-"error" rows (written like any other polar)."""
    case, level, ranks, max_iter, stop, warm, workdir = args
    c = np.array([case[f"c{k}"] for k in range(14)])
    try:
        pol = run_polar_hf(cst_coords(c[:7], c[7:]), case["re"], case["alphas"], level, workdir, ranks, max_iter,
                           stop, warm)
    except Exception:
        log.exception("case %s failed; emitting error rows", case["case_key"])
        pol = pd.DataFrame({"alpha": np.sort(np.asarray(case["alphas"], float)), "cl": np.nan, "cd": np.nan,
                            "cm": np.nan, "converged": False, "status": "error", "iters": 0, "wall_s": np.nan,
                            "yplus_max": np.nan})
    return case, pol


def build_hf_dataset(cases: pd.DataFrame, out_dir: Path, level: int, ranks: int, jobs: int,
                     max_iter: int = 20000, stop: str = "residual", warm: bool = False) -> None:
    """cases: case_key, design_id, split, c0..c13, re, alphas. Writes out_dir/shard_<case_key>.parquet.

    Defaults (cold starts, residual stop) were the cheapest measured on NACA 0012 L1 (task-4 report).
    """
    if ranks * jobs > MAX_CORES:
        raise ValueError(f"ranks x jobs = {ranks} x {jobs} exceeds the {MAX_CORES}-core budget")
    keys = cases.case_key.astype(str)
    if keys.duplicated().any() or not keys.map(lambda k: bool(regex.fullmatch(r"[\w.+-]+", k))).all():
        raise ValueError("case_key must be unique and filesystem-safe ([A-Za-z0-9_.+-])")
    su2_path()  # fail fast on a missing SU2 before anything is written
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = cases.assign(alphas=cases.alphas.map(lambda a: [float(x) for x in a])).to_json(
        orient="records", double_precision=15)
    meta = {"level": level, "model": MODEL, "max_iter": max_iter, "stop": stop, "warm": warm, "n_cases": len(cases),
            "cases_sha256": hashlib.sha256(table.encode()).hexdigest(), **provenance()}
    check_meta(out_dir, legacy_meta(out_dir, meta))
    shard = lambda key: out_dir / f"shard_{key}.parquet"
    tasks = [(case, level, ranks, max_iter, stop, warm, out_dir / "work" / case["case_key"])
             for case in cases.to_dict("records") if not shard(case["case_key"]).exists()]
    log.info("%d of %d cases to run (level %d, %d jobs x %d ranks)", len(tasks), len(cases), level, jobs, ranks)
    pool = mp.Pool(jobs, _worker_init) if jobs > 1 else None
    old_term = signal.signal(signal.SIGTERM, _die)  # SIGTERM -> SystemExit -> the terminate() path below
    ok = False
    try:
        for n, (case, pol) in enumerate(pool.imap_unordered(_polar_task, tasks) if pool else map(_polar_task, tasks)):
            if (pol.status == "error").all():  # kept (spec: failures are recorded, not dropped); delete the shard to retry
                log.warning("case %s: every alpha errored; writing error rows", case["case_key"])
            df = pol.assign(**{k: case[k] for k in CASE_COLS}, level=level, model=MODEL)[COLS]
            write_shard(df.astype({"converged": bool}), shard(case["case_key"]))
            log.info("case %s done (%d/%d): %s | %.0f s", case["case_key"], n + 1, len(tasks),
                     pol.status.value_counts().to_dict(), pol.wall_s.sum())
        ok = True
    finally:
        signal.signal(signal.SIGTERM, old_term)
        if pool:
            if ok:
                pool.close()
            else:  # Ctrl-C / error: SIGTERM the workers, whose run_case kills its SU2 process group
                pool.terminate()
            pool.join()
