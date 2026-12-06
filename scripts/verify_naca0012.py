"""NACA 0012 grid-convergence verification vs NASA TMR SA (Phase 2, Task 6). Resumable.

    nohup caffeinate -is .venv/bin/python scripts/verify_naca0012.py --pidfile data/raw/verify_naca0012.pid \
        > data/raw/verify_naca0012.log 2>&1 &
    kill $(cat data/raw/verify_naca0012.pid)   # SIGTERM to python; pool workers kill their SU2 process groups
    .venv/bin/python scripts/verify_naca0012.py --report   # table + figures from finished cases only

Cases: geometry naca0012_tmr, Re 6e6, M 0.15, alpha {0, 10, 15} x levels L1-L4, one rank per case, <= 9 at once,
residual stop, cold start; finest/longest first. Raw output in data/raw/verify_naca0012/ (git-ignored):
L<level>/a<alpha>/ (SU2 workdir with surface_flow.csv) and L<level>_a<alpha>.json (CaseResult + mesh info).
"""
import argparse
import json
import logging
import multiprocessing as mp
import os
import signal
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from airfoilnet.geometry.named import load_named
from airfoilnet.hf.gci import gci
from airfoilnet.hf.mesh import build_cmesh
from airfoilnet.hf.pipeline import MAX_CORES, legacy_meta, template_sha256
from airfoilnet.hf.su2 import run_case
from airfoilnet.lf.dataset import _die, _worker_init, check_meta
from airfoilnet.reference import load_reference

OUT = Path("data/raw/verify_naca0012")
FIG = Path("docs/figures/phase2")
RE, MACH, ALPHAS, LEVELS = 6e6, 0.15, (0.0, 10.0, 15.0), (1, 2, 3, 4)
SEC_PER_ITER = {1: 0.5, 2: 0.5, 3: 1.0, 4: 2.0}  # timeout budget per iteration, 1 rank, 9 cases sharing the CPU
log = logging.getLogger("verify")


def _case(args):
    level, alpha, mesh, info, max_iter = args
    wd = OUT / f"L{level}" / f"a{alpha:g}"
    r = run_case(mesh, RE, alpha, wd, mach=MACH, ranks=1, max_iter=max_iter, stop="residual",
                 timeout=60 + SEC_PER_ITER[level] * max_iter)
    r.solution.unlink(missing_ok=True)  # surface_flow.csv, history.csv and su2.log stay
    d = {**asdict(r), "solution": None, "level": level, **info}
    tmp = OUT / f"L{level}_a{alpha:g}.json.tmp"
    tmp.write_text(json.dumps(d, indent=1))
    tmp.rename(OUT / f"L{level}_a{alpha:g}.json")  # atomic: a half-written result never counts as done
    return d


def run(jobs, max_iter):
    if jobs > MAX_CORES:
        raise ValueError(f"jobs {jobs} > {MAX_CORES}-core budget (1 rank per case)")
    OUT.mkdir(parents=True, exist_ok=True)
    # resume guard: finished case JSONs are only reused under the same numerics
    check_meta(OUT, legacy_meta(OUT, {"re": RE, "mach": MACH, "max_iter": max_iter, "stop": "residual",
                                      "template_sha256": template_sha256()}))
    coords = load_named("naca0012_tmr")
    meshes = {}
    for lv in LEVELS:
        m = build_cmesh(coords, RE, lv, OUT / f"mesh_L{lv}.su2")
        meshes[lv] = (m.path, {"n_cells": m.n_cells, "first_cell": m.first_cell, "wall_growth": m.wall_growth,
                               "min_sj": m.min_scaled_jacobian})
        log.info("L%d: %d cells, h %.3g, growth %.4f, minSJ %.3f", lv, m.n_cells, m.first_cell, m.wall_growth,
                 m.min_scaled_jacobian)
    # longest first: L4 then L3 ..., alpha 15 first within a level
    tasks = [(lv, a, *meshes[lv], max_iter) for lv in LEVELS[::-1] for a in ALPHAS[::-1]
             if not (OUT / f"L{lv}_a{a:g}.json").exists()]
    log.info("%d of %d cases to run, %d at once", len(tasks), len(LEVELS) * len(ALPHAS), jobs)
    pool = mp.Pool(jobs, _worker_init)
    old = signal.signal(signal.SIGTERM, _die)
    ok = False
    try:
        for d in pool.imap_unordered(_case, tasks):
            log.info("L%d a%g: %s cl %.5f cd %.6f iters %d wall %.0f s y+ %.2f", d["level"], d["alpha"],
                     d["status"], d["cl"], d["cd"], d["iters"], d["wall_s"], d["yplus_max"])
        ok = True
    finally:
        signal.signal(signal.SIGTERM, old)
        pool.close() if ok else pool.terminate()
        pool.join()


def load_results() -> pd.DataFrame:
    return pd.DataFrame([json.loads(f.read_text()) for f in sorted(OUT.glob("L*_a*.json"))])


def tmr_values(alpha):
    """(reference value of cl, cd, spread table) used for the gate at this alpha."""
    ref = load_reference("tmr_naca0012_sa" if alpha == 10 else "tmr_naca0012_sa_897x257")
    return ref[ref.alpha == alpha]


PROD = 3  # production level: provisional, pending the user's sign-off (no level meets the brief's rule)


def report():
    df = load_results()
    rows, gates = [], []
    for a in ALPHAS:
        s = df[df.alpha == a].sort_values("level", ascending=False)  # fine -> coarse
        ref = tmr_values(a)
        dcl = lambda cl: 100 * (cl - ref.cl.mean()) / ref.cl.mean() if a else cl  # alpha 0: absolute Cl
        for _, r in s.iterrows():
            rows.append({"alpha": a, "level": f"L{r.level}", "n_cells": r.n_cells, "status": r.status,
                         "iters": r.iters, "wall_min": r.wall_s / 60, "yplus_max": r.yplus_max,
                         "cl": r.cl, "cd_counts": r.cd * 1e4, "dcl_tmr_pct": dcl(r.cl),
                         "dcd_tmr_counts": 1e4 * (r.cd - ref.cd.mean())})
        # extrapolation from the finest triplet; GCI_fine of each level from the triplet it is the finest of
        g = {}
        for fine in (4, PROD):
            t3 = s[s.level.isin([fine, fine - 1, fine - 2])]
            if len(t3) < 3:
                continue
            g[fine] = {c: gci(t3[c].to_numpy(), t3.n_cells.to_numpy()) for c in ("cl", "cd")}
            gl, gd = g[fine]["cl"], g[fine]["cd"]
            rows.append({"alpha": a, "level": f"extrap L{fine}-L{fine - 2}", "cl": gl["f_ext"],
                         "cd_counts": 1e4 * gd["f_ext"], "p_cl": gl["p"], "p_cd": gd["p"],
                         "gci_cl_pct": 100 * gl["gci_fine"], "gci_cd_pct": 100 * gd["gci_fine"],
                         "monotonic": f"{gl['monotonic']}/{gd['monotonic']}", "dcl_tmr_pct": dcl(gl["f_ext"]),
                         "dcd_tmr_counts": 1e4 * (gd["f_ext"] - ref.cd.mean())})
        rows.append({"alpha": a, "level": "TMR", "cl": ref.cl.mean(), "cd_counts": 1e4 * ref.cd.mean(),
                     "status": f"{len(ref)} runs ({ref.source.nunique()} source labels), cl {ref.cl.min():.4f}-"
                               f"{ref.cl.max():.4f}, cd {1e4 * ref.cd.min():.1f}-{1e4 * ref.cd.max():.1f}"})
        if 4 in g:
            ext = {c: g[4][c]["f_ext"] for c in ("cl", "cd")}
            for _, r in s.iterrows():
                gates.append({"alpha": a, "level": f"L{r.level}",
                              "cl_vs_extrap_pct": 100 * (r.cl - ext["cl"]) / ext["cl"] if a else np.nan,
                              "cd_vs_extrap_counts": 1e4 * (r.cd - ext["cd"]),
                              "mean_wall_min_all_alphas": df[df.level == r.level].wall_s.mean() / 60,
                              "gci_fine_cd_pct": 100 * g[r.level]["cd"]["gci_fine"] if r.level in g else np.nan})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table.csv", index=False)
    print(t.to_string(index=False, float_format="{:.5g}".format))
    gt = pd.DataFrame(gates)
    gt.to_csv(OUT / "production_level.csv", index=False)
    print("\nProduction-level rule (alpha 10: Cl within 0.5% and Cd within 1 count of the L4-L2 extrapolation;"
          " GCI_fine(Cd) <= 2%):")
    print(gt.to_string(index=False, float_format="{:.4g}".format))
    a10 = gt[gt.alpha == 10]
    ok = a10[(a10.cl_vs_extrap_pct.abs() <= 0.5) & (a10.cd_vs_extrap_counts.abs() <= 1)]
    print("Levels meeting the rule:", ", ".join(ok.level) or "NONE.",
          f"Provisional production level L{PROD}, pending the user's sign-off: Cd bias vs the extrapolation "
          + ", ".join(f"{r.cd_vs_extrap_counts:+.1f} counts at alpha {r.alpha:g}"
                      for r in gt[gt.level == f"L{PROD}"].itertuples())
          + "; GCI_fine(Cd) " + ", ".join(f"{r.gci_fine_cd_pct:.2f}% at alpha {r.alpha:g}"
                                          for r in gt[gt.level == f"L{PROD}"].itertuples()) + " (limit 2%).")
    figures(df)
    return t


def figures(df):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for j, a in enumerate(ALPHAS):
        s = df[df.alpha == a].sort_values("n_cells")
        ref = tmr_values(a)
        src = "TMR finest grid (7169x2049)" if a == 10 else "TMR 897x257, 7 codes"
        for i, (c, k) in enumerate((("cl", 1), ("cd", 1e4))):
            x = 1 / s.n_cells
            ax[i, j].plot(x, s[c] * k, "o-", label="SU2 SA L1-L4")
            fine3 = s[s.level >= 2].sort_values("level", ascending=False)
            if len(fine3) == 3:
                ax[i, j].plot(0, gci(fine3[c].to_numpy(), fine3.n_cells.to_numpy())["f_ext"] * k, "k*", ms=10,
                              label="Richardson extrap. (L2-L4)")
            ax[i, j].axhspan(ref[c].min() * k, ref[c].max() * k, color="C1", alpha=0.25, label=f"{src} spread")
            ax[i, j].axhline(ref[c].mean() * k, color="C1", lw=1)
            ax[i, j].set_xlabel("1 / N cells")
            ax[i, j].set_ylabel("Cl" if c == "cl" else "Cd (counts)")
            ax[i, j].set_title(f"alpha = {a:g}")
            ax[i, j].set_xlim(left=-0.03 * x.max())
            if a == 0 and c == "cl":  # zero by symmetry; SU2 gives ~1e-9 round-off
                ax[i, j].set_ylim(-0.01, 0.01)
    ax[0, 0].legend(fontsize=8)
    ax[1, 1].legend(fontsize=8)  # alpha 10 band is the finest-grid set, not 897x257
    fig.suptitle("NACA 0012, Re 6e6, M 0.15: SU2 SA grid convergence vs NASA TMR")
    fig.savefig(FIG / "naca0012_grid_convergence.png", dpi=150)

    s = pd.read_csv(OUT / "L3" / "a10" / "surface_flow.csv", skipinitialspace=True)
    s.columns = [c.strip().strip('"') for c in s.columns]
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.plot(s.x, s.Pressure_Coefficient, ".", ms=2, label="SU2 SA, L3")
    ref = load_reference("tmr_naca0012_cp_cfl3d")
    ref = ref[ref.alpha == 10]
    ax.plot(ref.x, ref.cp, "-", lw=0.8, color="C1", label="TMR CFL3D SA, 897x257")
    ax.invert_yaxis()
    ax.set_xlabel("x/c")
    ax.set_ylabel("Cp")
    ax.legend()
    ax.set_title("NACA 0012, alpha 10, Re 6e6, M 0.15")
    fig.savefig(FIG / "naca0012_cp_a10_L3.png", dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=MAX_CORES)
    p.add_argument("--max-iter", type=int, default=20000)
    p.add_argument("--pidfile", type=Path)
    p.add_argument("--report", action="store_true", help="only build the table and figures")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.report:
        return report()
    if a.pidfile:
        a.pidfile.write_text(str(os.getpid()))
    run(a.jobs, a.max_iter)
    report()


if __name__ == "__main__":
    main()
