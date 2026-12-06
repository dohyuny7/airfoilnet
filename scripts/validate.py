"""Validation runs: SU2 SA (L3) vs XFOIL vs experiment (Phase 2, Task 7). Resumable.

    nohup caffeinate -is .venv/bin/python scripts/validate.py --pidfile data/raw/validate.pid \
        > data/raw/validate.log 2>&1 &
    .venv/bin/python scripts/validate.py --report    # error table + figures from finished cases only

Sets (tag: geometry, Re, M, alphas), 1 rank per case, <= 9 at once, residual stop, cold start, highest alpha first.
Raw output in data/raw/validate/ (git-ignored): <tag>/a<alpha>/ SU2 workdirs, <tag>_a<alpha>.json results,
xfoil_<tag>.csv. XFOIL: tripped 0.01/0.10 (dataset setting) for every set, plus both trips at 0.05 for Ladson.
"""
import argparse
import json
import logging
import multiprocessing as mp
import signal
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import airfoilnet.lf.xfoil as xf
from airfoilnet.geometry.named import load_named
from airfoilnet.hf.mesh import build_cmesh
from airfoilnet.hf.pipeline import MAX_CORES, legacy_meta, provenance, write_pidfile
from airfoilnet.hf.su2 import run_case
from airfoilnet.hf.vv import clmax, curve_errors
from airfoilnet.lf.dataset import _die, _worker_init, check_meta
from airfoilnet.reference import load_reference

OUT, FIG, LEVEL = Path("data/raw/validate"), Path("docs/figures/phase2"), 3
EVEN = lambda lo, hi: [float(a) for a in range(lo, hi + 1, 2)]  # noqa: E731
SETS = {  # tag: (geometry, Re, Mach, alphas)
    "n0012": ("naca0012", 6e6, 0.15, sorted(EVEN(-4, 18) + [15.0, 17.0])),
    "n4412_tmr": ("naca4412", 1.52e6, 0.09, [13.87]),
    "n4412_re3": ("naca4412", 3e6, 0.15, EVEN(-4, 16)),
    "s809": ("s809", 1e6, 0.15, EVEN(-4, 16)),
}
SEC_PER_ITER = 1.0  # timeout budget per iteration at L3, 1 rank, 9 cases sharing the CPU
log = logging.getLogger("validate")


def _case(args):
    tag, alpha, mesh, re, mach, max_iter = args
    r = run_case(mesh, re, alpha, OUT / tag / f"a{alpha:g}", mach=mach, ranks=1, max_iter=max_iter, stop="residual",
                 timeout=60 + SEC_PER_ITER * max_iter)
    r.solution.unlink(missing_ok=True)
    d = {**asdict(r), "solution": None, "tag": tag}
    tmp = OUT / f"{tag}_a{alpha:g}.json.tmp"
    tmp.write_text(json.dumps(d, indent=1))
    tmp.rename(OUT / f"{tag}_a{alpha:g}.json")  # atomic: a half-written result never counts as done
    return d


def run_xfoil():
    for tag, (geo, re, mach, alphas) in SETS.items():
        for var, trips in (("t", (xf.TRIP_SUCTION, xf.TRIP_PRESSURE)), ("t05", (0.05, 0.05))):
            f = OUT / f"xfoil_{tag}_{var}.csv"
            if f.exists() or (var == "t05" and tag != "n0012"):
                continue
            xf.TRIP_SUCTION, xf.TRIP_PRESSURE = trips  # read at call time by xfoil._trips
            try:
                df = xf.run_polar(load_named(geo), re, np.array(alphas), "tripped", mach=mach)
            finally:
                xf.TRIP_SUCTION, xf.TRIP_PRESSURE = 0.01, 0.10
            df.to_csv(f, index=False)
            log.info("xfoil %s %s: %d/%d finite cl", tag, var, df.cl.notna().sum(), len(df))


def run(jobs, max_iter):
    if jobs > MAX_CORES:
        raise ValueError(f"jobs {jobs} > {MAX_CORES}-core budget (1 rank per case)")
    OUT.mkdir(parents=True, exist_ok=True)
    # resume guard: finished case JSONs are only reused under the same numerics (no meta.json yet = first guarded run)
    check_meta(OUT, legacy_meta(OUT, {"level": LEVEL, "max_iter": max_iter, "stop": "residual", **provenance()}))
    run_xfoil()  # before SU2 so the two never share the 9-core budget
    tasks, meshes = [], {}
    for tag, (geo, re, mach, alphas) in SETS.items():
        todo = [a for a in alphas if not (OUT / f"{tag}_a{a:g}.json").exists()]
        if todo:
            meshes[tag] = build_cmesh(load_named(geo), re, LEVEL, OUT / f"mesh_{tag}.su2").path
        tasks += [(tag, a, meshes[tag], re, mach, max_iter) for a in todo]
    tasks.sort(key=lambda t: -abs(t[1]))  # high |alpha| (slowest) first
    log.info("%d cases to run, %d at once", len(tasks), jobs)
    pool = mp.Pool(jobs, _worker_init)
    old = signal.signal(signal.SIGTERM, _die)
    ok = False
    try:
        for d in pool.imap_unordered(_case, tasks):
            log.info("%s a%g: %s cl %.5f cd %.6f iters %d wall %.0f s y+ %.2f", d["tag"], d["alpha"], d["status"],
                     d["cl"], d["cd"], d["iters"], d["wall_s"], d["yplus_max"])
        ok = True
    finally:
        signal.signal(signal.SIGTERM, old)
        pool.close() if ok else pool.terminate()
        pool.join()


def load(tag):
    rans = pd.DataFrame([json.loads(f.read_text()) for f in sorted(OUT.glob(f"{tag}_a*.json"))])
    rans = rans.sort_values("alpha").reset_index(drop=True) if len(rans) else rans
    xfo = {v: pd.read_csv(OUT / f"xfoil_{tag}_{v}.csv").dropna(subset=["cl"]) for v in ("t", "t05")
           if (OUT / f"xfoil_{tag}_{v}.csv").exists()}
    return rans, xfo


def _refs(tag):
    if tag == "n0012":
        return {"Ladson exp (tripped)": load_reference("ladson_naca0012")}
    if tag == "n4412_tmr":
        t = load_reference("tmr_naca4412")
        return {"TMR CFL3D SA (code)": t[t.source == "tmr_sa_cfl3d"], "TMR FUN3D SA (code)": t[t.source == "tmr_sa_fun3d"]}
    return {}


def table():
    rows = []
    for tag, (geo, re, mach, _) in SETS.items():
        rans, xfo = load(tag)
        if rans.empty:
            continue
        bad = ", ".join(f"{r.alpha:g} ({r.status})" for r in rans[rans.status != "converged"].itertuples())
        flag = f"non-converged SU2 alpha: {bad}" if bad else ""
        srcs = {"SU2 SA L3": rans, "XFOIL 0.01/0.10": xfo.get("t"), "XFOIL 0.05/0.05": xfo.get("t05")}
        for rname, ref in _refs(tag).items():
            for sname, s in srcs.items():
                if s is None or len(ref) == 0:
                    continue
                single = len(ref) == 1  # one reference point: report it as the "near" (13.87 deg) error only
                e = curve_errors(s, ref, amax=10, near_span=4)
                rows.append({"set": tag, "ref": rname, "source": sname, **{k: v for k, v in e.items()
                             if not (single and k.endswith("_lo"))}, "note": flag if sname.startswith("SU2") else ""})
        for sname, s in srcs.items():
            if s is None:
                continue
            if len(s) < 3:  # single point (n4412_tmr): not a Cl_max
                continue
            c, a = clmax(s.dropna(subset=["cl"]))
            note = "LOWER BOUND: peak at last alpha, unbracketed" if a >= s.alpha.max() else ""
            if sname.startswith("SU2") and a in set(rans.alpha[rans.status != "converged"]):
                note += "; peak point oscillating (window mean)"
            rows.append({"set": tag, "ref": "Cl_max", "source": sname, "clmax": c, "alpha_clmax": a, "note": note})
        for rname, ref in _refs(tag).items():
            if len(ref) > 2:
                c, a = clmax(ref)
                rows.append({"set": tag, "ref": "Cl_max", "source": rname, "clmax": c, "alpha_clmax": a})
        if tag == "s809" and srcs["XFOIL 0.01/0.10"] is not None:  # no experiment: RANS vs XFOIL only
            e = curve_errors(rans, srcs["XFOIL 0.01/0.10"], amax=10, near_span=4)
            rows.append({"set": tag, "ref": "XFOIL 0.01/0.10 (no exp data)", "source": "SU2 SA L3", **e, "note": flag})
        if tag == "n4412_re3" and srcs["XFOIL 0.01/0.10"] is not None:
            e = curve_errors(rans, srcs["XFOIL 0.01/0.10"], amax=10, near_span=4)
            rows.append({"set": tag, "ref": "XFOIL 0.01/0.10 (no exp data)", "source": "SU2 SA L3", **e, "note": flag})
    t = pd.DataFrame(rows)
    FIG.mkdir(parents=True, exist_ok=True)
    t.to_csv(FIG / "validation_errors.csv", index=False)
    return t


def _plot_set(tag, title, fname, cm_ref=False):
    geo, re, mach, _ = SETS[tag]
    rans, xfo = load(tag)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for name, ref in _refs(tag).items():
        mk = "k^" if "exp" in name else "ks"
        ax[0].plot(ref.alpha, ref.cl, mk, mfc="none", ms=5, label=name)
        ax[1].plot(ref.cd * 1e4, ref.cl, mk, mfc="none", ms=5, label=name)
    for v, st, lab in (("t", "C0s-", "XFOIL trips 0.01/0.10"), ("t05", "C2d--", "XFOIL trips 0.05/0.05")):
        if v in xfo:
            x = xfo[v]
            ax[0].plot(x.alpha, x.cl, st, ms=4, lw=1, label=lab)
            ax[1].plot(x.cd * 1e4, x.cl, st, ms=4, lw=1, label=lab)
            ax[2].plot(x.alpha, x.cm, st, ms=4, lw=1, label=lab)
    if len(rans):
        good = rans.status == "converged"
        for m, kw in ((good, dict(color="C3", marker="o", label="SU2 SA L3 (converged)")),
                      (~good, dict(color="C3", marker="X", mfc="yellow", ms=10, label="SU2 SA L3 (NOT converged)"))):
            r = rans[m]
            for a, y, x in ((0, r.cl, r.alpha), (1, r.cl, r.cd * 1e4), (2, r.cm, r.alpha)):
                if len(r):
                    ax[a].plot(x if a != 1 else r.cd * 1e4, y, ls="none", **kw)
        for _, r in rans[~good].iterrows():
            ax[0].annotate(r.status, (r.alpha, r.cl), fontsize=6, xytext=(3, -9), textcoords="offset points")
        ax[0].plot(rans.alpha, rans.cl, "-", color="C3", lw=0.7)
        ax[1].plot(rans.cd * 1e4, rans.cl, "-", color="C3", lw=0.7)
        ax[2].plot(rans.alpha, rans.cm, "-", color="C3", lw=0.7)
    for a, (xl, yl) in zip(ax, (("alpha (deg)", "Cl"), ("Cd (counts)", "Cl"), ("alpha (deg)", "Cm (c/4, nose-up +)"))):
        a.set_xlabel(xl); a.set_ylabel(yl); a.grid(alpha=0.3)  # noqa: E702
    ax[0].legend(fontsize=7)
    fig.suptitle(title)
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def cp_figure():
    f = OUT / "n4412_tmr" / "a13.87" / "surface_flow.csv"
    if not f.exists():
        return
    s = pd.read_csv(f, skipinitialspace=True)
    s.columns = [c.strip().strip('"') for c in s.columns]
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.plot(s.x, s.Pressure_Coefficient, ".", ms=2, color="C3", label="SU2 SA L3")
    e, c = load_reference("tmr_naca4412_cp_exp"), load_reference("tmr_naca4412_cp_cfl3d")
    ax.plot(e.x, e.cp, "k^", mfc="none", ms=4, label="Coles & Wadcock exp (tripped)")
    ax.plot(c.x, c.cp, "-", lw=0.8, color="C1", label="TMR CFL3D SA 897x257")
    ax.invert_yaxis(); ax.set_xlabel("x/c"); ax.set_ylabel("Cp"); ax.legend(); ax.grid(alpha=0.3)  # noqa: E702
    ax.set_title("NACA 4412, alpha 13.87, Re 1.52e6, M 0.09\nSU2: final-iterate snapshot of a NON-converged (oscillating) case", fontsize=9)
    fig.savefig(FIG / "naca4412_cp_a13.87.png", dpi=150)
    plt.close(fig)


def report():
    FIG.mkdir(parents=True, exist_ok=True)
    _plot_set("n0012", "NACA 0012, Re 6e6, M 0.15: SU2 SA (L3) vs XFOIL vs Ladson tripped experiment",
              "naca0012_validation.png")
    _plot_set("n4412_re3", "NACA 4412, Re 3e6, M 0.15: SU2 SA (L3) vs XFOIL (no experiment at these conditions)",
              "naca4412_re3e6_sweep.png")
    _plot_set("n4412_tmr", "NACA 4412, alpha 13.87, Re 1.52e6, M 0.09: SU2 SA (L3) vs XFOIL vs TMR codes",
              "naca4412_tmr_case.png")
    _plot_set("s809", "S809, Re 1e6, M 0.15 (assumed; no experimental data in repo): SU2 SA (L3) vs XFOIL",
              "s809_validation.png")
    cp_figure()
    t = table()
    print(t.to_string(index=False, float_format="{:.4g}".format))
    for tag in SETS:
        r, _ = load(tag)
        if len(r):
            print(tag, r.status.value_counts().to_dict(), "wall max %.0f min" % (r.wall_s.max() / 60))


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
        write_pidfile(a.pidfile)
    run(a.jobs, a.max_iter)
    report()


if __name__ == "__main__":
    main()
