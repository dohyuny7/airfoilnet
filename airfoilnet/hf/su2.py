"""Single steady SU2 RANS (SA) case: write the config, run SU2_CFD, read history and surface y+, classify.

Status: "converged" (rms[Rho] fell >= 8 orders from its peak or reached SU2's -12 stop, or over the last 1000
iterations CL range < 1e-4 and CD range < 1e-6), "oscillating" (last-1000 CL range < 0.02; coefficients are the
window mean), "max_iter", "diverged" (NaN/inf in any residual or coefficient, or SU2 exited non-zero), "error"
(no history at all, or the solver hit run_case's timeout).

Cm sign: SU2's CMz is positive counterclockwise (x downstream, y up), which is nose-down. cm = -CMz is nose-up
positive like XFOIL; test_cm_sign_matches_xfoil confirms it on NACA 4412 (alpha 0, Re 3e6, L1): SU2 CMz +0.0964,
cm -0.0964 vs XFOIL (tripped) -0.0994.
"""
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from airfoilnet.tools import su2_path

TEMPLATE = Path(__file__).with_name("su2_template.cfg")
WINDOW = 1000  # iterations used by the coefficient-convergence and oscillation tests
COEFFS = ["CL", "CD", "CMz"]
RHO_MINVAL = -12  # CONV_RESIDUAL_MINVAL in su2_template.cfg
# stop="coeffs": SU2 stops when mean(|dC| / max(|C|, 0.1)) over the last CAUCHY_ELEMS iterations < CAUCHY_EPS for
# both LIFT and DRAG (COutput::ConvergenceMonitoring). Worst case (monotone creep) the CL/CD range over classify()'s
# window is CAUCHY_ELEMS * CAUCHY_EPS * max(|C|, 0.1), which stays under its 1e-4 / 1e-6 for CL < CL_MAX, CD < CD_MAX.
CAUCHY_ELEMS, CAUCHY_EPS = 1000, 4e-9
CL_MAX, CD_MAX = 3.0, 0.2
CONV_FIELDS = {"residual": "RMS_DENSITY", "coeffs": "LIFT, DRAG"}
# shortcut: 1 s/iteration (L1 is ~0.02 s/iter on 4 ranks, L2 1 rank ~0.3); pass timeout= for L3/L4 on few ranks
SECONDS_PER_ITER = 1.0


@dataclass
class CaseResult:
    alpha: float
    cl: float
    cd: float
    cm: float  # nose-up positive (= -CMz)
    converged: bool
    status: str
    iters: int
    wall_s: float
    yplus_max: float
    solution: Path


def parse_history(path: Path) -> pd.DataFrame:
    """SU2 history.csv with clean column names ("rms[Rho]", "CL", ...); unparsable cells become NaN."""
    h = pd.read_csv(path, skipinitialspace=True, on_bad_lines="skip")
    h.columns = [c.strip().strip('"') for c in h.columns]
    return h.apply(pd.to_numeric, errors="coerce")


def classify(history: pd.DataFrame) -> str:
    if history.empty:
        return "error"
    cols = [c for c in history.columns if c.startswith("rms[")] + COEFFS
    if not np.isfinite(history[cols].to_numpy()).all():
        return "diverged"
    rho = history["rms[Rho]"]
    if rho.max() - rho.iloc[-1] >= 8 or rho.iloc[-1] <= RHO_MINVAL:  # the latter: warm starts begin low
        return "converged"
    if len(history) >= WINDOW:
        span = history[COEFFS].tail(WINDOW).agg(np.ptp)
        if span.CL < 1e-4 and span.CD < 1e-6:
            return "converged"
        if span.CL < 0.02:
            return "oscillating"
    return "max_iter"


def surface_yplus_max(path: Path) -> tuple[float, float]:
    """(max wall y+ ahead of the blunt TE base, max y+ on the excluded base) on the airfoil marker.

    Excluded: x >= min(x_TE_upper, x_TE_lower), i.e. the base and its corners. The base sits in separated flow and
    its wall-normal neighbours are the streamwise wake cells (y+ ~3-4 at L1), and corner normals are ambiguous, so
    neither says anything about boundary-layer resolution. Corners: the upper one maximises x + y, the lower one
    x - y (true while the TE surface slopes are under 45 deg and the base is within 45 deg of vertical).
    """
    if not path.exists():
        return np.nan, np.nan
    s = pd.read_csv(path, skipinitialspace=True)
    s.columns = [c.strip().strip('"') for c in s.columns]
    base = s.x >= min(s.x[(s.x + s.y).idxmax()], s.x[(s.x - s.y).idxmax()])
    return float(s.loc[~base, "Y_Plus"].max()), float(s.loc[base, "Y_Plus"].max())


def _run_solver(cmd: list[str], workdir: Path, timeout: float) -> int | None:
    """Run cmd in its own process group (mpirun and its ranks); return its exit code, or None on timeout.

    Any exit path that leaves it running (timeout, SIGTERM -> SystemExit, Ctrl-C) kills the whole group.
    """
    with open(Path(workdir) / "su2.log", "w") as log:
        p = subprocess.Popen(cmd, cwd=workdir, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()


def run_case(mesh: Path, re: float, alpha: float, workdir: Path, mach: float = 0.15, ranks: int = 1,
             max_iter: int = 20000, restart_from: Path | None = None, timeout: float | None = None,
             stop: Literal["residual", "coeffs"] = "residual") -> CaseResult:
    """Run one case in `workdir` (the only place written: case.cfg, su2.log, history.csv, restart, surface).

    stop: "residual" runs until rms[Rho] <= -12 (deep convergence, for verification); "coeffs" stops instead when
    CL and CD are flat (Cauchy criterion, at least as strict as classify()'s flat-coefficient rule).

    timeout (s, default 60 + SECONDS_PER_ITER * max_iter): past it the solver is killed and the status is "error".
    """
    if stop not in CONV_FIELDS:
        raise ValueError(f"stop must be one of {list(CONV_FIELDS)}, got {stop!r}")
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    target, link = Path(mesh).resolve(), workdir / "mesh.su2"  # symlink: SU2's parser cannot take spaced paths
    if target != link:  # resolved first: `mesh` may itself be this link
        link.unlink(missing_ok=True)
        link.symlink_to(target)
    solution = workdir / "solution_flow.dat"
    if restart_from is not None and Path(restart_from).resolve() != solution:
        shutil.copyfile(restart_from, solution)
    for stale in ("history.csv", "surface_flow.csv", "restart_flow.dat"):
        (workdir / stale).unlink(missing_ok=True)
    (workdir / "case.cfg").write_text(TEMPLATE.read_text().format(
        restart="YES" if restart_from is not None else "NO", mach=mach, alpha=alpha, re=re, max_iter=max_iter,
        mesh=link.name, conv_field=CONV_FIELDS[stop], cauchy_elems=CAUCHY_ELEMS, cauchy_eps=CAUCHY_EPS))
    cmd = [str(su2_path()), "case.cfg"]
    if ranks > 1:
        cmd = ["mpirun", "-n", str(ranks)] + cmd
    t0 = time.perf_counter()
    rc = _run_solver(cmd, workdir, 60 + SECONDS_PER_ITER * max_iter if timeout is None else timeout)
    wall = time.perf_counter() - t0

    hist = workdir / "history.csv"
    h = parse_history(hist) if hist.exists() and hist.stat().st_size else pd.DataFrame()
    status = classify(h)
    if rc is None:
        status = "error"
    elif rc != 0 and status != "error":
        status = "diverged"
    if status == "oscillating":
        cl, cd, cmz = h[COEFFS].tail(WINDOW).mean()
    else:  # last row with all coefficients finite (NaN if there is none)
        ok = h.reindex(columns=COEFFS).replace([np.inf, -np.inf], np.nan).dropna()
        cl, cd, cmz = ok.iloc[-1] if len(ok) else (np.nan,) * 3
    yplus, yplus_base = surface_yplus_max(workdir / "surface_flow.csv")
    with open(workdir / "su2.log", "a") as log:
        log.write(f"\nAirfoilNet: status {status}, rc {rc}, y+ max {yplus:.3g} (excluded TE base {yplus_base:.3g})\n")
    return CaseResult(alpha, float(cl), float(cd), -float(cmz), status == "converged", status, len(h), wall, yplus,
                      workdir / "restart_flow.dat")
