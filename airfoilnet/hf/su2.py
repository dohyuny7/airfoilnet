"""Single steady SU2 RANS (SA) case: write the config, run SU2_CFD, read history and surface y+, classify.

Status: "converged" (rms[Rho] fell >= 8 orders from its peak or reached SU2's -12 stop, or over the last 1000
iterations CL range < 1e-4 and CD range < 1e-6), "oscillating" (last-1000 CL range < 0.02; coefficients are the
window mean), "max_iter", "diverged" (NaN/inf in the history, or SU2 exited non-zero), "error" (no history
at all).

Cm sign: SU2's CMz is positive counterclockwise (x downstream, y up), which is nose-down. cm = -CMz is nose-up
positive like XFOIL; test_cm_sign_matches_xfoil confirms it on NACA 4412 (alpha 0, Re 3e6, L1): SU2 CMz +0.0964,
cm -0.0964 vs XFOIL (tripped) -0.0994.
"""
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from airfoilnet.tools import su2_path

TEMPLATE = Path(__file__).with_name("su2_template.cfg")
WINDOW = 1000  # iterations used by the coefficient-convergence and oscillation tests
COEFFS = ["CL", "CD", "CMz"]
RHO_MINVAL = -12  # CONV_RESIDUAL_MINVAL in su2_template.cfg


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
    if not np.isfinite(history[["rms[Rho]"] + COEFFS].to_numpy()).all():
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


def surface_yplus_max(path: Path) -> float:
    """Max wall y+ on the airfoil marker, excluding the last 0.5% of chord (blunt-TE base and TE corners).

    The base sits in separated flow and its wall-normal neighbours are the streamwise wake cells (y+ ~3-4 at L1),
    and corner normals are ambiguous, so neither says anything about boundary-layer resolution. The base is not
    at a single x station on cambered sections, hence a chord fraction rather than x == max(x).
    """
    if not path.exists():
        return np.nan
    s = pd.read_csv(path, skipinitialspace=True)
    s.columns = [c.strip().strip('"') for c in s.columns]
    x0, x1 = s.x.min(), s.x.max()
    return float(s.loc[s.x < x0 + 0.995 * (x1 - x0), "Y_Plus"].max())


def run_case(mesh: Path, re: float, alpha: float, workdir: Path, mach: float = 0.15, ranks: int = 1,
             max_iter: int = 20000, restart_from: Path | None = None) -> CaseResult:
    """Run one case in `workdir` (the only place written: case.cfg, su2.log, history.csv, restart, surface)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    link = workdir / "mesh.su2"  # symlink: SU2's config parser cannot take paths with spaces
    link.unlink(missing_ok=True)
    link.symlink_to(Path(mesh).resolve())
    if restart_from is not None:
        shutil.copyfile(restart_from, workdir / "solution_flow.dat")
    for stale in ("history.csv", "surface_flow.csv", "restart_flow.dat"):
        (workdir / stale).unlink(missing_ok=True)
    (workdir / "case.cfg").write_text(TEMPLATE.read_text().format(
        restart="YES" if restart_from is not None else "NO", mach=mach, alpha=alpha, re=re, max_iter=max_iter,
        mesh=link.name))
    cmd = [str(su2_path()), "case.cfg"]
    if ranks > 1:
        cmd = ["mpirun", "-n", str(ranks)] + cmd
    t0 = time.perf_counter()
    with open(workdir / "su2.log", "w") as log:
        rc = subprocess.run(cmd, cwd=workdir, stdout=log, stderr=subprocess.STDOUT).returncode
    wall = time.perf_counter() - t0

    hist = workdir / "history.csv"
    h = parse_history(hist) if hist.exists() and hist.stat().st_size else pd.DataFrame()
    status = classify(h)
    if rc != 0 and status != "error":
        status = "diverged"
    if status == "oscillating":
        cl, cd, cmz = h[COEFFS].tail(WINDOW).mean()
    else:  # last row with all coefficients finite (NaN if there is none)
        ok = h.reindex(columns=COEFFS).replace([np.inf, -np.inf], np.nan).dropna()
        cl, cd, cmz = ok.iloc[-1] if len(ok) else (np.nan,) * 3
    return CaseResult(alpha, float(cl), float(cd), -float(cmz), status == "converged", status, len(h), wall,
                      surface_yplus_max(workdir / "surface_flow.csv"), workdir / "restart_flow.dat")
