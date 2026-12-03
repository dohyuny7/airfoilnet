"""XFOIL polar runner. One row per requested alpha; failures become NaN rows, never exceptions.

Each sweep (alpha >= 0 upward, alpha < 0 downward) runs in its own XFOIL process so every sweep starts
from a clean boundary-layer state. A hung or failed point is skipped and the rest of that sweep is re-run
in a fresh process (max MAX_RESTARTS per call). Tripped mode trips the suction side at x/c=0.01 and the
pressure side at x/c=TRIP_PRESSURE (a trip upstream of the stagnation point does nothing).
"""
import logging
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from airfoilnet.tools import xfoil_path

log = logging.getLogger(__name__)
COLS = ["alpha", "cl", "cd", "cdp", "cm", "xtr_top", "xtr_bot", "converged", "suspect"]
MAX_RESTARTS = 3
# Hang watchdog (measured on 40 designs x 2 modes: normal processes <= 0.9 MB of stdout and <= 9.3 s under 8-way
# load; hung ones print ~23 MB/s of "TRCHEK2" lines and reach 30 MB in ~1.3 s).
MAX_LOG_BYTES = 10_000_000
POLL_S = 0.05
# Pressure-side trip 0.10 (was 0.05): at alpha >= 13 the stagnation point moves aft of 0.05 and the trip became
# ineffective (xtr_bot -> 1). Chosen by a 30-design x {0.05,0.10,0.15,0.20} study; see final-fix-report.md.
TRIP_SUCTION, TRIP_PRESSURE, TRIP_TOL = 0.01, 0.10, 0.005
# flag_unsmooth thresholds on |leave-one-out quadratic residual| (see report for calibration)
SMOOTH_CL, SMOOTH_CM = 0.04, 0.01
SMOOTH_CD_ABS, SMOOTH_CD_REL = 0.0004, 0.10


def _trips(upward: bool, transition: str):
    """(top, bot) forced-trip x/c for a sweep direction; (1, 1) = free."""
    if transition == "free":
        return 1.0, 1.0
    return (TRIP_SUCTION, TRIP_PRESSURE) if upward else (TRIP_PRESSURE, TRIP_SUCTION)


def _script(re, alphas, trips, mach, ncrit, max_iter, polar):
    cmds = ["PLOP", "G F", "", "LOAD foil.dat", "foil", "PPAR", "N 280", "", "", "PANE", "OPER",
            f"VISC {re:.6g}", f"MACH {mach}", "VPAR", f"N {ncrit}", f"XTR {trips[0]} {trips[1]}", "",
            f"ITER {max_iter}", "PACC", polar, ""]
    cmds += [f"ALFA {a:.6f}" for a in alphas] + ["PACC", "", "QUIT"]
    return "\n".join(cmds) + "\n"


def _read_polar(path):
    """Parse polar rows line by line; a malformed (e.g. kill-truncated) line is skipped, not fatal."""
    rows = []
    for ln in (path.read_text().splitlines()[12:] if path.exists() else []):
        try:
            r = [float(x) for x in ln.split()]
        except ValueError:
            continue
        if len(r) == 9:
            rows.append(r)
    return np.array(rows).reshape(-1, 9)


def _tail(path, n=20):
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 4096))
        return b"\n".join(f.read().splitlines()[-n:]).decode(errors="replace")


def _run_once(d, k, coords_ok, alphas, trips, re, mach, ncrit, max_iter, timeout_s):
    """One XFOIL process over `alphas`. Returns (rows by alpha, timed_out). Stdout goes to a file, not memory."""
    (d / f"in{k}.txt").write_text(_script(re, alphas, trips, mach, ncrit, max_iter, f"polar{k}.txt"))
    timed_out = False
    with open(d / f"in{k}.txt") as fin, open(d / f"out{k}.txt", "wb") as fout:
        p = subprocess.Popen([str(xfoil_path())], stdin=fin, stdout=fout, stderr=subprocess.STDOUT, cwd=d)
        try:
            t0 = time.monotonic()
            while p.poll() is None:
                if time.monotonic() - t0 > timeout_s or os.fstat(fout.fileno()).st_size > MAX_LOG_BYTES:
                    timed_out = True
                    break
                time.sleep(min(POLL_S, timeout_s))
        finally:  # also on KeyboardInterrupt/SystemExit: never leave xfoil running
            if p.poll() is None:
                p.kill()
            p.wait()
    rows = _read_polar(d / f"polar{k}.txt")
    found = {}
    for a in alphas:
        hit = rows[np.abs(rows[:, 0] - a) < 1e-3]
        if len(hit):
            found[a] = hit[0]
    if timed_out or len(found) < len(alphas):
        log.debug("xfoil sweep %s timed_out=%s; log tail:\n%s", alphas, timed_out, _tail(d / f"out{k}.txt"))
    return found, timed_out


def _sweep(d, alphas, upward, budget, **kw):
    """Run `alphas` (ordered outward from 0) with restarts; returns ({alpha: row}, restarts used)."""
    got, pending, used = {}, list(alphas), 0
    kw["trips"] = _trips(upward, kw.pop("transition"))
    while pending:
        found, timed_out = _run_once(d, budget["k"], None, pending, **kw)
        budget["k"] += 1
        got.update(found)
        ok = [a in found for a in pending]
        if all(ok):
            break
        if budget["restarts"] >= MAX_RESTARTS:
            break
        if timed_out:  # skip the point that hung: the one after the last converged one
            last = max((i for i, o in enumerate(ok) if o), default=-1)
            pending = pending[last + 2:]
        else:  # later points may have started from a bad BL state: redo unconverged ones from a clean start
            first = ok.index(False)
            pending = [a for a, o in zip(pending[first + 1:], ok[first + 1:]) if not o]
            if not pending:
                break
        budget["restarts"] += 1
    return got


def flag_unsmooth(df: pd.DataFrame) -> np.ndarray:
    """True where a converged point deviates from a leave-one-out quadratic fit (in alpha) through its
    converged neighbours within +-2 deg (needs >= 2 on each side), for cl, cd or cm."""
    a = df.alpha.to_numpy(float)
    conv = df.converged.to_numpy(bool)
    flags = np.zeros(len(df), bool)
    tol = {"cl": lambda y: SMOOTH_CL, "cm": lambda y: SMOOTH_CM,
           "cd": lambda y: max(SMOOTH_CD_ABS, SMOOTH_CD_REL * abs(y))}
    for i in np.where(conv)[0]:
        near = conv & (np.abs(a - a[i]) <= 2 + 1e-9) & (np.arange(len(a)) != i)
        if (near & (a < a[i])).sum() < 2 or (near & (a > a[i])).sum() < 2:
            continue
        for col, t in tol.items():
            y = df[col].to_numpy(float)
            res = abs(y[i] - np.polyval(np.polyfit(a[near] - a[i], y[near], 2), 0.0))
            if res > t(y[i]):
                flags[i] = True
    return flags


def run_polar(coords: np.ndarray, re: float, alphas: np.ndarray, transition: Literal["tripped", "free"],
              mach: float = 0.15, ncrit: float = 9.0, max_iter: int = 200, timeout_s: float = 30.0) -> pd.DataFrame:
    """One row per alpha. `df.attrs["errored"]` is True when the run itself failed with an OSError."""
    alphas = [float(a) for a in alphas]
    nan = np.nan
    got, errored = {}, False
    try:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            np.savetxt(d / "foil.dat", coords, fmt="%.8f", header="foil", comments="")
            budget = {"k": 0, "restarts": 0}
            kw = dict(re=re, mach=mach, ncrit=ncrit, max_iter=max_iter, timeout_s=timeout_s, transition=transition)
            up = sorted({a for a in alphas if a >= 0})
            down = sorted({a for a in alphas if a < 0}, reverse=True)
            for sweep, upward in ((up, True), (down, False)):
                if sweep:
                    got.update(_sweep(d, sweep, upward, budget, **dict(kw)))
    except OSError as e:
        errored = True  # environment problem (missing binary, EAGAIN, disk), not non-convergence
        log.warning("xfoil run failed (polar recorded as unconverged): %r", e)
    out = []
    for a in alphas:
        r = got.get(a)
        # polar cols: alpha CL CD CDp CM Top_Xtr Bot_Xtr
        out.append((a, *r[1:7], True, False) if r is not None else (a, nan, nan, nan, nan, nan, nan, False, False))
    df = pd.DataFrame(out, columns=COLS)
    if transition == "tripped":
        top = np.where(df.alpha >= 0, TRIP_SUCTION, TRIP_PRESSURE)
        bot = np.where(df.alpha >= 0, TRIP_PRESSURE, TRIP_SUCTION)
        df["suspect"] = ((df.xtr_top > top + TRIP_TOL) | (df.xtr_bot > bot + TRIP_TOL)).to_numpy()
    df["suspect"] |= flag_unsmooth(df)
    df.attrs["errored"] = errored  # True: the run itself failed (OSError), not just XFOIL non-convergence
    return df
