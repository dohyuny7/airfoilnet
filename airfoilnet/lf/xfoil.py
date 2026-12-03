"""XFOIL polar runner. One row per requested alpha; failures become NaN rows, never exceptions."""
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from airfoilnet.tools import xfoil_path

COLS = ["alpha", "cl", "cd", "cdp", "cm", "converged"]


def _script(re, alphas, transition, mach, ncrit, max_iter):
    xtr = "0.01 0.01" if transition == "tripped" else "1 1"
    up = sorted(a for a in alphas if a >= 0)
    down = sorted((a for a in alphas if a < 0), reverse=True)
    cmds = ["PLOP", "G F", "", "LOAD foil.dat", "foil", "PPAR", "N 280", "", "", "PANE", "OPER", f"VISC {re:.6g}", f"MACH {mach}",
            "VPAR", f"N {ncrit}", f"XTR {xtr}", "", f"ITER {max_iter}", "PACC", "polar.txt", ""]
    cmds += [f"ALFA {a:.6f}" for a in up] + ["INIT"] + [f"ALFA {a:.6f}" for a in down]
    return "\n".join(cmds + ["PACC", "", "QUIT", ""])


def _parse(path, alphas):
    lines = path.read_text().splitlines()[12:] if path.exists() else []
    rows = np.array([[float(x) for x in ln.split()] for ln in lines if ln.strip()]).reshape(-1, 9)
    out = []
    for a in alphas:
        hit = rows[np.abs(rows[:, 0] - a) < 1e-3] if len(rows) else rows
        out.append((a, *hit[0, 1:5], True) if len(hit) else (a, np.nan, np.nan, np.nan, np.nan, False))
    return pd.DataFrame(out, columns=COLS)


def run_polar(coords: np.ndarray, re: float, alphas: np.ndarray, transition: Literal["tripped", "free"],
              mach: float = 0.15, ncrit: float = 9.0, max_iter: int = 200, timeout_s: float = 60.0) -> pd.DataFrame:
    alphas = [float(a) for a in alphas]
    try:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            np.savetxt(d / "foil.dat", coords, fmt="%.8f", header="foil", comments="")
            # subprocess.run kills the child on timeout
            subprocess.run([str(xfoil_path())], input=_script(re, alphas, transition, mach, ncrit, max_iter),
                           text=True, cwd=d, capture_output=True, timeout=timeout_s)
            return _parse(d / "polar.txt", alphas)
    except (subprocess.TimeoutExpired, ValueError, IndexError, OSError):
        return pd.DataFrame([(a, np.nan, np.nan, np.nan, np.nan, False) for a in alphas], columns=COLS)
