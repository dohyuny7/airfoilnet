"""Phase 4 data: RANS label rule, dataset loading with the test lock, model inputs/outputs, budget draws.

Label rule (Dohyun, 2026-12-23 and 2026-12-24; amends spec 7.1): a RANS point is usable if it converged, or if over its
steadiest WINDOW iterations after the first SKIP, Cl stays within +/-CL_HALF and Cd within +/-CD_HALF. Labels of the
latter are the window means. Steadiest rather than last, because some runs settle and then start a growing oscillation.
rule="strict" keeps converged points only.
"""
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from airfoilnet.geometry.sampling import BOUNDS
from airfoilnet.hf.su2 import WINDOW, parse_history
from airfoilnet.lf.dataset import load_lf_dataset

CL_HALF, CD_HALF = 0.002, 1e-4  # half-range over the window; 1 count = 1e-4
SKIP = 2000  # start-up iterations no window may touch
C = [f"c{k}" for k in range(14)]
KEY = ["design_id", "re", "alpha"]
Y = ["cl", "lncd", "cm"]
FROZEN = Path(__file__).resolve().parents[2] / "configs" / "phase4_frozen.json"
ALPHA_MID, ALPHA_HALF = 7.0, 11.0  # -4..18 deg -> -1..1
LOGRE_MID, LOGRE_HALF = np.log10(6e6) / 2 + 3, np.log10(6) / 2  # 1e6..6e6 -> -1..1


class TestLocked(RuntimeError):
    """Test rows were asked for before the tuned settings were committed."""
    __test__ = False  # not a pytest class


def window_stats(history: pd.DataFrame) -> dict:
    """Means and half-ranges of CL, CD, CM (nose-up positive) over the steadiest window; NaN if there is none.

    Steadiest: smallest max(CL half-range / CL_HALF, CD half-range / CD_HALF). end_iter: iterations up to its end.
    """
    keys = ["cl_w", "cd_w", "cm_w", "cl_half", "cd_half", "end_iter"]
    h = history[["CL", "CD", "CMz"]].iloc[SKIP:].reset_index(drop=True)
    r = h.where(np.isfinite(h)).rolling(WINDOW)
    half = (r.max() - r.min()) / 2
    worst = np.maximum(half.CL / CL_HALF, half.CD / CD_HALF).where(half.CMz.notna())
    if not worst.notna().any():
        return dict.fromkeys(keys, np.nan)
    i = int(worst.idxmin())
    m = h.iloc[i - WINDOW + 1:i + 1].mean()
    return dict(zip(keys, [m.CL, m.CD, -m.CMz, half.CL[i], half.CD[i], SKIP + i + 1]))


def build_labels(hf_dir: Path, work_dirs: list[Path]) -> pd.DataFrame:
    """All finished shards of hf_dir plus window stats for the unconverged points and a `flat` flag.

    An unconverged point's history is looked up in work_dirs (first hit): <work>/<case_key>/a<alpha>/history.csv. It
    must match the shard's iteration count, so a history from another run of the same case is never used.
    """
    parts = []
    for f in sorted(Path(hf_dir).glob("shard_*.parquet")):
        df = pd.read_parquet(f)
        key = f.stem.removeprefix("shard_")
        for i in df.index[~df.converged]:
            for w in work_dirs:
                h = Path(w) / key / f"a{df.alpha[i]:g}" / "history.csv"
                if h.exists() and len(hist := parse_history(h)) == df.iters[i]:
                    for k, v in window_stats(hist).items():
                        df.loc[i, k] = v
                    break
        parts.append(df)
    df = pd.concat(parts, ignore_index=True).reindex(
        columns=[*parts[0].columns.drop(["cl_w", "cd_w", "cm_w", "cl_half", "cd_half", "end_iter"], errors="ignore"),
                 "cl_w", "cd_w", "cm_w", "cl_half", "cd_half", "end_iter"])
    assert not df.duplicated(KEY).any(), "duplicate (design_id, re, alpha) keys"
    df["flat"] = (~df.converged & df.status.isin(["oscillating", "max_iter"])
                  & (df.cl_half <= CL_HALF) & (df.cd_half <= CD_HALF))
    for c in ("cl", "cd", "cm"):
        df[c] = df[c].where(~df.flat, df[f"{c}_w"])
    return df


def _committed(path: Path) -> bool:
    """path is tracked by git and has no uncommitted change."""
    if not path.exists():
        return False
    git = lambda *a: subprocess.run(["git", "-C", str(path.parent), *a], capture_output=True, text=True)
    return git("ls-files", "--error-unmatch", path.name).returncode == 0 and not git(
        "status", "--porcelain", "--", path.name).stdout.strip()


def load_hf(path: Path, part: Literal["pool", "test"], rule: Literal["flat", "strict"] = "flat",
            frozen: Path = FROZEN) -> pd.DataFrame:
    """Rows of a build_labels() table with a `usable` column. part="test" raises TestLocked until `frozen` is committed.

    Unusable rows are returned too: they count as spent budget, and regimes need the whole polar.
    """
    if rule not in ("flat", "strict"):
        raise ValueError(f"rule must be 'flat' or 'strict', got {rule!r}")
    if part not in ("pool", "test"):
        raise ValueError(f"part must be 'pool' or 'test', got {part!r}")
    if part == "test" and not _committed(Path(frozen)):
        raise TestLocked(f"test rows stay locked until {frozen} is committed (Phase 4 plan)")
    df = pd.read_parquet(path)
    df = df[(df.split == "test") == (part == "test")].reset_index(drop=True)
    ok = df.converged | df.flat if rule == "flat" else df.converged
    df["usable"] = ok & np.isfinite(df[["cl", "cd", "cm"]]).all(axis=1) & (df.cd > 0)
    return df


def load_lf(lf_dir: Path, exclude_ids=()) -> pd.DataFrame:
    """Usable XFOIL points (converged, not suspect), without the airfoils in exclude_ids."""
    df = load_lf_dataset(lf_dir)
    keep = df.converged & ~df.suspect & np.isfinite(df[["cl", "cd", "cm"]]).all(axis=1) & (df.cd > 0)
    return df[keep & ~df.design_id.isin(list(exclude_ids))].reset_index(drop=True)


def features(df: pd.DataFrame) -> np.ndarray:
    """(n, 16): 14 CST coefficients, log10 Re and alpha, each mapped so its design range is -1..1."""
    c = (df[C].to_numpy(float) - BOUNDS.mean(1)) / (np.ptp(BOUNDS, axis=1) / 2)
    return np.column_stack([c, (np.log10(df.re.to_numpy(float)) - LOGRE_MID) / LOGRE_HALF,
                            (df.alpha.to_numpy(float) - ALPHA_MID) / ALPHA_HALF])


def targets(df: pd.DataFrame) -> np.ndarray:
    """(n, 3): Cl, ln Cd, Cm."""
    return np.column_stack([df.cl, np.log(df.cd), df.cm]).astype(float)


def draw_airfoils(ids, n: int, seed: int) -> np.ndarray:
    """n airfoil ids for one budget. For a fixed seed smaller draws are prefixes of larger ones."""
    ids = np.unique(np.asarray(ids))
    if n > len(ids):
        raise ValueError(f"asked for {n} airfoils, only {len(ids)} available")
    return np.random.default_rng(seed).permutation(ids)[:n]
