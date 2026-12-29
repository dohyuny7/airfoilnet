"""Predictors that use no RANS data (spec 7.6, model 2): raw XFOIL and NeuralFoil. Both return (n, 3): Cl, ln Cd, Cm."""
import numpy as np
import pandas as pd

from airfoilnet.geometry.cst import cst_coords
from airfoilnet.lf.dataset import load_lf_dataset
from airfoilnet.lf.xfoil import run_polar
from airfoilnet.mf.data import C, KEY, targets

ALPHAS = np.arange(-4.0, 19.0)  # the XFOIL dataset's sweep: XFOIL depends on its path, so keep it


def raw_xfoil(df: pd.DataFrame, lf_dir) -> np.ndarray:
    """Tripped XFOIL at the same points; NaN where it did not converge. Suspect points are kept: a user of raw XFOIL
    would get them. Airfoils outside the dataset (the named ones) are run now."""
    ref = load_lf_dataset(lf_dir)
    ref = ref[ref.design_id.isin(df.design_id)]
    parts = [ref[[*KEY, "cl", "cd", "cm", "converged"]]]
    for (i, re), g in df[~df.design_id.isin(ref.design_id)].groupby(["design_id", "re"]):
        c = g[C].iloc[0].to_numpy(float)
        parts.append(run_polar(cst_coords(c[:7], c[7:]), re, ALPHAS, "tripped").assign(design_id=i, re=re)[
            parts[0].columns])
    x = df[KEY].merge(pd.concat(parts, ignore_index=True), on=KEY, how="left")
    ok = x.converged.eq(True) & (x.cd > 0)
    return targets(x[["cl", "cd", "cm"]].where(ok))


def neuralfoil(df: pd.DataFrame, model_size: str = "xxxlarge") -> np.ndarray:
    """NeuralFoil with this dataset's trips (0.01 suction, 0.10 pressure side, sides by sign of alpha), Ncrit 9, M 0.15.

    It needs 8 CST weights per side plus a leading-edge term, so each airfoil is refitted from its coordinates.
    """
    import aerosandbox as asb  # optional dependency, slow import

    out = np.full((len(df), 3), np.nan)
    d = df.reset_index(drop=True)
    for (_, re), g in d.groupby(["design_id", "re"]):
        c = g[C].iloc[0].to_numpy(float)
        k = asb.Airfoil(name="cst", coordinates=cst_coords(c[:7], c[7:])).to_kulfan_airfoil()
        up = g.alpha.to_numpy() >= 0
        r = k.get_aero_from_neuralfoil(alpha=g.alpha.to_numpy(float), Re=re, mach=0.15, model_size=model_size,
                                       xtr_upper=np.where(up, 0.01, 0.10), xtr_lower=np.where(up, 0.10, 0.01))
        out[g.index] = np.column_stack([r["CL"], np.log(r["CD"]), r["CM"]])
    return out
