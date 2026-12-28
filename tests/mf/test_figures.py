import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("mf_figures", Path(__file__).parents[2] / "scripts" / "mf_figures.py")
mf_figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf_figures)


def _points(errs: dict, seeds=(0, 1)):
    """One row per (model, n, seed, airfoil, alpha) whose Cd error is errs[model, n] counts, sign flipped by seed."""
    base = pd.DataFrame([(d, 1e6, a) for d in range(6) for a in (0.0, 4.0)], columns=["design_id", "re", "alpha"])
    base = base.assign(regime="attached", cl=0.5, cd=0.01, cm=0.0)
    return pd.concat([base.assign(model=m, n_airfoils=n, seed=s, cl_mean=0.5, cm_mean=0.0,
                                  lncd_mean=np.log(0.01 + (-1) ** s * e * 1e-4))
                      for (m, n), e in errs.items() for s in seeds], ignore_index=True)


def test_errors_average_seeds_before_the_airfoil_bootstrap():
    e = mf_figures.point_table(_points({("transfer", 4): 10.0}))
    assert len(e) == 12 and e.dcd.to_numpy() == pytest.approx(10)  # |error| averaged, not error
    t = mf_figures.mae_table(e)
    row = t[(t.regime == "pre_stall") & (t.err == "dcd")].iloc[0]
    assert (row.mae, row.lo, row.hi) == pytest.approx((10, 10, 10)) and row.n_scored_airfoils == 6


def test_paired_difference_uses_shared_points():
    p = _points({("transfer", 100): 5.0, ("neuralfoil", 0): 8.0})
    p = p[~((p.model == "neuralfoil") & (p.design_id == 0))]
    d = mf_figures.paired(mf_figures.point_table(p), ("transfer", 100), ("neuralfoil", 0), "dcd", "attached")
    assert d["diff"] == pytest.approx(-3) and d["n"] == 10 and d["hi"] == pytest.approx(-3)


def test_budget_claim_against_the_better_rans_only_model():
    errs = {("transfer", 4): 10.0, ("hf_nn", 4): 40.0, ("hf_nn", 16): 10.0, ("hf_gp", 4): 20.0, ("hf_gp", 16): 15.0}
    k = mf_figures.k_table(mf_figures.point_table(_points(errs)), "dcd", n_boot=50)
    row = k[k.regime == "attached"].iloc[0]
    assert row.k == pytest.approx(4) and row.reached and row.k_lo == pytest.approx(4)
    errs["transfer", 4] = 1.0
    row = mf_figures.k_table(mf_figures.point_table(_points(errs)), "dcd", n_boot=50).iloc[0]
    assert row.k == pytest.approx(4) and not row.reached
