import pytest

pytest.importorskip("torch")

import numpy as np
import pandas as pd

from airfoilnet.mf.curves import SPACE, cv_score, dev_split, fit_budget, predict_frame, sample_hp
from tests.mf.test_models import _points, lf  # noqa: F401  (lf is a fixture)


def test_dev_airfoils_never_reach_a_fit(monkeypatch):
    pool, seen = _points(30, 7, 0, hf=True), []

    class Spy:
        def __init__(self, *a, **k): pass
        def fit(self, df, seed): seen.append(set(df.design_id)); return self

    monkeypatch.setitem(__import__("airfoilnet.mf.curves", fromlist=["MODELS"]).MODELS, "hf_nn", Spy)
    fit, dev = dev_split(pool, 10, 0)
    assert dev.design_id.nunique() == 10 and not set(fit.design_id) & set(dev.design_id)
    for n in (4, 14):
        fit_budget("hf_nn", {}, None, fit, n, 0, "cpu")
    assert len(seen[0]) == 4 and seen[0] < seen[1] <= set(fit.design_id)


def test_search_space():
    assert sample_hp("hf_gp", 20, 0) == [{"ard": True}, {"ard": False}]
    hps = sample_hp("transfer", 20, 0)
    assert len(hps) == 20 and all(SPACE["transfer"]["lr"][0] <= h["lr"] <= SPACE["transfer"]["lr"][1] for h in hps)
    assert hps == sample_hp("transfer", 20, 0)


def test_cv_score_and_frame(lf):  # noqa: F811
    pool = _points(20, 7, 4, hf=True)
    s = cv_score("cokriging", {"ard": False}, lf, pool, "cpu", folds=3)
    assert s["score"] == pytest.approx((s["large"] + s["small"]) / 2)
    assert s["score"] < cv_score("hf_gp", {"ard": False}, lf, pool, "cpu", folds=3)["score"]
    f = predict_frame(fit_budget("cokriging", {}, lf, pool, 14, 0, "cpu"), pool.iloc[5:9])
    assert list(f.columns) == ["design_id", "re", "alpha", "cl_mean", "lncd_mean", "cm_mean", "cl_std", "lncd_std",
                               "cm_std"] and len(f) == 4 and np.isfinite(f.to_numpy()).all()
