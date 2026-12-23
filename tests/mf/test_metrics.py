import numpy as np
import pandas as pd
import pytest

from airfoilnet.mf.metrics import (assign_regimes, budget_ratio, clmax_errors, cluster_bootstrap, coverage,
                                   point_errors, summarize)


def _polar(alpha, cl, d=0):
    return pd.DataFrame({"design_id": d, "re": 1e6, "alpha": np.asarray(alpha, float), "cl": cl, "cd": 0.01, "cm": -0.05})


def test_regimes():
    df = pd.concat([_polar([0, 9, 10, 14, 15], [0, 1, 1.1, 1.5, 1.2]), _polar([0, 14, 18], [0, 1.4, 1.6], 1),
                    _polar([0, 4], [np.nan, np.nan], 2)], ignore_index=True)
    assert assign_regimes(df).tolist() == ["attached", "attached", "near_stall", "near_stall", "post_stall",
                                           "attached", "near_stall", "near_stall", "unknown", "unknown"]


def test_point_errors_and_summary():
    df = _polar([0, 4], [0.0, 0.5])
    e = point_errors(df, np.array([[0.1, np.log(0.011), -0.05], [0.3, np.log(0.008), -0.04]]))
    assert e.dcd.tolist() == pytest.approx([10, -20]) and e.dcd_pct.tolist() == pytest.approx([10, -20])
    s = summarize(e.assign(regime="attached"), ["regime"]).loc["attached"]
    assert s.dcl_mae == pytest.approx(0.15) and s.dcl_bias == pytest.approx(-0.05)
    assert s.dcd_mae == pytest.approx(15) and s.dcd_bias == pytest.approx(-5) and s.n == 2 and s.n_airfoils == 1


def test_clmax():
    df = pd.concat([_polar([10, 14, 18], [1.0, 1.5, 1.2]), _polar([10, 14, 18], [1.0, 1.5, 1.6], 1)], ignore_index=True)
    m = np.zeros((6, 3))
    m[:, 0] = [1.0, 1.4, 1.7, 1.0, 1.65, 1.5]
    e = clmax_errors(df, m)
    assert e.dclmax.tolist() == pytest.approx([0.2, 0.05]) and e.dalpha.tolist() == [4, -4]
    assert e.bracketed.tolist() == [True, False]


def test_bootstrap_resamples_airfoils():
    rng = np.random.default_rng(0)
    off = np.repeat(rng.normal(size=20), 30)  # error constant within an airfoil: 20 independent values, not 600
    err = pd.DataFrame({"design_id": np.repeat(np.arange(20), 30), "e": off})
    lo, hi = cluster_bootstrap(err, "e", stat="mean")
    assert lo < off.mean() < hi and (hi - lo) == pytest.approx(3.92 * off.std() / 20**0.5, rel=0.1)
    assert cluster_bootstrap(err.assign(e=-2.0), "e") == (2.0, 2.0)


def test_coverage():
    y = np.random.default_rng(0).normal(size=(20000, 3))
    c = coverage(y, np.zeros_like(y), np.ones_like(y) * [1, 2, 0.5], 0.8)
    assert c == pytest.approx([0.8, 0.9896, 0.4783], abs=0.01)


def test_budget_ratio():
    n = [28, 98, 392]
    assert budget_ratio(n, [8, 4, 2], 28, 2.0) == (pytest.approx(14), True)
    assert budget_ratio(n, [8, 4, 2], 49, 8 / 2**0.5)[0] == pytest.approx((28 * 98) ** 0.5 / 49)
    assert budget_ratio(n, [8, 4, 2], 28, 1.0) == (pytest.approx(14), False)
