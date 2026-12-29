import numpy as np
import pandas as pd
import pytest

from airfoilnet.mf.ranking import bootstrap_mean, design_j, pair_table

A = np.array([-4.0, -2, 0, 2, 4, 6, 8, 10, 12, 13, 14, 15])
CL = 0.11 * (A + 2)
CD = 0.008 + 0.004 * (CL - 0.5) ** 2
T = (0.4, 0.6, 0.8)
EXACT = 80 + 40 * np.mean((np.array(T) - 0.5) ** 2)


def test_design_j_matches_the_exact_value():
    assert design_j(A, CL, CD, T) == pytest.approx(EXACT, abs=0.1)
    assert design_j(A[::-1], CL[::-1], CD[::-1], T) == pytest.approx(EXACT, abs=0.1)  # order does not matter


def test_design_j_never_extrapolates_past_a_peak():
    cl = np.where(A <= 4, CL, 0.5)  # peaks at 0.66, below the 0.8 target
    assert np.isnan(design_j(A, cl, CD, T))
    cl = np.where(A == 6, 0.5, CL)  # dips, then recovers above the target: still cut at the first peak
    assert np.isnan(design_j(A, cl, CD, T))


def test_design_j_missing_points():
    inside, outside = CL.copy(), CL.copy()
    inside[A == 4], outside[A == 12] = np.nan, np.nan
    assert np.isnan(design_j(A, inside, CD, T))  # a 4 deg gap between the targets
    assert design_j(A, outside, CD, T) == pytest.approx(EXACT, abs=0.1)
    high = CL.copy()
    high[A == 13] = np.nan  # 1 deg spacing there, so the gap is only 2 deg
    assert np.isfinite(design_j(A, high, CD, (1.5, 1.6, 1.7)))


def _polars():
    return pd.DataFrame({"design_id": [1, 1, 2, 3, 4], "re": [1e6, 1.1e6, 1.2e6, 1.24e6, 5e6],
                         "j": [100.0, 98, 110, 130, 90]})


def test_pairs_exclude_same_airfoil_and_distant_re():
    p = _polars()
    t = pair_table(p.assign(good=p.j * 2, bad=-p.j, tie=1.0), ["good", "bad", "tie"])
    assert len(t) == 5 and (t.id_a != t.id_b).all() and 4 not in t[["id_a", "id_b"]].to_numpy()
    assert (t.wrong_good == 0).all() and (t.wrong_bad == 1).all() and (t.wrong_tie == 0.5).all()
    assert t.loss_bad.tolist() == t.gap.tolist() and (t.loss_good == 0).all()


def test_bootstrap_never_pairs_an_airfoil_with_its_copy():
    t = pd.DataFrame({"id_a": [1, 1, 2], "id_b": [2, 3, 3]})
    assert bootstrap_mean(t, np.ones(3)) == (1.0, 1.0)  # finite although some draws hold one airfoil only
    lo, hi = bootstrap_mean(t, np.array([0.0, 0.0, 1.0]))
    assert lo == 0 and hi == 1
