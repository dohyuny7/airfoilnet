import subprocess

import numpy as np

from airfoilnet.geometry.naca import naca4
from airfoilnet.lf.xfoil import run_polar

RE = 6e6
FOIL = naca4("0012")


def _one(alphas, transition="tripped", **kw):
    return run_polar(FOIL, RE, np.asarray(alphas, float), transition, **kw)


def test_naca0012_zero_lift():
    r = _one([0.0]).iloc[0]
    assert r.converged and abs(r.cl) < 0.01 and abs(r.cm) < 0.005


def test_naca0012_tripped_drag():
    assert 0.0075 < _one([0.0]).iloc[0].cd < 0.0095


def test_lift_slope():
    df = _one([0, 2, 4])
    assert df.converged.all()
    assert 0.10 < np.polyfit(df.alpha, df.cl, 1)[0] < 0.12


def test_free_transition_less_drag():
    assert _one([0.0], "free").iloc[0].cd < _one([0.0], "tripped").iloc[0].cd


def test_rows_match_request():
    df = _one([-4, 0, 5, 30])
    assert list(df.alpha) == [-4, 0, 5, 30]
    assert list(df.converged[:3]) == [True] * 3 and not df.converged[3]
    assert df.cl[3] != df.cl[3]  # NaN


def test_timeout_returns_unconverged():
    df = _one([0, 2], timeout_s=0.01)
    assert len(df) == 2 and not df.converged.any() and df.cl.isna().all()
    assert subprocess.run(["pgrep", "-x", "xfoil"], capture_output=True).returncode == 1


def test_bad_geometry_no_raise():
    bad = FOIL.copy()
    bad[::2, 1] += 0.05  # zigzag kink
    df = run_polar(bad, RE, np.array([0.0, 2.0]), "tripped")
    assert len(df) == 2
