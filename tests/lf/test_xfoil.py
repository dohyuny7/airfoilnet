import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from airfoilnet.geometry.cst import cst_coords
from airfoilnet.geometry.named import load_named
from airfoilnet.geometry.naca import naca4
from airfoilnet.geometry.sampling import sample_designs
from airfoilnet.lf import xfoil
from airfoilnet.lf.xfoil import flag_unsmooth, run_polar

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
    assert np.isfinite(df.cl[df.converged]).all()  # converged rows carry real numbers, others NaN
    assert df.cl[~df.converged].isna().all()


def test_partial_results_survive_hang():
    # design 0 at Re 4.18e6 tripped: XFOIL loops forever near alpha=16
    d = sample_designs(30, 1)[0]
    t = time.time()
    df = run_polar(cst_coords(d[:7], d[7:]), 4.18e6, np.arange(-4, 18.1, 1.0), "tripped", timeout_s=4)
    assert time.time() - t < 4 * 4 + 5
    assert df.converged[(df.alpha >= 0) & (df.alpha <= 5)].all()
    assert df.converged.sum() >= 20  # restart recovered points after the hung one
    assert subprocess.run(["pgrep", "-x", "xfoil"], capture_output=True).returncode == 1


def test_failure_isolated():
    # alpha=30 fails mid-sweep; the later points of the same sweep must still converge
    with tempfile.TemporaryDirectory() as d:
        np.savetxt(Path(d) / "foil.dat", FOIL, fmt="%.8f", header="foil", comments="")
        got = xfoil._sweep(Path(d), [0.0, 2.0, 30.0, 3.0, 4.0], True, {"k": 0, "restarts": 0}, re=RE, mach=0.15,
                           ncrit=9.0, max_iter=200, timeout_s=10, transition="tripped")
    assert {0.0, 2.0, 3.0, 4.0} <= set(got) and 30.0 not in got


def test_trip_effective():
    df = _one([-4, 0, 6, 7, 10])
    assert df.converged.all()
    top = np.where(df.alpha >= 0, 0.01, 0.05)
    bot = np.where(df.alpha >= 0, 0.05, 0.01)
    assert (df.xtr_top <= top + 0.005).all() and (df.xtr_bot <= bot + 0.005).all()
    assert not df.suspect.any()


def test_no_drag_dip():
    df = _one(np.arange(4, 11.0))
    assert df.converged.all() and (np.diff(df.cd) >= 0).all()


def test_smoothness_flags_glitch():
    df = _one(np.arange(-4, 11.0))
    assert not flag_unsmooth(df).any()
    df.loc[8, "cd"] *= 0.8
    f = flag_unsmooth(df)
    assert f[8]


@pytest.mark.parametrize("name", ["naca0012", "naca4412", "sd7037"])
@pytest.mark.parametrize("transition", ["tripped", "free"])
@pytest.mark.parametrize("re", [1e6, 6e6])
def test_smoothness_clean_polars(name, transition, re):
    df = run_polar(load_named(name), re, np.arange(-4, 18.1, 1.0), transition)
    low = df.alpha <= 12
    assert not flag_unsmooth(df)[low.to_numpy()].any()
    print(name, transition, re, "flags >12 deg:", int(flag_unsmooth(df)[~low.to_numpy()].sum()))


def test_watchdog_kills_hang_fast():
    # same hanging case as test_partial_results_survive_hang; before the size watchdog this took ~timeout_s per
    # hang (4.3 s with timeout_s=4, 10+ s at the old default) and recovered exactly these alphas
    d = sample_designs(30, 1)[0]
    t = time.time()
    df = run_polar(cst_coords(d[:7], d[7:]), 4.18e6, np.arange(-4, 18.1, 1.0), "tripped", timeout_s=30)
    assert time.time() - t < 3  # measured ~0.8 s; a full-timeout wait would be 30 s
    assert list(df.alpha[df.converged]) == [*range(-4, 16), 17, 18]  # alpha=16 hung and was skipped
    assert subprocess.run(["pgrep", "-x", "xfoil"], capture_output=True).returncode == 1
