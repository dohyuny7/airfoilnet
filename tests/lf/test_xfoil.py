import os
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


def _my_xfoils():
    """pids of xfoil processes descended from this test process (other runs' xfoils are ignored)."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,comm="], capture_output=True, text=True).stdout
    kids, names = {}, {}
    for ln in out.splitlines():
        pid, ppid, comm = ln.split(None, 2)
        kids.setdefault(int(ppid), []).append(int(pid))
        names[int(pid)] = os.path.basename(comm)
    todo, found = [os.getpid()], []
    while todo:
        for c in kids.get(todo.pop(), []):
            todo.append(c)
            if names[c] == "xfoil":
                found.append(c)
    return found


FOIL = naca4("0012")
# pilot_tripped design 9 at Re 5.84e6 (tripped, TRIP_PRESSURE 0.10): XFOIL hangs at alpha=6 (re-find with a spy on _run_once)
HANG = (sample_designs(200, 0)[9], 5841598.679498247)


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
    assert _my_xfoils() == []


def test_bad_geometry_no_raise():
    bad = FOIL.copy()
    bad[::2, 1] += 0.05  # zigzag kink
    df = run_polar(bad, RE, np.array([0.0, 2.0]), "tripped")
    assert len(df) == 2
    assert np.isfinite(df.cl[df.converged]).all()  # converged rows carry real numbers, others NaN
    assert df.cl[~df.converged].isna().all()


def test_partial_results_survive_hang():
    d, re = HANG
    t = time.time()
    df = run_polar(cst_coords(d[:7], d[7:]), re, np.arange(-4, 18.1, 1.0), "tripped", timeout_s=4)
    assert time.time() - t < 4 * 4 + 5
    assert df.converged[(df.alpha >= 0) & (df.alpha <= 5)].all()
    assert df.converged.sum() >= 18  # restart recovered points after the hung one
    assert _my_xfoils() == []


def test_failure_isolated():
    # alpha=30 fails mid-sweep; the later points of the same sweep must still converge
    with tempfile.TemporaryDirectory() as d:
        np.savetxt(Path(d) / "foil.dat", FOIL, fmt="%.8f", header="foil", comments="")
        got = xfoil._sweep(Path(d), [0.0, 2.0, 30.0, 3.0, 4.0], True, {"k": 0, "restarts": 0}, re=RE, mach=0.15,
                           ncrit=9.0, max_iter=200, timeout_s=10, transition="tripped")
    assert {0.0, 2.0, 3.0, 4.0} <= set(got) and 30.0 not in got


@pytest.mark.parametrize("name,re", [("naca0012", 6e6), ("naca4412", 3e6)])
def test_trip_effective(name, re):
    # alpha up to 16: the pressure-side trip must stay downstream of the stagnation point (xtr at the trip)
    df = run_polar(load_named(name), re, np.array([-4, 0, 6, 7, 10, 13, 14, 15, 16.0]), "tripped")
    assert df.converged.all()
    top = np.where(df.alpha >= 0, 0.01, xfoil.TRIP_PRESSURE)
    bot = np.where(df.alpha >= 0, xfoil.TRIP_PRESSURE, 0.01)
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
    # before the log-size watchdog each hang cost the full timeout_s (30 s by default)
    d, re = HANG
    t = time.time()
    df = run_polar(cst_coords(d[:7], d[7:]), re, np.arange(-4, 18.1, 1.0), "tripped", timeout_s=30)
    # measured ~7 s idle (one hang killed by size + restarts); a single full-timeout wait alone would be 30 s
    assert time.time() - t < 25
    assert set(range(-4, 6)) | set(range(7, 18)) == set(df.alpha[df.converged])  # 6 hung (skipped), 18 unconverged
    assert _my_xfoils() == []


def test_read_polar_skips_malformed_line(tmp_path):
    row = "  %.1f  0.1  0.01  0.005  -0.02  0.01  0.05  100.0  100.0"
    p = tmp_path / "polar.txt"
    p.write_text("\n".join(["hdr"] * 12 + [row % 0, "garbage line", row % 1, "  2.0  0."]))
    assert list(xfoil._read_polar(p)[:, 0]) == [0.0, 1.0]
