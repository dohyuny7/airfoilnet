import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airfoilnet.geometry.named import load_named
from airfoilnet.hf.mesh import build_cmesh
from airfoilnet.hf import su2
from airfoilnet.hf.su2 import classify, parse_history, run_case, surface_yplus_max
from airfoilnet.lf.xfoil import run_polar

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name):
    return parse_history(FIXTURES / f"su2_history_{name}.csv")


def mesh_L1(tmp_path, name, re):
    return build_cmesh(load_named(name), re, 1, tmp_path / f"{name}_L1.su2").path


def test_parse_history_columns():
    h = fixture("converged")
    assert {"Inner_Iter", "rms[Rho]", "CL", "CD", "CMz"} <= set(h.columns) and len(h) == 400


def test_classify_converged():   assert classify(fixture("converged")) == "converged"
def test_classify_oscillating(): assert classify(fixture("limit_cycle")) == "oscillating"
def test_classify_diverged():    assert classify(fixture("nan")) == "diverged"


def test_classify_warm_start_reaching_minval_is_converged():
    # a restart starts near convergence: fewer than 8 orders of drop, but rms[Rho] hit SU2's own -12 stop
    assert classify(fixture("converged").tail(100)) == "converged"


def test_classify_short_unconverged_is_max_iter():
    assert classify(fixture("limit_cycle").head(500)) == "max_iter"  # too short for the 1000-iteration window


def synth(n, rho, cl, cd=0.01, nu=None):
    """Synthetic history: rms[Rho] and CL as arrays (or scalars), other columns benign."""
    rho, cl = np.broadcast_to(rho, n).astype(float), np.broadcast_to(cl, n).astype(float)
    return pd.DataFrame({"Inner_Iter": np.arange(n), "rms[Rho]": rho, "rms[nu]": rho - 1 if nu is None else nu,
                         "CL": cl, "CD": cd, "CMz": -0.1})


def test_classify_eight_orders_only():
    # 8.5 orders of drop, last rms[Rho] -10.5 (above the -12 stop), too short for the coefficient window
    h = synth(300, np.linspace(-2, -10.5, 300), 0.5 + 0.01 * np.sin(np.arange(300)))
    assert classify(h) == "converged"


def test_classify_flat_coefficients_only():
    # only 3 orders of drop, but CL/CD flat over the last 1000 iterations
    h = synth(1200, np.linspace(-4, -7, 1200), 0.5 + 1e-6 * np.sin(np.arange(1200)))
    assert classify(h) == "converged"
    h.loc[1100, "CL"] += 1e-3  # one CL excursion: no longer flat
    assert classify(h) == "oscillating"


def test_classify_nan_in_nu_residual_is_diverged():
    h = synth(300, np.linspace(-2, -10.5, 300), 0.5)
    h.loc[200, "rms[nu]"] = np.nan
    assert classify(h) == "diverged"


def write_history(path, h):
    h.to_csv(path, index=False)


@pytest.fixture
def fake_su2(monkeypatch, tmp_path):
    """run_case with the solver replaced: the fake writes `state["history"]` and returns `state["rc"]`."""
    state = {"rc": 0, "history": None, "calls": []}

    def fake(cmd, workdir, timeout):
        state["calls"].append((cmd, Path(workdir), timeout))
        if state["history"] is not None:
            write_history(Path(workdir) / "history.csv", state["history"])
        return state["rc"]

    monkeypatch.setattr(su2, "_run_solver", fake)
    mesh = tmp_path / "m.su2"
    mesh.write_text("dummy")
    state["mesh"] = mesh
    return state


def test_run_case_nonzero_rc_is_diverged(fake_su2, tmp_path):
    fake_su2["history"], fake_su2["rc"] = synth(300, np.linspace(-2, -10.5, 300), 0.5), 1
    r = run_case(fake_su2["mesh"], 6e6, 2.0, tmp_path / "w")
    assert r.status == "diverged" and not r.converged and r.cl == 0.5


def test_run_case_oscillating_uses_window_mean(fake_su2, tmp_path):
    cl = 0.5 + 0.005 * np.sign(np.sin(np.arange(1500) * 0.3))
    fake_su2["history"] = synth(1500, -5.0, cl)
    r = run_case(fake_su2["mesh"], 6e6, 2.0, tmp_path / "w")
    assert r.status == "oscillating" and r.cl == pytest.approx(cl[-1000:].mean(), abs=1e-12)
    assert r.cm == pytest.approx(0.1)


def test_run_case_last_finite_row(fake_su2, tmp_path):
    h = synth(60, np.linspace(-2, -3, 60), np.linspace(0.1, 0.7, 60))
    h.loc[50:, ["CL", "rms[Rho]"]] = np.nan
    fake_su2["history"] = h
    r = run_case(fake_su2["mesh"], 6e6, 2.0, tmp_path / "w")
    assert r.status == "diverged" and r.cl == h.CL[49] and r.iters == 60


def test_run_case_timeout_is_error(fake_su2, tmp_path):
    fake_su2["history"], fake_su2["rc"] = synth(300, np.linspace(-2, -10.5, 300), 0.5), None  # None: timed out
    r = run_case(fake_su2["mesh"], 6e6, 2.0, tmp_path / "w", max_iter=100)
    assert r.status == "error" and not r.converged
    assert fake_su2["calls"][0][2] > 0  # a finite default timeout scaled from max_iter
    r = run_case(fake_su2["mesh"], 6e6, 2.0, tmp_path / "w", timeout=5.0)
    assert fake_su2["calls"][1][2] == 5.0


def test_run_solver_timeout_kills(tmp_path):
    t0 = time.perf_counter()
    assert su2._run_solver(["sleep", "30"], tmp_path, timeout=0.5) is None
    assert time.perf_counter() - t0 < 10
    assert su2._run_solver(["sh", "-c", "exit 3"], tmp_path, timeout=5) == 3


def test_run_case_config_discards_restart_aoa(fake_su2, tmp_path):
    run_case(fake_su2["mesh"], 6e6, 2.0, tmp_path / "w")
    assert "DISCARD_INFILES= YES" in (tmp_path / "w" / "case.cfg").read_text()


def test_run_case_stop_modes(fake_su2, tmp_path):
    run_case(fake_su2["mesh"], 6e6, 2.0, tmp_path / "r")
    run_case(fake_su2["mesh"], 6e6, 2.0, tmp_path / "c", stop="coeffs")
    assert "CONV_FIELD= RMS_DENSITY\n" in (tmp_path / "r" / "case.cfg").read_text()
    cfg = (tmp_path / "c" / "case.cfg").read_text()
    assert "CONV_FIELD= LIFT, DRAG\n" in cfg and "CONV_CAUCHY_ELEMS= 1000\n" in cfg
    with pytest.raises(ValueError):
        run_case(fake_su2["mesh"], 6e6, 2.0, tmp_path / "x", stop="cl")


def test_cauchy_stop_implies_flat_rule():
    # SU2 stops when mean(|dC| / max(|C|, 0.1)) over the last CAUCHY_ELEMS increments < CAUCHY_EPS. The worst case
    # for the range is a monotone creep: range = sum |dC| = elems * eps * max(|C|, 0.1); keep it inside classify().
    assert su2.CAUCHY_ELEMS >= su2.WINDOW
    assert su2.CAUCHY_ELEMS * su2.CAUCHY_EPS * su2.CD_MAX < 1e-6
    assert su2.CAUCHY_ELEMS * su2.CAUCHY_EPS * su2.CL_MAX < 1e-4
    n = su2.CAUCHY_ELEMS + 1
    cd = 0.02 + np.cumsum(np.full(n, 0.999 * su2.CAUCHY_EPS * su2.CD_MAX))  # creep just inside SU2's stop
    h = synth(n, -6.0, 0.5, cd=cd)
    assert classify(h) == "converged"


def test_run_case_mesh_already_in_workdir(fake_su2, tmp_path):
    w = tmp_path / "w"
    run_case(fake_su2["mesh"], 6e6, 2.0, w)
    run_case(w / "mesh.su2", 6e6, 2.0, w)  # the previous symlink as the mesh: must not dangle or self-link
    assert (w / "mesh.su2").read_text() == "dummy"
    real = tmp_path / "w2" / "mesh.su2"  # a real mesh file sitting at the link name must survive
    real.parent.mkdir()
    real.write_text("real")
    run_case(real, 6e6, 2.0, real.parent)
    assert real.read_text() == "real" and not real.is_symlink()


def test_run_case_restart_from_own_solution(fake_su2, tmp_path):
    w = tmp_path / "w"
    w.mkdir()
    (w / "solution_flow.dat").write_text("sol")
    run_case(fake_su2["mesh"], 6e6, 2.0, w, restart_from=w / "solution_flow.dat")
    assert (w / "solution_flow.dat").read_text() == "sol"
    assert "RESTART_SOL= YES" in (w / "case.cfg").read_text()


def test_surface_yplus_excludes_only_base(tmp_path):
    # cambered blunt TE: upper corner (1.000162, 0.001249) ahead-of/behind lower corner (0.999838, -0.001249)
    pts = [(0.5, 0.06, 0.4), (0.999865, 0.001331, 0.25), (1.000162, 0.001249, 0.18),  # upper, corner
           (1.00014, 0.00108, 7.0), (1.0, 0.0, 6.0), (0.99986, -0.00108, 5.0),  # base: y+ spike
           (0.999838, -0.001249, 0.33), (0.999536, -0.001252, 0.46), (0.5, -0.05, 0.9), (0.0, 0.0, 0.2)]
    f = tmp_path / "surface_flow.csv"
    pd.DataFrame(pts, columns=["x", "y", "Y_Plus"]).to_csv(f, index=False)
    wall, base = surface_yplus_max(f)
    assert wall == 0.9 and base == 7.0  # x >= min(x_TE) excluded: base and corners, plus upper point 0.999865


@pytest.mark.slow
def test_naca0012_alpha0_coarse(tmp_path):
    r = run_case(mesh_L1(tmp_path, "naca0012", 6e6), 6e6, 0.0, tmp_path / "run", ranks=4)
    print(r)
    assert r.converged and abs(r.cl) < 0.005 and 70 < r.cd * 1e4 < 110 and r.yplus_max <= 1.0
    assert r.solution.exists() and (tmp_path / "run" / "su2.log").exists()


@pytest.mark.slow
def test_cm_sign_matches_xfoil(tmp_path):      # Review Focus 1
    r = run_case(mesh_L1(tmp_path, "naca4412", 3e6), 3e6, 0.0, tmp_path / "run", ranks=4)
    x = run_polar(load_named("naca4412"), 3e6, np.array([0.0]), "tripped").iloc[0]
    print(r, "xfoil cm", x.cm)
    assert r.cm < 0 and abs(r.cm - x.cm) < 0.02


@pytest.mark.slow
def test_max_iter_status(tmp_path):            # Review Focus 3
    r = run_case(mesh_L1(tmp_path, "naca0012", 6e6), 6e6, 15.0, tmp_path / "run", max_iter=50)
    assert r.status == "max_iter" and not r.converged
