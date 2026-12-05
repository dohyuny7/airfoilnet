from pathlib import Path

import numpy as np
import pytest

from airfoilnet.geometry.named import load_named
from airfoilnet.hf.mesh import build_cmesh
from airfoilnet.hf.su2 import classify, parse_history, run_case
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
