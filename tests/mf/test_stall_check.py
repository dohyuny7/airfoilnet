import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("stall_check", Path(__file__).parents[2] / "scripts" / "stall_check.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

ALPHA = np.array([-4, -2, 0, 2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18.0])
CL = lambda a, s: 1.5 - 0.01 * (a - s) ** 2
CD = lambda a, s: 0.01 * np.exp(0.15 * (a - s) + 1)


def _polars(shifts):
    rows = []
    for i, d in enumerate(shifts):
        s = 14.0 + 0.3 * (i % 3)
        rows.append(pd.DataFrame({"design_id": i, "re": 1e6, "seed": 0, "alpha": ALPHA, "cl": CL(ALPHA, s), "cd": CD(ALPHA, s),
                                  "cl_mean": CL(ALPHA, s + d), "lncd_mean": np.log(CD(ALPHA, s + d)),
                                  "regime": np.where(ALPHA > s, "post_stall", np.where(ALPHA >= s - 4, "near_stall", "attached"))}))
    return pd.concat(rows, ignore_index=True)


def test_stall_angle():
    assert sc.stall_angle(ALPHA, CL(ALPHA, 14.3)) == pytest.approx(14.3)
    assert sc.stall_angle(ALPHA, CL(ALPHA, 10.6)) == pytest.approx(10.6)  # uneven spacing
    assert np.isnan(sc.stall_angle(ALPHA, ALPHA))


def test_pure_stall_shift_is_removed():
    r, info = sc.shift_points(_polars([-1.0, -0.5, 0.5, 1.0, -0.8, 0.7]))
    s = sc.summary(r)
    assert info["polars_kept"] == 6 and info["abs_shift_mean"] == pytest.approx(0.75)
    assert s["before"] > 10 and s["after"] == pytest.approx(0, abs=1e-6) and s["drop_after_pct"] == pytest.approx(100)
    assert s["permuted"] > 5


def test_error_without_a_shift_stays():
    p = _polars([0.0, 0.0, 0.0])
    p["lncd_mean"] += 0.1
    s = sc.summary(sc.shift_points(p)[0])
    assert s["drop_after"] == pytest.approx(0, abs=1e-6) and s["before"] > 10


def test_script_writes_and_prints_the_table(tmp_path, monkeypatch, capsys):
    p = _polars([-1.0, -0.5, 0.5, 1.0])
    p = pd.concat([p, p.assign(design_id=p.design_id + sc.NAMED_ID0)])
    p = pd.concat([p.assign(model=m, n_airfoils=n) for m, n in (("transfer", 100), ("neuralfoil", 0), ("xfoil_surrogate", 0))])
    p.to_parquet(tmp_path / "points.parquet")
    monkeypatch.setattr("sys.argv", ["x", "--points", str(tmp_path / "points.parquet"), "--out", str(tmp_path)])
    sc.main()
    assert "drop_after" in capsys.readouterr().out and len(pd.read_csv(tmp_path / "stall_check.csv")) == 6
