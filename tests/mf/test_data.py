import subprocess

import numpy as np
import pandas as pd
import pytest

from airfoilnet.geometry.sampling import BOUNDS
from airfoilnet.mf.data import (C, TestLocked, build_labels, draw_airfoils, features, load_hf, targets,
                                window_stats)


def _hist(n=3000, cl=1.0, cl_amp=0.0, cd=0.02, cd_amp=0.0):
    s = np.sin(np.arange(n) * 2 * np.pi / 50)
    return pd.DataFrame({"rms[Rho]": -10.0, "CL": cl + cl_amp * s, "CD": cd + cd_amp * s, "CMz": 0.05})


def _run(tmp_path, cases):
    """cases: name -> (design_id, split, status, history or None). Shard values are deliberately not window means."""
    hf = tmp_path / "hf"
    hf.mkdir()
    for k, (d, split, status, h) in cases.items():
        pd.DataFrame([{"design_id": d, "split": split, **dict.fromkeys(C, 0.1), "re": 1e6, "alpha": 4.0, "cl": 9.0,
                       "cd": 0.09, "cm": 0.09, "converged": status == "converged", "status": status,
                       "iters": 0 if h is None else len(h)}]).to_parquet(hf / f"shard_{k}.parquet")
        if h is not None:
            (hf / "work" / k / "a4").mkdir(parents=True)
            h.to_csv(hf / "work" / k / "a4" / "history.csv", index=False)
    return build_labels(hf, [hf / "work"]).set_index("design_id")


def test_window_stats():
    s = window_stats(_hist(cl_amp=1e-3, cd_amp=5e-5))
    assert s["cl_half"] == pytest.approx(1e-3, rel=0.01) and s["cd_half"] == pytest.approx(5e-5, rel=0.01)
    assert s["cl_w"] == pytest.approx(1.0) and s["cm_w"] == pytest.approx(-0.05)  # CMz is nose-down
    assert np.isnan(window_stats(_hist(n=2999))["cl_w"])  # shorter than SKIP + WINDOW


def test_steadiest_window_beats_a_late_oscillation_and_ignores_startup():
    h = _hist(n=10000)
    h.loc[:1999, "CL"] = 7.0  # perfectly flat start-up value: must not be picked
    h.loc[2000:3999, "CL"] = np.linspace(1.5, 1.0, 2000)
    # the ramp reaches 1.0 at row 3999, so the first steady window ends at iteration 4999
    h.loc[6000:, "CL"] += 0.08 * np.sin(np.arange(4000) / 40)
    s = window_stats(h)
    assert s["cl_w"] == pytest.approx(1.0, abs=1e-6) and 4999 <= s["end_iter"] <= 6001


def test_label_rule(tmp_path):
    df = _run(tmp_path, {
        "conv": (0, "train", "converged", _hist()), "flat": (1, "train", "max_iter", _hist(cl_amp=1.9e-3, cd_amp=9e-5)),
        "cl": (2, "train", "oscillating", _hist(cl_amp=2.2e-3)), "cd": (3, "train", "oscillating", _hist(cd_amp=1.2e-4)),
        "none": (4, "train", "oscillating", None), "div": (5, "train", "diverged", _hist())})
    assert df.flat.to_dict() == {0: False, 1: True, 2: False, 3: False, 4: False, 5: False}
    assert df.cl[1] == pytest.approx(1.0) and df.cd[1] == pytest.approx(0.02) and df.cm[1] == pytest.approx(-0.05)
    assert df.cl[0] == 9.0  # a converged point keeps its own final value


def test_history_from_another_run_is_ignored(tmp_path):
    hf = tmp_path / "hf"
    _run(tmp_path, {"a": (0, "train", "max_iter", _hist())})
    f = hf / "shard_a.parquet"
    pd.read_parquet(f).assign(iters=2999).to_parquet(f)
    assert not build_labels(hf, [hf / "work"]).flat.any()


def test_lock_and_rules(tmp_path):
    df = _run(tmp_path, {"p": (0, "train", "converged", _hist()), "v": (1, "val", "max_iter", _hist()),
                         "t": (2, "test", "converged", _hist())}).reset_index()
    path = tmp_path / "labels.parquet"
    df.to_parquet(path)
    repo = tmp_path / "repo"
    repo.mkdir()
    frozen = repo / "frozen.json"
    git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                    check=True, capture_output=True)
    git("init")
    pool = load_hf(path, "pool", frozen=frozen)
    assert set(pool.design_id) == {0, 1} and pool.usable.all()
    assert load_hf(path, "pool", "strict", frozen).usable.tolist() == [True, False]
    for step in (lambda: None, lambda: frozen.write_text("{}"), lambda: git("add", ".")):
        step()
        with pytest.raises(TestLocked):
            load_hf(path, "test", frozen=frozen)
    git("commit", "-m", "x")
    assert load_hf(path, "test", frozen=frozen).design_id.tolist() == [2]
    frozen.write_text("{ }")  # edited after the commit
    with pytest.raises(TestLocked):
        load_hf(path, "test", frozen=frozen)


def test_feature_scaling_and_targets():
    lo = pd.DataFrame([dict(zip(C, BOUNDS[:, 0])) | {"re": 1e6, "alpha": -4.0, "cl": 0.5, "cd": 0.01, "cm": -0.1}])
    hi = pd.DataFrame([dict(zip(C, BOUNDS[:, 1])) | {"re": 6e6, "alpha": 18.0, "cl": 0.5, "cd": 0.01, "cm": -0.1}])
    assert np.allclose(features(lo), -1) and np.allclose(features(hi), 1)
    assert np.allclose(targets(lo), [[0.5, np.log(0.01), -0.1]])


def test_draws_are_nested():
    ids = np.repeat(np.arange(100), 7)
    big = draw_airfoils(ids, 57, 3)
    assert len(set(big)) == 57 and (draw_airfoils(ids, 14, 3) == big[:14]).all()
    assert set(draw_airfoils(ids, 14, 4)) != set(big[:14])
    with pytest.raises(ValueError):
        draw_airfoils(ids, 101, 0)
