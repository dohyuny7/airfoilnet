import pytest

pytest.importorskip("torch")

import numpy as np
import pandas as pd

from airfoilnet.geometry.sampling import BOUNDS
from airfoilnet.mf.data import C, features, targets
from airfoilnet.mf.gp import GP
from airfoilnet.mf.models import MODELS, Calibration, airfoil_folds
from airfoilnet.mf.surrogate import LFSurrogate


def _points(n_airfoils, n_alpha, seed, id0=0, hf=False):
    """Synthetic polars. "RANS" = smooth function of "XFOIL": Cl x 0.95 - 0.02, Cd +5% with a camber trend."""
    rng = np.random.default_rng(seed)
    c = np.repeat(rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1], (n_airfoils, 14)), n_alpha, 0)
    df = pd.DataFrame(c, columns=C)
    df["design_id"] = id0 + np.repeat(np.arange(n_airfoils), n_alpha)
    df["re"] = np.repeat(10 ** rng.uniform(6, np.log10(6e6), n_airfoils), n_alpha)
    df["alpha"] = np.concatenate([np.sort(rng.choice(np.arange(-4.0, 19), n_alpha, replace=False))
                                  for _ in range(n_airfoils)])
    x = features(df)
    camber = x[:, :14].mean(1)
    df["cl"] = 0.8 + 1.1 * x[:, 15] + 1.5 * camber - 0.3 * np.maximum(x[:, 15], 0) ** 3
    df["cd"] = np.exp(-4.6 - 0.1 * x[:, 14] + 0.5 * x[:, 15] ** 2 + 0.6 * camber * x[:, 15])
    df["cm"] = -0.05 - 0.1 * camber
    if hf:
        df["cl"], df["cd"] = 0.95 * df.cl - 0.02, df.cd * np.exp(0.05 + 0.1 * camber)
    df["usable"] = True
    return df


@pytest.fixture(scope="module")
def lf():
    return LFSurrogate(members=2, width=48, depth=2).fit(_points(600, 12, 0), _points(60, 12, 1, 10000), epochs=60,
                                                         lr=3e-3, batch=512)


@pytest.fixture(scope="module")
def test_set():
    return _points(20, 15, 2, 20000, hf=True)


def _mae(model, df):
    return np.abs(model.predict(df)[0] - targets(df)).mean(0)


def test_surrogate_round_trip(lf, tmp_path):
    df = _points(20, 15, 3, 30000)
    assert (np.abs(lf.predict(df) - targets(df)).mean(0) < [0.02, 0.02, 0.005]).all()
    lf.save(tmp_path / "lf.pt")
    assert np.allclose(LFSurrogate.load(tmp_path / "lf.pt").predict(df), lf.predict(df))
    with pytest.raises(ValueError, match="share airfoils"):
        LFSurrogate().fit(df, df)


@pytest.mark.parametrize("name", ["delta", "transfer", "cokriging"])
def test_recovers_a_known_correction(lf, test_set, name):
    train = _points(30, 7, 4, hf=True)
    m = MODELS[name](lf).fit(train, 0)
    raw = np.abs(lf.predict(test_set) - targets(test_set)).mean(0)
    assert (_mae(m, test_set)[:2] < 0.5 * raw[:2]).all()
    assert (_mae(m, test_set)[0] < _mae(MODELS["hf_nn"](lf).fit(train, 0), test_set)[0])


@pytest.mark.parametrize("name", list(MODELS))
def test_smallest_budget_with_unusable_points(lf, test_set, name):
    train = _points(4, 7, 5, hf=True)
    bad = train.index[[1, 8, 9]]
    train.loc[bad, "usable"], train.loc[bad, ["cl", "cd", "cm"]] = False, np.nan
    a, b = (MODELS[name](lf).fit(train, 3).predict(test_set) for _ in range(2))
    assert a[0].shape == a[1].shape == (300, 3) and np.isfinite(a[0]).all() and (a[1] > 0).all()
    assert np.allclose(a[0], b[0], rtol=1e-3, atol=1e-3)  # repeatable for a fixed seed


@pytest.mark.parametrize("name", ["hf_nn", "delta", "cokriging"])
def test_intervals_are_roughly_calibrated(lf, test_set, name):
    mean, std = MODELS[name](lf).fit(_points(30, 7, 4, hf=True), 0).predict(test_set)
    z = (np.abs(mean - targets(test_set)) < 1.96 * std).mean(0)
    assert (z[:2] > 0.7).all()


def test_folds_never_split_an_airfoil():
    ids = np.repeat([5, 9, 2, 7], 3)
    f = airfoil_folds(ids, 5, 0)
    assert len(set(f)) == 4 and all(len(set(f[ids == i])) == 1 for i in set(ids))
    with pytest.raises(ValueError):
        airfoil_folds(np.zeros(5), 5, 0)


def test_gp_group_formula_matches_refitting():
    """held_out (closed form) equals conditioning on the other groups with the same hyperparameters."""
    rng = np.random.default_rng(0)
    x, g = rng.uniform(-1, 1, (24, 2)), np.repeat(np.arange(4), 6)
    h = np.column_stack([np.ones(24), x[:, 0]])
    y = np.sin(2 * x[:, 0]) + x[:, 1] + 0.05 * rng.normal(size=24)
    gp = GP([0, 1]).fit(x, h, y)
    res, var = gp.held_out(g)
    sub = GP([0, 1])
    k = g != 2
    sub.x, sub.h, sub.y, sub.m, sub.s, sub.p = gp.x[k], gp.h[k], gp.y[k], gp.m, gp.s, gp.p
    sub.lk, sub.kh, sub.lh, sub.beta = sub._solve(sub.p)
    import torch
    sub.alpha = torch.cholesky_solve(sub.y[:, None] - sub.h @ sub.beta, sub.lk)
    mean, std = sub.predict(x[~k], h[~k])
    assert np.allclose(mean - y[~k], res[~k], rtol=1e-4) and np.allclose(std**2, var[~k], rtol=1e-4)


def test_calibration_follows_alpha_and_ignores_a_few_outliers():
    """Errors 20 times larger at high alpha, plus 2% gross misses: each regime still gets about its own width."""
    rng = np.random.default_rng(0)
    alpha = rng.uniform(-4, 18, 600)
    true = 0.01 * np.exp(3 * np.clip((alpha - 7) / 11, 0, 1))
    res = true * rng.normal(size=600)
    res[rng.choice(600, 12, replace=False)] = 2.0
    std = Calibration().fit(res, np.zeros(600), alpha).std(np.zeros(600), alpha)
    for m in (alpha < 5, alpha > 13):
        assert 0.7 < np.median(std[m] / true[m]) < 1.8


def test_transfer_round_trip(lf, test_set, tmp_path):
    m = MODELS["transfer"](lf, epochs=20).fit(_points(8, 7, 5, 40000, hf=True))
    m.save(tmp_path / "t.pt")
    for a, b in zip(MODELS["transfer"].load(tmp_path / "t.pt").predict(test_set), m.predict(test_set)):
        assert np.allclose(a, b, rtol=0, atol=1e-6)
