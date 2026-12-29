import numpy as np
import pandas as pd
import pytest

from airfoilnet.geometry.sampling import sample_designs
from airfoilnet.mf import baselines
from airfoilnet.mf.data import C


def _df(ids, alphas):
    des = sample_designs(3, 0)
    return pd.DataFrame([dict(zip(C, des[i % 3])) | {"design_id": i, "re": 3e6, "alpha": a} for i in ids for a in alphas])


def test_raw_xfoil_order_failures_and_named(tmp_path, monkeypatch):
    lf = _df([1], [2.0, 4.0]).assign(cl=[0.2, 0.4], cd=[0.008, 0.009], cm=-0.05, converged=[True, False])
    lf.to_parquet(tmp_path / "shard_0000.parquet")
    runs = []

    def fake(coords, re, alphas, transition):
        runs.append((re, transition))
        return pd.DataFrame({"alpha": alphas, "cl": 0.1 * alphas, "cd": 0.01, "cm": 0.0, "converged": True})

    monkeypatch.setattr(baselines, "run_polar", fake)
    out = baselines.raw_xfoil(_df([100000, 1], [4.0, 2.0]), tmp_path)
    assert out[:, 0] == pytest.approx([0.4, 0.2, np.nan, 0.2], nan_ok=True)
    assert np.isnan(out[2]).all() and out[3, 1] == pytest.approx(np.log(0.008))
    assert runs == [(3e6, "tripped")]


def test_neuralfoil_plausible_and_in_row_order():
    pytest.importorskip("aerosandbox")
    df = _df([0, 1], [-4.0, 0.0, 6.0]).sample(frac=1, random_state=0)
    out = baselines.neuralfoil(df, "large")
    slope = [np.ptp(out[(df.design_id == i).to_numpy(), 0]) / 10 for i in (0, 1)]
    assert slope == pytest.approx([0.11, 0.11], abs=0.015)  # per degree
    assert ((np.exp(out[:, 1]) > 0.005) & (np.exp(out[:, 1]) < 0.02)).all()
