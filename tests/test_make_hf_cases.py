"""Phase 3 cases table: one row per point, so an interrupted run loses only the points in flight."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "make_hf_cases", Path(__file__).parents[1] / "scripts" / "make_hf_cases.py")
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)


def test_one_row_per_point_with_unique_keys():
    rng = np.random.default_rng(1)
    n = mk.N_TRAIN + mk.N_TEST
    des = pd.DataFrame(rng.random((n, 14)), columns=mk.C).assign(
        design_id=range(n), split=["train"] * mk.N_TRAIN + ["test"] * mk.N_TEST)
    lf = pd.concat([des.assign(re=re) for re in (1e6, 3e6, 6e6)])
    df = mk.build(lf)
    n_test_polars = 2 * (mk.N_TEST + len(mk.NAMED))
    assert len(df) == mk.N_TRAIN * mk.TRAIN_N_ALPHA + n_test_polars * len(mk.TEST_ALPHAS)
    assert (df.alphas.map(len) == 1).all()
    assert df.case_key.is_unique and df.case_key.str.fullmatch(r"[\w.+-]+").all()
    assert df.tier.is_monotonic_increasing
