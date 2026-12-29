import pandas as pd
import pytest

from airfoilnet.hf.vv import clmax, curve_errors


def test_errors_and_clmax():
    src = pd.DataFrame({"alpha": [0, 10, 20], "cl": [0.0, 1.0, 2.0], "cd": [0.01, 0.02, 0.03]})
    ref = pd.DataFrame({"alpha": [5, 9, 15, 17], "cl": [0.4, 0.8, 1.6, 1.7], "cd": [0.015, 0.02, 0.025, 0.03]})
    e = curve_errors(src, ref, amax=10, near_span=4)
    assert e["n_lo"] == 2 and e["n_near"] == 2  # near = [13, 17]: points 15 and 17
    assert e["cl_near"] == pytest.approx(((1.5 - 1.6) + (1.7 - 1.7)) / 2)
    assert e["cl_lo"] == pytest.approx(((0.5 - 0.4) + (0.9 - 0.8)) / 2)
    assert e["cd_lo"] == pytest.approx(1e4 * ((0.015 - 0.015) + (0.019 - 0.02)) / 2)
    assert clmax(src) == (2.0, 20.0)


def test_empty_source_column_gives_nan():
    src = pd.DataFrame({"alpha": [0, 10], "cl": [0.0, 1.0], "cd": [None, None]})
    ref = pd.DataFrame({"alpha": [5], "cl": [0.5], "cd": [0.01]})
    assert pd.isna(curve_errors(src, ref)["cd_lo"])
