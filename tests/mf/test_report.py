import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location("mf_report", Path(__file__).parents[2] / "scripts" / "mf_report.py")
mf_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf_report)


def test_score_one():
    df = pd.DataFrame({"design_id": 0, "re": 1e6, "alpha": [0.0, 8.0, 12.0, 16.0], "cl": [0.0, 0.9, 1.3, 0.8],
                       "cd": [0.01, 0.01, 0.02, 0.1], "cm": 0.0, "regime": ["attached", "near_stall", "near_stall", "post_stall"]})
    mean = np.column_stack([df.cl + [0.1, 0.0, -0.1, 5.0], np.log(df.cd + [0.001, 0, 0, 0]), df.cm])
    mean[1] = np.nan  # a model with no answer there is scored on the rest
    err, peak, cov = mf_report.score_one(df, mean, np.full((4, 3), 0.05))
    err = err.set_index("regime")
    assert err.n.to_dict() == {"attached": 1, "near_stall": 1, "post_stall": 1, "pre_stall": 2}
    assert err.dcl_mae["pre_stall"] == pytest.approx(0.1) and err.dcl_bias["pre_stall"] == pytest.approx(0)
    assert err.dcd_mae["attached"] == pytest.approx(10) and peak["dalpha_mae"] == 4
    assert cov[2]["level"] == 0.95 and cov[2]["cl"] == 0 and cov[2]["cm"] == 1  # post-stall left out
