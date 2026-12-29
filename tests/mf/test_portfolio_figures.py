import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from airfoilnet.mf.data import C

ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location("portfolio_figures", ROOT / "scripts" / "portfolio_figures.py")
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)


def test_surrogate_matches_pytorch():
    k = json.loads((ROOT / "tests" / "web" / "check.json").read_text())
    df = pd.DataFrame(k["c"], columns=C).assign(re=k["re"], alpha=k["alpha"])
    assert np.abs(pf.xfoil_surrogate(df) - np.array(k["xfoil"])).max() < 3e-3  # weights are stored in half precision


def test_middle_polar_ignores_post_stall():
    d = pd.DataFrame({"design_id": [1, 2, 3, 1], "re": 1e6, "cd": 0.01, "regime": ["attached"] * 3 + ["post_stall"],
                      "lncd_mean": np.log([0.011, 0.012, 0.013, 0.9])})
    assert pf.middle_polar(d) == (2, 1e6)
