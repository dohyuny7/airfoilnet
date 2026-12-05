from pathlib import Path

import pandas as pd

_DATA = Path(__file__).resolve().parents[1] / "data" / "reference"


def load_reference(name: str) -> pd.DataFrame:
    """V&V reference table data/reference/<name>.csv; NaN where a source lacks a value."""
    return pd.read_csv(_DATA / f"{name}.csv")
