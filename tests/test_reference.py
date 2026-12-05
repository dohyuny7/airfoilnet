import pandas as pd
import pytest

from airfoilnet.reference import _DATA, load_reference


@pytest.mark.parametrize("name", ["tmr_naca0012_sa", "tmr_naca0012_sa_897x257", "ladson_naca0012", "tmr_naca4412"])
def test_reference_files_load(name):
    df = load_reference(name)
    assert {"re", "mach", "alpha", "cl", "cd", "source"} <= set(df.columns) and len(df) > 0


def test_unknown_reference_raises():
    with pytest.raises(FileNotFoundError):
        load_reference("nope")


def test_sa_alpha0_cl_is_zero():
    df = load_reference("tmr_naca0012_sa_897x257")
    assert (df[df.alpha == 0].cl == 0).all()


def test_sa_finest_grid_label():
    assert load_reference("tmr_naca0012_sa").grid.str.startswith("N=14").all()


@pytest.mark.parametrize("path", sorted(_DATA.glob("*.csv")), ids=lambda p: p.stem)
def test_all_csvs_well_formed(path):
    df = load_reference(path.stem)
    assert not df.isna().all(axis=1).any()
    num = [c for c in ("re", "mach", "alpha", "cl", "cd", "x", "y", "cp") if c in df.columns]
    assert num and all(pd.api.types.is_float_dtype(df[c]) or pd.api.types.is_integer_dtype(df[c]) for c in num)


def test_ladson_values():
    df = load_reference("ladson_naca0012")
    assert (df.re == 6e6).all() and (df.mach == 0.15).all() and len(df) == 53
    assert df.alpha.between(-5, 20).all() and df.cd.between(0.007, 0.5).all()
    assert df.condition.str.startswith("tripped").all()
