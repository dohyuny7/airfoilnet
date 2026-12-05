import pytest

from airfoilnet.reference import load_reference


@pytest.mark.parametrize("name", ["tmr_naca0012_sa", "ladson_naca0012", "tmr_naca4412"])
def test_reference_files_load(name):
    df = load_reference(name)
    assert {"re", "mach", "alpha", "cl", "cd", "source"} <= set(df.columns) and len(df) > 0


def test_unknown_reference_raises():
    with pytest.raises(FileNotFoundError):
        load_reference("nope")
