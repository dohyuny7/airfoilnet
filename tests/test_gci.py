import numpy as np
import pytest

from airfoilnet.hf.gci import gci


def test_gci_recovers_second_order():
    h = np.array([1.0, 2**0.5, 2.0]); f = 0.5 + 0.1 * h**2
    out = gci(f, (1 / h**2 * 1e5).astype(int))
    assert out["p"] == pytest.approx(2.0, abs=0.05) and out["f_ext"] == pytest.approx(0.5, abs=1e-4)


def test_gci_flags_oscillatory_convergence():
    assert gci([1.0, 1.1, 0.95], [400000, 200000, 100000])["monotonic"] is False
