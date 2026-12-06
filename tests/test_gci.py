import numpy as np
import pytest

from airfoilnet.hf.gci import gci


def test_gci_recovers_second_order():
    h = np.array([1.0, 2**0.5, 2.0]); f = 0.5 + 0.1 * h**2
    out = gci(f, (1 / h**2 * 1e5).astype(int))
    assert out["p"] == pytest.approx(2.0, abs=0.05) and out["f_ext"] == pytest.approx(0.5, abs=1e-4)


def test_gci_flags_oscillatory_convergence():
    assert gci([1.0, 1.1, 0.95], [400000, 200000, 100000])["monotonic"] is False


@pytest.mark.parametrize("p", [0.8, 1.32, 2.0, 3.45])
def test_gci_unequal_ratios_recover_order(p):
    n = np.array([4e5, 2e5, 2.5e4])  # r21 = 1.41, r32 = 2.83 (r32 / r21 = 2)
    h = (n[0] / n) ** 0.5
    out = gci(1 + 0.1 * h**p, n.astype(int))
    assert out["converged"] and out["p"] == pytest.approx(p, rel=1e-6) and out["f_ext"] == pytest.approx(1.0, rel=1e-9)


def test_gci_zero_fine_value_gives_nan_relative_gci():
    out = gci([0.0, 0.01, 0.03], [400000, 200000, 100000])
    assert np.isnan(out["gci_fine"]) and np.isfinite(out["p"])


def test_gci_diverging_triplet_not_converged():
    out = gci([1.0, 1.1, 1.15], [4e5, 2e5, 1e5])  # |e21| = 0.1 > |e32| = 0.05: error grows on refinement
    assert out["converged"] is False and np.isnan(out["p"]) and np.isnan(out["gci_fine"])
