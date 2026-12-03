import numpy as np

from airfoilnet.geometry.cst import fit_cst
from airfoilnet.geometry.naca import naca4
from airfoilnet.geometry.named import NAMED, named_cst
from airfoilnet.geometry.sampling import BOUNDS, assign_splits, is_valid, sample_designs


def test_all_samples_valid():
    for row in sample_designs(500, 0):
        assert is_valid(row[:7], row[7:])


def test_reproducible():
    a = sample_designs(50, 0)
    assert a.shape == (50, 14)
    assert np.array_equal(a, sample_designs(50, 0))
    assert not np.array_equal(a, sample_designs(50, 1))


def test_rejects_thick():
    u, l = fit_cst(naca4("0020"))  # symmetric, LE already at min-x
    assert not is_valid(u, l)


def test_rejects_crossover():
    u, l = named_cst("naca0012")
    assert is_valid(u, l)
    assert not is_valid(l, u)


def test_named_airfoils_inside_bounds():
    for n in NAMED:
        c = np.concatenate(named_cst(n))
        assert np.all((c >= BOUNDS[:, 0]) & (c <= BOUNDS[:, 1])), n


def test_splits_by_design():
    ids = np.arange(10_000)
    s = assign_splits(ids)
    assert np.array_equal(s, assign_splits(ids))
    for k, p in (("train", 0.8), ("val", 0.1), ("test", 0.1)):
        assert abs(np.mean(s == k) - p) < 0.02


def test_splits_stable_across_subsets_and_order():
    ids = np.arange(10_000)
    s = assign_splits(ids)
    assert np.array_equal(assign_splits(ids[::3]), s[::3])
    perm = np.random.default_rng(1).permutation(ids)
    assert np.array_equal(assign_splits(perm), s[perm])
