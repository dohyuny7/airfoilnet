import numpy as np

from airfoilnet.geometry.cst import cst_coords, cst_surfaces, fit_cst, max_thickness

rng = np.random.default_rng(0)


def test_symmetric_coeffs_give_symmetric_airfoil():
    u = rng.uniform(0.05, 0.3, 7)
    x = np.linspace(0, 1, 50)
    zu, zl = cst_surfaces(u, -u, x)
    assert np.allclose(zu, -zl, atol=1e-12)


def test_trailing_edge_gap():
    zu, zl = cst_surfaces(rng.uniform(0.05, 0.3, 7), -rng.uniform(0.05, 0.3, 7), np.array([1.0]))
    assert abs((zu - zl)[0] - 0.0025) < 1e-12


def test_leading_edge_at_origin():
    c = cst_coords(rng.uniform(0.05, 0.3, 7), -rng.uniform(0.05, 0.3, 7))
    assert np.allclose(c[np.argmin(c[:, 0])], [0, 0], atol=1e-12)


def test_fit_roundtrip():
    u, l = rng.uniform(0.05, 0.3, 7), -rng.uniform(0.05, 0.3, 7)
    fu, fl = fit_cst(cst_coords(u, l))
    assert np.allclose(fu, u, atol=1e-8) and np.allclose(fl, l, atol=1e-8)


def test_coords_shape_and_order():
    c = cst_coords(rng.uniform(0.05, 0.3, 7), -rng.uniform(0.05, 0.3, 7))
    assert c.shape == (321, 2)
    assert c[0, 0] == 1 and c[-1, 0] == 1
    i = np.argmin(c[:, 0])
    assert np.all(np.diff(c[: i + 1, 0]) < 0) and np.all(np.diff(c[i:, 0]) > 0)


def test_max_thickness():
    u = np.full(7, 0.2)
    assert 0.1 < max_thickness(u, -u) < 0.2
