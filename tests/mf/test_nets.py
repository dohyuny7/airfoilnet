import pytest

pytest.importorskip("torch")
import numpy as np
import torch

from airfoilnet.mf.nets import EnsembleMLP, train_members


def test_members_train_independently():
    """A member gets the same weights whether or not other members train beside it."""
    x = torch.linspace(-1, 1, 64)[:, None]
    y = torch.sin(3 * x)
    val = (torch.arange(64) % 4 == torch.arange(2)[:, None])
    a, b = EnsembleMLP(2, 1, 1, 16, 2, seed=1), EnsembleMLP(1, 1, 1, 16, 2)
    with torch.no_grad():
        for p, q in zip(b.parameters(), a.parameters()):
            p.copy_(q[1:])
    train_members(a, x, y, ~val, val, epochs=50, lr=1e-2)
    train_members(b, x, y, ~val[1:], val[1:], epochs=50, lr=1e-2)
    assert torch.allclose(a(x)[1], b(x)[0], atol=1e-4)


def test_fits_a_curve_in_minibatches():
    x = torch.linspace(-1, 1, 256)[:, None]
    y = torch.sin(3 * x)
    val = (torch.arange(256) % 5 == 0).expand(3, -1)
    net = EnsembleMLP(3, 1, 1, 32, 2)
    best = train_members(net, x, y, ~val, val, epochs=200, lr=1e-2, batch=64)
    assert (best < 0.02).all() and torch.isclose((net(x[val[0]]) - y[val[0]]).abs().mean((1, 2)), best, atol=1e-5).all()


def test_bad_training_keeps_the_starting_weights():
    """Epoch 0 is a candidate: validation data that training only hurts leaves the net unchanged."""
    x = torch.linspace(-1, 1, 20)[:, None]
    net = EnsembleMLP(1, 1, 1, 8, 1)
    y0 = net(x).detach()[0]
    val = torch.arange(20)[None] >= 10
    y = torch.where(val[0][:, None], y0, y0 + 5)
    train_members(net, x, y, ~val, val, epochs=20, lr=1e-2)
    assert np.allclose(net(x).detach()[0], y0)
