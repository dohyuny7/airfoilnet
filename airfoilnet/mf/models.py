"""The RANS-trained models of spec 7.6 behind one interface.

    model = MODELS[name](lf, device, **hp).fit(df, seed);  mean, std = model.predict(df)

df: rows from data.load_hf (fit uses only `usable` ones). mean, std: (n, 3) for Cl, ln Cd, Cm. lf is a fitted
LFSurrogate; the two RANS-only models ignore it.

Networks: members = folds x repeats. Each member trains without one fold of airfoils and stops at its best epoch on
that fold, so early stopping spends no RANS points beyond the budget. The held-out predictions also calibrate std.
They are slightly optimistic because the same fold picks the epoch.
"""
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from airfoilnet.mf.data import features, targets
from airfoilnet.mf.gp import GP
from airfoilnet.mf.nets import EnsembleMLP, train_members

FOLDS, REPEATS = 5, 3


def airfoil_folds(ids: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold index per row; all rows of an airfoil share one. Uses fewer folds when there are fewer airfoils."""
    u = np.unique(ids)
    if len(u) < 2:
        raise ValueError("need at least 2 airfoils")
    fold = np.random.default_rng(seed).permutation(len(u)) % min(k, len(u))
    return fold[np.searchsorted(u, ids)]


def _calibrate(res: np.ndarray, var: np.ndarray) -> tuple[float, float]:
    """(a, b) of std^2 = a var + b, by Gaussian likelihood on held-out residuals."""
    s2 = max(np.mean(res**2), 1e-12)
    nll = lambda p: np.mean(np.log(v := np.exp(p[0]) * var + np.exp(p[1]) * s2) + res**2 / v)
    p = minimize(nll, [0.0, -1.0], method="Nelder-Mead", bounds=[(-10, 10), (-10, 5)]).x
    return float(np.exp(p[0])), float(np.exp(p[1]) * s2)


class _Net:
    def __init__(self, lf=None, device="cpu", width=64, depth=2, lr=3e-3, weight_decay=1e-2, epochs=1000):
        self.lf, self.device = lf, device
        self.hp = dict(width=width, depth=depth, lr=lr, weight_decay=weight_decay, epochs=epochs)

    def _inputs(self, df):
        return features(df)

    def _offset(self, df):
        return 0.0

    def _scale(self, r):
        """(shift, scale) that standardizes the training target."""
        return r.mean(0), np.maximum(r.std(0), 1e-6)

    def _net(self, members, n_in, seed):
        return EnsembleMLP(members, n_in, 3, self.hp["width"], self.hp["depth"], seed)

    def _train_args(self):
        return {k: self.hp[k] for k in ("lr", "weight_decay", "epochs")}

    def _t(self, a):
        return torch.as_tensor(a, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def _members(self, df):
        out = self.net(self._t(self._inputs(df))).cpu().numpy().astype(float)
        return out * self.scale + self.shift + self._offset(df)

    def fit(self, df: pd.DataFrame, seed: int = 0):
        df = df[df.usable].reset_index(drop=True)
        fold = airfoil_folds(df.design_id.to_numpy(), FOLDS, seed)
        k = fold.max() + 1
        held = np.arange(k * REPEATS)[:, None] % k == fold  # (members, n)
        y = targets(df)
        r = y - self._offset(df)
        self.shift, self.scale = self._scale(r)
        x = self._t(self._inputs(df))
        self.net = self._net(k * REPEATS, x.shape[1], seed).to(self.device)
        v = torch.as_tensor(held, device=self.device)
        train_members(self.net, x, self._t((r - self.shift) / self.scale), ~v, v, seed=seed, **self._train_args())
        p = self._members(df)
        oof = np.stack([p[held[:, i], i] for i in range(len(df))])  # (n, REPEATS, 3)
        self.cal = np.array([_calibrate(oof[:, :, j].mean(1) - y[:, j], oof[:, :, j].var(1)) for j in range(3)])
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        p = self._members(df)
        return p.mean(0), np.sqrt(self.cal[:, 0] * p.var(0) + self.cal[:, 1])


class HFNet(_Net):
    """RANS only, neural."""


class DeltaNet(_Net):
    """RANS = f_LF(x) + correction(x, f_LF(x)). The correction starts at zero, so little data means little change."""

    def _offset(self, df):
        return self.lf.predict(df)

    def _inputs(self, df):
        return np.hstack([features(df), (self.lf.predict(df) - self.lf.mean) / self.lf.std])

    def _scale(self, r):
        return np.zeros(3), np.maximum(np.sqrt((r**2).mean(0)), 1e-6)

    def _net(self, members, n_in, seed):
        net = super()._net(members, n_in, seed)
        torch.nn.init.zeros_(net.w[-1])
        return net


class TransferNet(_Net):
    """The XFOIL surrogate's networks fine-tuned on RANS, held near their starting weights by an L2 anchor."""

    def __init__(self, lf, device="cpu", lr=3e-4, anchor=1e-2, epochs=1000):
        self.lf, self.device = lf, device
        self.hp = dict(lr=lr, anchor=anchor, epochs=epochs)

    def _scale(self, r):
        return self.lf.mean, self.lf.std

    def _net(self, members, n_in, seed):
        net = EnsembleMLP(**{**self.lf.net.shape, "members": members})
        src = np.random.default_rng(seed).permutation(members) % self.lf.net.shape["members"]
        net.load_state_dict({k: v[torch.as_tensor(src, device=v.device)] for k, v in self.lf.net.state_dict().items()})
        return net

    def _train_args(self):
        return self.hp


class HFGP:
    """RANS only, Gaussian process: one GP per coefficient."""

    def __init__(self, lf=None, device="cpu", ard=True):
        self.lf, self.hp = lf, dict(ard=ard)  # runs on the CPU in float64: at most 700 points
        self.groups = list(range(16)) if ard else [0] * 14 + [1, 2]

    def _basis(self, df):
        return [np.ones((len(df), 1))] * 3

    def fit(self, df: pd.DataFrame, seed: int = 0):
        df = df[df.usable].reset_index(drop=True)
        x, y, h = features(df), targets(df), self._basis(df)
        fold = airfoil_folds(df.design_id.to_numpy(), FOLDS, seed)
        self.gps = [GP(self.groups).fit(x, h[j], y[:, j]) for j in range(3)]
        self.k = np.array([np.sqrt(np.mean(g.held_out_z(fold) ** 2)) for g in self.gps])
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x, h = features(df), self._basis(df)
        out = [g.predict(x, h[j]) for j, g in enumerate(self.gps)]
        return np.column_stack([m for m, _ in out]), np.column_stack([s for _, s in out]) * self.k


class CoKriging(HFGP):
    """RANS = b0 + rho f_LF(x) + GP(x), per coefficient."""

    def _basis(self, df):
        f = (self.lf.predict(df) - self.lf.mean) / self.lf.std
        return [np.column_stack([np.ones(len(df)), f[:, j]]) for j in range(3)]


MODELS = {"hf_nn": HFNet, "hf_gp": HFGP, "delta": DeltaNet, "transfer": TransferNet, "cokriging": CoKriging}
