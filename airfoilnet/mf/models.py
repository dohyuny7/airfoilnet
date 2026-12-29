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

from airfoilnet.mf.data import ALPHA_HALF, ALPHA_MID, features, targets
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


class Calibration:
    """std^2 = exp(a) var + exp(q(alpha)), q quadratic: errors near stall are far larger than in attached flow, and one
    constant fitted to both makes attached-flow bands much too wide. Fitted by Gaussian likelihood on held-out
    residuals, clipped at CLIP robust sigmas in each alpha band so a few stall misses do not set the width everywhere.
    """
    CLIP = 4.0

    def fit(self, res: np.ndarray, var: np.ndarray, alpha: np.ndarray) -> "Calibration":
        self.s2 = max(np.mean(res**2), 1e-12)
        order = np.argsort(alpha, kind="stable")
        res = res.copy()
        for i in np.array_split(order, max(min(6, len(res) // 20), 1)):
            lim = self.CLIP * 1.4826 * np.median(np.abs(res[i]))
            if lim > 0:
                res[i] = np.clip(res[i], -lim, lim)

        def nll(p):
            v = self._var(p, var, alpha)
            return np.mean(np.log(v / self.s2) + res**2 / v) + 1e-2 * np.sum(p**2)  # weak prior: few-point budgets

        self.p = minimize(nll, np.zeros(4), method="L-BFGS-B", bounds=[(-8, 8)] * 4).x
        return self

    def _var(self, p, var, alpha):
        t = np.clip((alpha - ALPHA_MID) / ALPHA_HALF, -1, 1)
        return np.exp(p[0]) * var + self.s2 * np.exp(np.clip(p[1] + p[2] * t + p[3] * t**2, -12, 6))

    def std(self, var: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        return np.sqrt(self._var(self.p, var, alpha))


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
        a = df.alpha.to_numpy(float)
        self.cal = [Calibration().fit(oof[:, :, j].mean(1) - y[:, j], oof[:, :, j].var(1), a) for j in range(3)]
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        p = self._members(df)
        a, v = df.alpha.to_numpy(float), p.var(0)
        return p.mean(0), np.column_stack([c.std(v[:, j], a) for j, c in enumerate(self.cal)])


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

    def save(self, path) -> None:
        """Weights, output scaling and band calibration: all that predict() needs."""
        torch.save({"shape": {k: int(v) for k, v in self.net.shape.items()}, "state": self.net.state_dict(),
                    "shift": self.shift.tolist(), "scale": self.scale.tolist(), "hp": self.hp,
                    "cal": [{"p": c.p.tolist(), "s2": float(c.s2)} for c in self.cal]}, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "TransferNet":
        """A model for predict() only: it holds no XFOIL surrogate, so it cannot be refitted."""
        d = torch.load(path, map_location=device, weights_only=True)
        self = cls(None, device, **d["hp"])
        self.net = EnsembleMLP(**d["shape"]).to(device)
        self.net.load_state_dict(d["state"])
        self.shift, self.scale = np.array(d["shift"]), np.array(d["scale"])
        self.cal = []
        for c in d["cal"]:
            self.cal.append(Calibration())
            self.cal[-1].p, self.cal[-1].s2 = np.array(c["p"]), c["s2"]
        return self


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
        a = df.alpha.to_numpy(float)
        self.cal = [Calibration().fit(*g.held_out(fold), a) for g in self.gps]
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x, h = features(df), self._basis(df)
        out = [g.predict(x, h[j]) for j, g in enumerate(self.gps)]
        a = df.alpha.to_numpy(float)
        return (np.column_stack([m for m, _ in out]),
                np.column_stack([c.std(s**2, a) for c, (_, s) in zip(self.cal, out)]))


class CoKriging(HFGP):
    """RANS = b0 + rho f_LF(x) + GP(x), per coefficient."""

    def _basis(self, df):
        f = (self.lf.predict(df) - self.lf.mean) / self.lf.std
        return [np.column_stack([np.ones(len(df)), f[:, j]]) for j in range(3)]


MODELS = {"hf_nn": HFNet, "hf_gp": HFGP, "delta": DeltaNet, "transfer": TransferNet, "cokriging": CoKriging}
