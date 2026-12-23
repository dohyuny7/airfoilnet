"""XFOIL surrogate: an MLP ensemble on the tripped XFOIL set. The low-fidelity level of every multi-fidelity model."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from airfoilnet.mf.data import features, targets
from airfoilnet.mf.nets import EnsembleMLP, train_members


class LFSurrogate:
    def __init__(self, device: str = "cpu", members: int = 5, width: int = 256, depth: int = 5):
        self.device, self.members, self.width, self.depth = device, members, width, depth

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, epochs: int = 200, lr: float = 1e-3, batch: int = 8192,
            seed: int = 0, log=None) -> "LFSurrogate":
        """train and val must hold different airfoils; val picks each member's best epoch."""
        if set(train.design_id) & set(val.design_id):
            raise ValueError("train and val share airfoils")
        yt = targets(train)
        self.mean, self.std = yt.mean(0), yt.std(0)
        x = np.vstack([features(train), features(val)])
        y = (np.vstack([yt, targets(val)]) - self.mean) / self.std
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)
        is_val = torch.arange(len(x), device=self.device).expand(self.members, -1) >= len(train)
        self.net = EnsembleMLP(self.members, x.shape[1], 3, self.width, self.depth, seed).to(self.device)
        self.val_mae = train_members(self.net, t(x), t(y), ~is_val, is_val, epochs, lr, batch=batch, seed=seed,
                                     eval_every=5, log=log).cpu().numpy()
        return self

    @torch.no_grad()
    def predict_members(self, df: pd.DataFrame, chunk: int = 200_000) -> np.ndarray:
        """(members, n, 3): Cl, ln Cd, Cm."""
        x = torch.as_tensor(features(df), dtype=torch.float32, device=self.device)
        out = torch.cat([self.net(c) for c in x.split(chunk)], 1).cpu().numpy().astype(float)
        return out * self.std + self.mean

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """(n, 3) ensemble mean."""
        return self.predict_members(df).mean(0)

    def save(self, path: Path) -> None:
        torch.save({"shape": self.net.shape, "state": self.net.state_dict(), "mean": self.mean.tolist(),
                    "std": self.std.tolist(), "val_mae": self.val_mae.tolist()}, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "LFSurrogate":
        d = torch.load(path, map_location=device, weights_only=True)
        s = d["shape"]
        self = cls(device, s["members"], s["width"], s["depth"])
        self.net = EnsembleMLP(**s).to(device)
        self.net.load_state_dict(d["state"])
        self.mean, self.std, self.val_mae = (np.array(d[k]) for k in ("mean", "std", "val_mae"))
        return self
