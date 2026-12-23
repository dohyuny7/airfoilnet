"""Exact GP with a linear mean (universal kriging): y = H b + Z(x) + noise, Z ~ GP(0, ARD Matern 5/2).

b is integrated out under a flat prior, so its uncertainty reaches the predictions. H = [1] gives a RANS-only GP;
H = [1, f_LF(x)] gives the last level of autoregressive co-kriging with a deterministic low-fidelity level (the
recursive form, Le Gratiet, arXiv:1210.0686), where b[1] is rho.
"""
import math

import numpy as np
import torch


def _matern52(a, b, ls):
    d = ((((a[:, None] - b[None]) / ls) ** 2).sum(-1) + 1e-12).sqrt() * math.sqrt(5)
    return (1 + d + d**2 / 3) * torch.exp(-d)


class GP:
    """groups: one length-scale index per input column (inputs sharing an index share a length scale)."""

    def __init__(self, groups):
        self.groups = torch.as_tensor(groups)
        # prior median: a distance of about 1 (half a design range) per input, growing with the group's size
        n = torch.bincount(self.groups)
        self.prior = torch.log(torch.sqrt(n.double()))

    def _solve(self, p):
        """Cholesky of the covariance and of H' K^-1 H for log-parameters p = [length scales, signal, noise]."""
        n = len(self.x)
        k = torch.exp(2 * p[-2]) * _matern52(self.x, self.x, torch.exp(p[:-2])[self.groups])
        k = k + (torch.exp(2 * p[-1]) + 1e-8) * torch.eye(n, dtype=torch.double)
        lk = torch.linalg.cholesky(k)
        kh = torch.cholesky_solve(self.h, lk)
        lh = torch.linalg.cholesky(self.h.T @ kh + 1e-10 * torch.eye(self.h.shape[1], dtype=torch.double))
        beta = torch.cholesky_solve(kh.T @ self.y[:, None], lh)
        return lk, kh, lh, beta

    def _loss(self, p):
        """Negative restricted log likelihood plus weak log-normal priors."""
        lk, _, lh, beta = self._solve(p)
        r = self.y[:, None] - self.h @ beta
        fit = 0.5 * (r * torch.cholesky_solve(r, lk)).sum()
        det = lk.diagonal().log().sum() + lh.diagonal().log().sum()
        return (fit + det + 0.5 * ((p[:-2] - self.prior) ** 2).sum() + 0.5 * (p[-2] / 1.5) ** 2
                + 0.5 * ((p[-1] + 3) / 1.5) ** 2)

    def fit(self, x: np.ndarray, h: np.ndarray, y: np.ndarray) -> "GP":
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.double)
        self.x, self.h, self.m, self.s = t(x), t(h), float(np.mean(y)), max(float(np.std(y)), 1e-9)
        self.y = (t(y) - self.m) / self.s
        p = torch.cat([self.prior, torch.tensor([0.0, -3.0], dtype=torch.double)]).requires_grad_()
        opt = torch.optim.LBFGS([p], max_iter=100, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = self._loss(p)
            loss.backward()
            return loss

        opt.step(closure)
        if not torch.isfinite(p).all():
            raise RuntimeError("GP hyperparameter fit diverged")
        self.p = p.detach()
        self.lk, self.kh, self.lh, self.beta = self._solve(self.p)
        self.alpha = torch.cholesky_solve(self.y[:, None] - self.h @ self.beta, self.lk)
        return self

    def predict(self, x: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and std (noise included)."""
        x, h = (torch.as_tensor(np.asarray(a), dtype=torch.double) for a in (x, h))
        sf2, sn2 = torch.exp(2 * self.p[-2:])
        ks = sf2 * _matern52(x, self.x, torch.exp(self.p[:-2])[self.groups])
        mean = (h @ self.beta + ks @ self.alpha)[:, 0]
        v = torch.linalg.solve_triangular(self.lk, ks.T, upper=False)
        u = torch.linalg.solve_triangular(self.lh, (h - ks @ self.kh).T, upper=False)
        var = sf2 + sn2 - (v**2).sum(0) + (u**2).sum(0)
        return mean.numpy() * self.s + self.m, var.clamp(min=1e-12).sqrt().numpy() * self.s

    def held_out_z(self, groups: np.ndarray) -> np.ndarray:
        """Standardized residual of each training row, predicted without its group (hyperparameters kept)."""
        ki = torch.cholesky_inverse(self.lk)
        r = ki - self.kh @ torch.cholesky_solve(self.kh.T, self.lh)
        ry, z = r @ self.y, np.empty(len(self.y))
        for g in np.unique(groups):
            i = np.flatnonzero(groups == g)
            cov = torch.linalg.inv(r[i][:, i])
            z[i] = (cov @ ry[i] / cov.diagonal().sqrt()).numpy()
        return z
