"""MLP ensembles trained as one batched network: every weight has a leading member axis, so members never interact."""
import math

import torch
from torch import nn


class EnsembleMLP(nn.Module):
    """members independent SiLU MLPs (smooth, so the design demo can differentiate them)."""

    def __init__(self, members: int, n_in: int, n_out: int, width: int, depth: int, seed: int = 0):
        super().__init__()
        self.shape = {"members": members, "n_in": n_in, "n_out": n_out, "width": width, "depth": depth}
        sizes = [n_in, *[width] * depth, n_out]
        g = torch.Generator().manual_seed(seed)
        self.w = nn.ParameterList(nn.Parameter(torch.randn(members, a, b, generator=g) / math.sqrt(a))
                                  for a, b in zip(sizes[:-1], sizes[1:]))
        self.b = nn.ParameterList(nn.Parameter(torch.zeros(members, 1, b)) for b in sizes[1:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (n, n_in), shared by all members, or (members, n, n_in) -> (members, n, n_out)."""
        if x.ndim == 2:
            x = x.expand(self.shape["members"], *x.shape)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i < len(self.w) - 1:
                x = nn.functional.silu(x)
        return x


def train_members(net: EnsembleMLP, x: torch.Tensor, y: torch.Tensor, train: torch.Tensor, val: torch.Tensor,
                  epochs: int, lr: float, weight_decay: float = 0.0, batch: int | None = None, anchor: float = 0.0,
                  beta: float = 0.1, eval_every: int = 10, seed: int = 0, log=None) -> torch.Tensor:
    """Train every member on its own rows and leave it at its own best validation epoch (epoch 0 included).

    train, val: (members, n) boolean masks. batch=None is full batch. anchor: L2 pull towards the starting weights
    (fine-tuning). Loss: smooth L1 with knee beta, averaged over a member's own rows. Returns each member's best mean
    absolute validation error, in the units of y.
    """
    params = list(net.parameters())
    start = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW([{"params": list(net.w), "weight_decay": weight_decay},
                             {"params": list(net.b), "weight_decay": 0.0}], lr=lr)
    rows, vrows = train.any(0).nonzero()[:, 0], val.any(0).nonzero()[:, 0]
    tm, vm = train[:, rows].to(y.dtype), val[:, vrows].to(y.dtype)
    if (tm.sum(1) == 0).any() or (vm.sum(1) == 0).any():
        raise ValueError("every member needs at least one training and one validation row")
    xt, yt, xv, yv = x[rows], y[rows], x[vrows], y[vrows]
    n, m = len(rows), len(train)
    batch = n if batch is None else min(batch, n)
    steps = max(n // batch, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    g = torch.Generator(device=x.device).manual_seed(seed)
    members = torch.arange(m, device=x.device)[:, None]
    best = torch.full((m,), torch.inf, dtype=y.dtype, device=x.device)
    keep = [p.detach().clone() for p in params]

    @torch.no_grad()
    def evaluate():
        e = ((net(xv) - yv).abs().mean(2) * vm).sum(1) / vm.sum(1)
        better = e < best
        best[better] = e[better]
        for k, p in zip(keep, params):
            k[better] = p[better]

    evaluate()
    for epoch in range(1, epochs + 1):
        perm = None if steps == 1 else torch.rand(m, n, device=x.device, generator=g).argsort(1)
        for s in range(steps):
            if perm is None:
                pred, target, mask = net(xt), yt, tm
            else:
                i = perm[:, s * batch:(s + 1) * batch]
                pred, target, mask = net(xt[i]), yt[i], tm[members, i]
            e = nn.functional.smooth_l1_loss(pred, target.expand_as(pred), beta=beta, reduction="none").mean(2)
            loss = ((e * mask).sum(1) / mask.sum(1).clamp(min=1)).sum()  # sum over members: gradients stay separate
            if anchor:
                loss = loss + anchor * sum(((p - q) ** 2).sum() for p, q in zip(params, start))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if epoch % eval_every == 0 or epoch == epochs:
            evaluate()
            if log:
                log(epoch, best)
    with torch.no_grad():
        for k, p in zip(keep, params):
            p.copy_(k)
    return best
