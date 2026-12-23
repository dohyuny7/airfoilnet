"""Learning curves (spec 7.6) and hyperparameter search: which airfoils each fit sees, and what it is scored on."""
import numpy as np
import pandas as pd

from airfoilnet.mf.data import KEY, Y, draw_airfoils, targets
from airfoilnet.mf.metrics import assign_regimes
from airfoilnet.mf.models import MODELS, airfoil_folds

BUDGETS = (4, 7, 14, 29, 57, 100)  # airfoils; x 7 points = 28, 49, 98, 203, 399, 700
SMALL = 14  # airfoils in the small-budget half of the tuning score
SPACE = {  # random-search space; tuples are (low, high) sampled log-uniformly, lists are choices
    "hf_nn": {"width": [32, 64, 128], "depth": [1, 2, 3], "lr": (1e-3, 1e-2), "weight_decay": (1e-4, 1.0)},
    "delta": {"width": [32, 64, 128], "depth": [1, 2, 3], "lr": (1e-3, 1e-2), "weight_decay": (1e-4, 1.0)},
    "transfer": {"lr": (3e-5, 3e-3), "anchor": (1e-5, 1.0)},
    "hf_gp": {"ard": [True, False]},
    "cokriging": {"ard": [True, False]},
}


def predict_frame(model, df: pd.DataFrame) -> pd.DataFrame:
    """Keys plus <y>_mean and <y>_std for y in cl, lncd, cm."""
    mean, std = model.predict(df)
    return df[KEY].reset_index(drop=True).join(pd.DataFrame(
        np.hstack([mean, std]), columns=[f"{y}_{s}" for s in ("mean", "std") for y in Y]))


def dev_split(pool: pd.DataFrame, n_dev: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pool without n_dev airfoils, those airfoils): development scoring that leaves the test set alone."""
    dev = draw_airfoils(pool.design_id, n_dev, 10_000 + seed)
    m = pool.design_id.isin(dev)
    return pool[~m].reset_index(drop=True), pool[m].reset_index(drop=True)


def fit_budget(name: str, hp: dict, lf, pool: pd.DataFrame, n_airfoils: int, seed: int, device: str):
    """Model trained on one budget draw. Draws depend on (pool, seed) only, so every model gets the same airfoils."""
    ids = draw_airfoils(pool.design_id, n_airfoils, seed)
    return MODELS[name](lf, device, **hp).fit(pool[pool.design_id.isin(ids)], seed)


def sample_hp(name: str, n: int, seed: int) -> list[dict]:
    """Up to n distinct settings. An all-choice space smaller than n is enumerated instead."""
    space, rng, out = SPACE[name], np.random.default_rng(seed), []
    if all(isinstance(v, list) for v in space.values()) and np.prod([len(v) for v in space.values()]) <= n:
        out = [{}]
        for k, v in space.items():
            out = [{**d, k: c} for d in out for c in v]
        return out
    for _ in range(n):
        out.append({k: v[rng.integers(len(v))] if isinstance(v, list) else
                    float(np.exp(rng.uniform(np.log(v[0]), np.log(v[1])))) for k, v in space.items()})
    return out


def cv_score(name: str, hp: dict, lf, pool: pd.DataFrame, device: str, folds: int = 5, seed: int = 0) -> dict:
    """Mean absolute error in units of the XFOIL spread, averaged over Cl, ln Cd, Cm, on held-out pool airfoils.

    Averages two budgets, all other airfoils (`large`) and SMALL of them (`small`), because one setting has to serve
    the whole learning curve. Post-stall and unusable points are not scored.
    """
    fold = airfoil_folds(pool.design_id.to_numpy(), folds, seed)
    scored = pool.usable & (assign_regimes(pool) != "post_stall")
    err = {"large": [], "small": []}
    for f in range(fold.max() + 1):
        rest, held = pool[fold != f], pool[(fold == f) & scored]
        n = rest.design_id.nunique()
        for tag, k in (("large", n), ("small", min(SMALL, n))):
            m = fit_budget(name, hp, lf, rest, k, seed + f, device)
            err[tag].append(np.abs(m.predict(held)[0] - targets(held)) / lf.std)
    s = {k: float(np.vstack(v).mean()) for k, v in err.items()}
    return s | {"score": (s["large"] + s["small"]) / 2}
