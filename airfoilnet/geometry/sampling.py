"""CST design-space sampler (14 coefficients: upper0..6, lower0..6) and airfoil-level splits.

Sampling: LHS batches + rejection (space-filling, not stratified: rejection breaks LHS stratification).

BOUNDS (frozen; derived once from the named airfoils' fitted coefficients): min/max, each side padded by
max(50% of range, 0.05) (no further widening needed: ~43% acceptance, t/c spans 0.08-0.18).
Final BOUNDS [lo, hi]:
upper0: [+0.091, +0.235]
upper1: [+0.087, +0.348]
upper2: [-0.065, +0.338]
upper3: [-0.002, +0.533]
upper4: [-0.154, +0.362]
upper5: [+0.016, +0.483]
upper6: [-0.032, +0.373]
lower0: [-0.222, -0.063]
lower1: [-0.220, +0.051]
lower2: [-0.218, -0.040]
lower3: [-0.201, +0.077]
lower4: [-0.222, +0.056]
lower5: [-0.204, +0.081]
lower6: [-0.262, +0.212]

Curvature rule: z'' via np.gradient twice on 200 cosine points, x in [0.05, 0.95]; |z''| <= CURV_EPS ignored.
"""
import numpy as np
from scipy.stats import qmc

from airfoilnet.geometry.cst import cst_surfaces, max_thickness

# Hard-coded (not derived from NAMED at import) so re-adding/removing named airfoils cannot change the design space.
BOUNDS = np.array([
    [0.09100423755897223, 0.2347063988467331],
    [0.08698036005356856, 0.34764418479430387],
    [-0.06462618446445512, 0.3384510348582995],
    [-0.0017900363532863117, 0.5325924217917634],
    [-0.15447824050818487, 0.36206445125836484],
    [0.016161108573690477, 0.483257672430823],
    [-0.03244588606946494, 0.37253142135264883],
    [-0.22228158369377177, -0.06312163090725026],
    [-0.2199604108473862, 0.05129596758715015],
    [-0.21784677565202082, -0.03986799406935314],
    [-0.20138637088394068, 0.07693679991991552],
    [-0.22181488016340134, 0.05618832206922421],
    [-0.2044125489585738, 0.08149664872382613],
    [-0.2623788221752985, 0.21211472480810561],
])

_X = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 200)))
_MID = (_X >= 0.05) & (_X <= 0.95)
CURV_EPS = 0.05  # |z''| below this is noise, ignored when counting sign changes


def _sign_changes(z: np.ndarray) -> int:
    z2 = np.gradient(np.gradient(z, _X), _X)[_MID]
    s = np.sign(z2[np.abs(z2) > CURV_EPS])
    return int(np.sum(s[1:] != s[:-1]))


def is_valid(upper, lower) -> bool:
    if not 0.08 <= max_thickness(upper, lower) <= 0.18:
        return False
    zu, zl = cst_surfaces(upper, lower, _X)
    if not np.all(zu[1:-1] > zl[1:-1]):
        return False
    return _sign_changes(zu) <= 2 and _sign_changes(zl) <= 2


def sample_designs(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((0, 14))
    while len(out) < n:
        lhs = qmc.scale(qmc.LatinHypercube(d=14, seed=rng).random(max(n, 256)), BOUNDS[:, 0], BOUNDS[:, 1])
        out = np.vstack([out, lhs[[is_valid(r[:7], r[7:]) for r in lhs]]])
    return out[:n]


def assign_splits(design_ids: np.ndarray, seed: int = 0) -> np.ndarray:
    """80/10/10 train/val/test; each id's label depends only on (id, seed), so it is stable across subsets.

    splitmix64 hash of the integer id; proportions are approximate, not exact.
    """
    with np.errstate(over="ignore"):
        z = np.asarray(design_ids).astype(np.uint64) + (np.uint64(seed) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    r = (z >> np.uint64(11)).astype(float) / 2.0**53
    return np.where(r < 0.8, "train", np.where(r < 0.9, "val", "test"))
