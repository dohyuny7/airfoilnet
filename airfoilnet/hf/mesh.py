"""Structured all-quad C-mesh around a Selig-order airfoil (Gmsh transfinite blocks), written as SU2.

Blocks: upper/lower front (airfoil -> far-field arc, split at the LE), upper/lower wake (wake cut -> far field),
plus a centre wake block behind a blunt TE base. All block interfaces, the wake cut included, share nodes.
Level L4 is the finest; level L divides every interval count by sqrt(2)^(4-L) and multiplies the first-cell
height by the same factor, so the family is geometrically similar (GCI).
"""
import signal
import threading
from dataclasses import dataclass
from pathlib import Path

import gmsh
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

YPLUS_L4 = 2**-2.5  # flat-plate y+ at L4 (L1: 0.5); SU2 SA peaks ~1.4x this near the LE (NACA 0012, Re 6e6)
N_AROUND, N_WAKE, N_NORMAL, N_BASE = 513, 129, 257, 17  # L4 point counts
SHARP_TE = 1e-6  # TE gap below this is a sharp TE (plain C-grid, no base block)
ARC_UNIFORM = 0.2  # far-field arc angles: this much uniform spacing blended into the wall-normal angles
OUTLET_FIRST_L4 = 5e-3  # wake-cut-normal first cell on the outlet at L4 (wall spacing h is not carried to x = 500)


@dataclass
class MeshInfo:
    path: Path
    n_cells: int
    first_cell: float
    min_scaled_jacobian: float
    max_aspect_ratio: float
    level: int
    wall_growth: float  # geometric wall-normal growth ratio (exceeds 1.15 only at L1, by similarity)
    wake_first_cell: float  # streamwise first cell behind the TE
    wake_growth: float  # streamwise geometric ratio along the wake cut


def first_cell_height(re: float, yplus: float = 1.0) -> float:
    """Flat-plate estimate in chord units: Cf = 0.026 Re^(-1/7), y1 = y+ / (Re sqrt(Cf/2))."""
    return yplus / (re * np.sqrt(0.026 * re ** (-1 / 7) / 2))


def _intervals(n_points: int, level: int) -> int:
    return max(1, round((n_points - 1) / 2 ** ((4 - level) / 2)))


def _geometric(h: float, length: float, n: int):
    """Node fractions (0..1) of n geometric intervals with first interval h, and the ratio."""
    r = brentq(lambda r: h * (r**n - 1) / (r - 1) - length, 1 + 1e-12, 10.0)
    return (r ** np.arange(n + 1) - 1) / (r**n - 1), r


def _cosine(n: int) -> np.ndarray:
    return 0.5 * (1 - np.cos(np.linspace(0, np.pi, n + 1)))


def _surface(coords: np.ndarray, n_half: int):
    """Smooth spline through the input; own points, cosine-clustered in arc length at LE and TE."""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(coords, axis=0).T))]
    keep = np.r_[True, np.diff(s) > 0]
    spline = CubicSpline(s[keep], coords[keep])
    s_le = s[np.argmin(coords[:, 0])]
    t = _cosine(n_half)
    return spline(s_le * t), spline(s_le + (s[-1] - s_le) * t)  # upper TE -> LE, lower LE -> TE


def _arc_angles(upper: np.ndarray, lower: np.ndarray):
    """Far-field arc angle (about the arc centre) paired with each wall node.

    Transfinite lines run straight from a wall node to its arc node, so aiming each at the node's outward wall
    normal makes the near-wall cells near-orthogonal. Angles are made monotone (concave regions get parallel
    lines, never crossing ones) and blended with uniform spacing so far-field cells stay usable.
    """
    n = len(upper)
    d = np.gradient(np.r_[upper, lower[1:]], axis=0)
    normal = np.mod(np.arctan2(-d[:, 0], d[:, 1]), 2 * np.pi)  # outward normal (dy, -dx) of the CCW Selig loop
    out = []
    for a, (lo, hi) in ((normal[:n], (np.pi / 2, np.pi)), (normal[n - 1:], (np.pi, 1.5 * np.pi))):
        a = np.maximum.accumulate(np.clip(a, lo, hi))
        a[0], a[-1] = lo, hi
        out.append((1 - ARC_UNIFORM) * a + ARC_UNIFORM * np.linspace(lo, hi, len(a)))
    return out


def _quality(n_cells_expected: int):
    types, tags, nodes = gmsh.model.mesh.getElements(2)
    if list(types) != [3] or len(tags[0]) != n_cells_expected:
        raise RuntimeError(f"expected {n_cells_expected} quads, got element types {list(types)}")
    sj = gmsh.model.mesh.getElementQualities(tags[0], "minSJ")
    node_tags, xyz, _ = gmsh.model.mesh.getNodes()
    xy = np.zeros((int(node_tags.max()) + 1, 2))
    xy[node_tags.astype(int)] = xyz.reshape(-1, 3)[:, :2]
    q = xy[nodes[0].astype(int).reshape(-1, 4)]
    edges = np.linalg.norm(q - np.roll(q, -1, axis=1), axis=2)
    area = 0.5 * np.sum(q[:, :, 0] * np.roll(q[:, :, 1], -1, 1) - np.roll(q[:, :, 0], -1, 1) * q[:, :, 1], axis=1)
    min_sj = float(sj.min()) if area.min() > 0 else -1.0  # inverted (clockwise) cell -> invalid mesh
    return min_sj, float((edges.max(axis=1) / edges.min(axis=1)).max())


def build_cmesh(coords: np.ndarray, re: float, level: int, out_path: Path, farfield: float = 500.0) -> MeshInfo:
    coords = np.asarray(coords, dtype=float)
    out_path = Path(out_path)
    n_half, n_wake, n_normal, n_base = (_intervals(n, level) for n in ((N_AROUND + 1) // 2, N_WAKE, N_NORMAL, N_BASE))
    f = 2 ** ((4 - level) / 2)
    h = first_cell_height(re, YPLUS_L4) * f
    upper, lower = _surface(coords, n_half)
    sharp = np.hypot(*(upper[0] - lower[-1])) < SHARP_TE
    if sharp:
        upper[0] = lower[-1] = (upper[0] + lower[-1]) / 2
    # Wake: one streamwise mapping for every level (GCI). L4 starts at the L4 TE surface spacing; level L uses
    # r_L = r_L4^(n_L4 / n_L), so r^n is identical and the first cell grows ~sqrt(2) per level. (The level's own
    # cosine TE spacing scales as 1/n^2 and would distort the family.)
    upper4, lower4 = _surface(coords, _intervals((N_AROUND + 1) // 2, 4))
    h_te4 = (np.hypot(*(upper4[1] - upper4[0])) + np.hypot(*(lower4[-1] - lower4[-2]))) / 2
    n_wake4 = _intervals(N_WAKE, 4)
    r_wake = _geometric(h_te4, farfield - upper[0][0], n_wake4)[1] ** (n_wake4 / n_wake)
    t_wake = (r_wake ** np.arange(n_wake + 1) - 1) / (r_wake**n_wake - 1)
    h_wake = t_wake[1] * (farfield - upper[0][0])
    R = farfield

    # gmsh.initialize installs C-level signal handlers (even with interruptible=False) that bypass Python's, so a
    # SIGTERM would kill the process without unwinding (orphaning SU2 runs); put Python's handlers back afterwards.
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cmesh")
        geo = gmsh.model.geo
        at = {}

        def pt(x, y):
            at[tag := geo.addPoint(x, y, 0)] = np.array([x, y])
            return tag

        # Every non-uniform edge is a chain of 2-node curves through nodes we place ourselves: Gmsh's own
        # "Progression" is not exactly geometric at these extreme ratios (first cell off by ~10%).
        chain = lambda ids, add=geo.addLine: [add(a, b) for a, b in zip(ids[:-1], ids[1:])]
        line = lambda a, b, t: chain([a] + [pt(*(at[a] + f * (at[b] - at[a]))) for f in t[1:-1]] + [b])
        rev = lambda cs: [-t for t in cs[::-1]]
        ratios = []

        def normal_line(a, b, first=h):  # geometric growth from the first cell; records wall-line ratios
            t, r = _geometric(first, np.hypot(*(at[b] - at[a])), n_normal)
            ratios.append(r) if first == h else None
            return line(a, b, t)

        up_ids = [pt(*p) for p in upper]
        lo_ids = [up_ids[-1]] + [pt(*p) for p in lower[1:-1]] + [up_ids[0] if sharp else pt(*lower[-1])]
        te_u, le, te_l = up_ids[0], up_ids[-1], lo_ids[-1]
        c, ft, fl, fb = pt(0.5, 0), pt(0.5, R), pt(0.5 - R, 0), pt(0.5, -R)
        o_u, ot, ob = pt(R, upper[0][1]), pt(R, R), pt(R, -R)
        o_l = o_u if sharp else pt(R, lower[-1][1])

        s_up, s_lo = chain(up_ids), chain(lo_ids)
        th_u, th_l = _arc_angles(upper, lower)
        arc_pt = lambda t: pt(0.5 + R * np.cos(t), R * np.sin(t))
        arc = lambda a, b: geo.addCircleArc(a, c, b)
        arc_u = chain([ft] + [arc_pt(t) for t in th_u[1:-1]] + [fl], arc)
        arc_l = chain([fl] + [arc_pt(t) for t in th_l[1:-1]] + [fb], arc)
        le_line, rail_u, rail_l = normal_line(le, fl), normal_line(te_u, ft), normal_line(te_l, fb)
        out_u, out_l = normal_line(o_u, ot, OUTLET_FIRST_L4 * f), normal_line(o_l, ob, OUTLET_FIRST_L4 * f)
        wake_u = line(te_u, o_u, t_wake)
        wake_l = wake_u if sharp else line(te_l, o_l, t_wake)
        # far-field top/bottom reuse the wake fractions: Gmsh's transfinite blend averages opposite sides'
        # fractions, so a uniform top edge would drag the wall-normal spacing up at the TE (SJ 0.05)
        top, bot = line(ft, ot, t_wake), line(fb, ob, t_wake)

        loops = [  # counter-clockwise curve loops with their 4 corners
            (rail_u + arc_u + rev(le_line) + rev(s_up), [te_u, ft, fl, le]),
            (le_line + arc_l + rev(rail_l) + rev(s_lo), [le, fl, fb, te_l]),
            (wake_u + out_u + rev(top) + rev(rail_u), [te_u, o_u, ot, ft]),
            (rail_l + bot + rev(out_l) + rev(wake_l), [te_l, fb, ob, o_l]),
        ]
        wall, far = s_up + s_lo, arc_u + arc_l + top + bot + out_u + out_l
        if not sharp:  # centre block behind the blunt base; cosine spacing matches the TE surface clustering
            base, out_m = line(te_u, te_l, _cosine(n_base)), line(o_l, o_u, _cosine(n_base))
            loops.append((wake_l + out_m + rev(wake_u) + base, [te_l, o_l, o_u, te_u]))
            wall += base
            far += out_m
        surfs = [geo.addPlaneSurface([geo.addCurveLoop(cl)]) for cl, _ in loops]
        geo.synchronize()

        mesh = gmsh.model.mesh
        for _, tag in gmsh.model.getEntities(1):
            mesh.setTransfiniteCurve(tag, 2)
        for s, (_, corners) in zip(surfs, loops):
            mesh.setTransfiniteSurface(s, cornerTags=corners)
            mesh.setRecombine(2, s)

        gmsh.model.addPhysicalGroup(1, wall, name="airfoil")
        gmsh.model.addPhysicalGroup(1, far, name="farfield")
        gmsh.model.addPhysicalGroup(2, surfs, name="fluid")
        mesh.generate(2)
        n_cells = 2 * n_half * n_normal + 2 * n_wake * n_normal + (0 if sharp else n_base * n_wake)
        min_sj, max_ar = _quality(n_cells)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(out_path))
    finally:
        gmsh.finalize()
        if threading.current_thread() is threading.main_thread():  # signal.signal is main-thread only
            for sig, handler in saved.items():
                if handler is not None:
                    signal.signal(sig, handler)
    return MeshInfo(out_path, n_cells, h, min_sj, max_ar, level, max(ratios), h_wake, r_wake)
