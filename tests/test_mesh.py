import subprocess
import sys

import numpy as np
import pytest

from airfoilnet.geometry.cst import cst_coords
from airfoilnet.geometry.named import load_named
from airfoilnet.geometry.sampling import sample_designs
from airfoilnet.hf.mesh import N_WAKE, YPLUS_L4, _intervals, build_cmesh, first_cell_height

naca0012 = load_named("naca0012")


def split(up_lo):
    return up_lo[:7], up_lo[7:]


def _section(text, key):
    lines = text.splitlines()
    i = next(k for k, s in enumerate(lines) if s.startswith(key))
    n = int(lines[i].split("=")[1])
    return lines[i + 1: i + 1 + n]


def only_quads(text):
    return all(s.split()[0] == "9" for s in _section(text, "NELEM"))


def node_xy(text):
    return np.array([[float(v) for v in s.split()[:2]] for s in _section(text, "NPOIN")])


def test_first_cell_height_flat_plate():
    # Cf = 0.026 Re^(-1/7); y1 = y+ / (Re * sqrt(Cf/2))
    assert first_cell_height(6e6) == pytest.approx(4.46e-6, rel=0.02)


def test_levels_refine_by_sqrt2(tmp_path):
    n = [build_cmesh(naca0012, 6e6, L, tmp_path / f"L{L}.su2").n_cells for L in (1, 2, 3)]
    assert n[1] / n[0] == pytest.approx(2.0, rel=0.1) and n[2] / n[1] == pytest.approx(2.0, rel=0.1)


def test_mesh_markers_and_quads(tmp_path):
    info = build_cmesh(naca0012, 6e6, 1, tmp_path / "m.su2")
    text = info.path.read_text()
    assert "NDIME= 2" in text
    assert "MARKER_TAG= airfoil" in text and "MARKER_TAG= farfield" in text
    assert text.count("MARKER_TAG=") == 2  # wake cut is an internal interface, not a marker
    assert only_quads(text)                     # SU2 element type 9 only


def test_farfield_distance(tmp_path):
    xy = node_xy(build_cmesh(naca0012, 6e6, 1, tmp_path / "m.su2").path.read_text())
    assert np.hypot(xy[:, 0] - 0.5, xy[:, 1]).max() >= 0.95 * 500
    assert xy[:, 0].max() == pytest.approx(500.0)


def test_wake_cut_shares_nodes(tmp_path):
    # no duplicated node coordinates: the wake cut is matched (shared nodes), not two coincident boundaries
    xy = node_xy(build_cmesh(load_named("naca0012_tmr"), 6e6, 1, tmp_path / "m.su2").path.read_text())
    assert len(np.unique(np.round(xy, 12), axis=0)) == len(xy)


def test_wake_mapping_is_level_consistent(tmp_path):
    info = [build_cmesh(naca0012, 6e6, L, tmp_path / f"L{L}.su2") for L in (1, 2, 3)]
    h = np.array([i.wake_first_cell for i in info])
    rn = np.array([i.wake_growth ** _intervals(N_WAKE, i.level) for i in info])
    assert h[:-1] / h[1:] == pytest.approx(np.sqrt(2), rel=0.1)
    assert rn.max() / rn.min() <= 1.1
    assert info[1].wall_growth <= 1.15  # cap holds from L2 up; L1 inherits r_L4^(sqrt2^3) by similarity


@pytest.mark.parametrize("coords", [load_named("naca0012_tmr"), cst_coords(*split(sample_designs(1, 3)[0]))],
                         ids=["sharp", "blunt"])
def test_sharp_and_blunt_te(tmp_path, coords):
    info = build_cmesh(coords, 6e6, 1, tmp_path / "m.su2")
    assert info.min_scaled_jacobian >= 0.1 and info.level == 1
    text = info.path.read_text()
    marker = text.split("MARKER_TAG= airfoil")[1].split("MARKER_TAG=")[0]
    seg = np.array([[int(v) for v in s.split()[1:3]] for s in marker.splitlines()[2:] if s.strip()])
    xy = node_xy(text)
    # the airfoil marker is a closed loop: covers the blunt TE base (or meets itself at a sharp TE)
    _, deg = np.unique(seg, return_counts=True)
    assert len(seg) == len(deg) and np.all(deg == 2)  # every node has two wall segments: no gap
    gap = np.hypot(*(coords[0] - coords[-1]))
    d = np.abs(xy[seg[:, 1]] - xy[seg[:, 0]])
    base = (d[:, 0] < d[:, 1]) & (xy[seg].mean(axis=1)[:, 0] > 0.99)  # near-vertical segments at the TE
    assert base.any() == (gap > 1e-6)


def test_random_designs_mesh_cleanly(tmp_path):  # Review Focus 2
    for up_lo in sample_designs(30, 7):
        info = build_cmesh(cst_coords(*split(up_lo)), 1e6, 1, tmp_path / "d.su2")
        assert info.min_scaled_jacobian >= 0.1


@pytest.mark.slow
def test_level4_counts_and_growth(tmp_path):
    info = build_cmesh(naca0012, 6e6, 4, tmp_path / "L4.su2")
    assert info.n_cells == 2 * 256 * 256 + 2 * 128 * 256 + 16 * 128
    assert info.first_cell == pytest.approx(first_cell_height(6e6, YPLUS_L4))
    assert info.wall_growth <= 1.15 and info.min_scaled_jacobian >= 0.1


def test_sigterm_handler_survives_gmsh(tmp_path):
    # gmsh.initialize() installs a C-level SIGTERM handler; build_cmesh must put Python's back
    code = f"""
import os, signal, sys
from airfoilnet.geometry.named import load_named
from airfoilnet.hf.mesh import build_cmesh
signal.signal(signal.SIGTERM, lambda s, f: sys.exit(7))
build_cmesh(load_named("naca0012"), 6e6, 1, {str(tmp_path / "m.su2")!r})
os.kill(os.getpid(), signal.SIGTERM)
"""
    assert subprocess.run([sys.executable, "-c", code], timeout=60).returncode == 7
