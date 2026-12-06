import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airfoilnet.geometry.cst import fit_cst
from airfoilnet.geometry.named import load_named
from airfoilnet.hf import pipeline
from airfoilnet.hf.mesh import build_cmesh
from airfoilnet.hf.pipeline import build_hf_dataset, load_hf_dataset, run_polar_hf
from airfoilnet.hf.su2 import CaseResult, run_case

COLS = (["design_id", "split"] + [f"c{i}" for i in range(14)] +
        ["re", "alpha", "cl", "cd", "cm", "converged", "status", "iters", "wall_s", "yplus_max", "level", "model"])


def make_cases(n, alphas=(0.0, 2.0)):
    up, lo = fit_cst(load_named("naca0012"))
    c = np.concatenate([up, lo])
    return pd.DataFrame([{"case_key": f"d{i}_re6e6", "design_id": i, "split": "train",
                          **{f"c{k}": c[k] for k in range(14)}, "re": 6e6, "alphas": list(alphas)}
                         for i in range(n)])


@pytest.fixture
def fake(monkeypatch):
    """Fake mesher and solver: records (alpha, restart_from, workdir); `fail` alphas come back diverged."""
    state = {"calls": [], "fail": set(), "raise_on_call": None}

    def mesh(coords, re, level, out_path, farfield=500.0):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text("mesh")
        return type("M", (), {"path": Path(out_path)})()

    def case(mesh, re, alpha, workdir, mach=0.15, ranks=1, max_iter=20000, restart_from=None, timeout=None,
             stop="residual"):
        state.setdefault("stops", []).append(stop)
        if state["raise_on_call"] == len(state["calls"]):
            raise KeyboardInterrupt  # simulated kill
        state["calls"].append((alpha, restart_from, Path(workdir)))
        workdir.mkdir(parents=True, exist_ok=True)
        if restart_from is not None:
            assert Path(restart_from).exists()
            (workdir / "solution_flow.dat").write_text("in")
        for f in ("history.csv", "surface_flow.csv", "su2.log", "restart_flow.dat"):
            (workdir / f).write_text("x")
        st = "diverged" if alpha in state["fail"] else "converged"
        return CaseResult(alpha, 0.1 * alpha, 0.01, -0.01, st == "converged", st, 100, 1.0, 0.5,
                          workdir / "restart_flow.dat")

    monkeypatch.setattr(pipeline, "build_cmesh", mesh)
    monkeypatch.setattr(pipeline, "run_case", case)
    return state


def test_sweep_order_and_warm_start_chain(fake, tmp_path):
    df = run_polar_hf(load_named("naca0012"), 6e6, np.array([4.0, -2.0, 0.5, 2.0, -4.0]), 1, tmp_path, warm=True)
    seq = [(a, r.parent.name if r else None) for a, r, _ in fake["calls"]]
    assert seq == [(0.5, None), (2.0, "a0.5"), (4.0, "a2"), (-2.0, "a0.5"), (-4.0, "a-2")]
    assert list(df.alpha) == [-4.0, -2.0, 0.5, 2.0, 4.0]
    assert list(df.columns) == ["alpha", "cl", "cd", "cm", "converged", "status", "iters", "wall_s", "yplus_max"]
    # solution/restart files gone, history + surface + log kept, per-alpha dirs
    assert not list(tmp_path.rglob("*_flow.dat")) and not list(tmp_path.glob("*.su2"))
    assert sorted(p.name for p in (tmp_path / "a2").iterdir()) == ["history.csv", "su2.log", "surface_flow.csv"]


def test_failed_neighbour_cold_starts(fake, tmp_path):
    fake["fail"] = {2.0}
    df = run_polar_hf(load_named("naca0012"), 6e6, np.array([0.0, 2.0, 4.0, 6.0]), 1, tmp_path, warm=True)
    seq = [(a, r.parent.name if r else None) for a, r, _ in fake["calls"]]
    assert seq == [(0.0, None), (2.0, "a0"), (4.0, None), (6.0, "a4")]
    assert list(df.status) == ["converged", "diverged", "converged", "converged"]


def test_missing_restart_file_cold_starts(fake, tmp_path, monkeypatch):
    real = pipeline.run_case

    def no_restart(*a, **kw):
        r = real(*a, **kw)
        r.solution.unlink()  # e.g. SU2 converged but never wrote its restart
        return r

    monkeypatch.setattr(pipeline, "run_case", no_restart)
    run_polar_hf(load_named("naca0012"), 6e6, np.array([0.0, 2.0]), 1, tmp_path, warm=True)
    assert [r for _, r, _ in fake["calls"]] == [None, None]


def test_stop_and_warm_passed_through(fake, tmp_path):
    run_polar_hf(load_named("naca0012"), 6e6, np.array([0.0, 2.0]), 1, tmp_path / "a", stop="coeffs", warm=True)
    run_polar_hf(load_named("naca0012"), 6e6, np.array([0.0, 2.0]), 1, tmp_path / "b")  # defaults = dataset's
    build_hf_dataset(make_cases(1), tmp_path / "c", level=1, ranks=1, jobs=1)  # dataset defaults: cold, residual
    build_hf_dataset(make_cases(1), tmp_path / "d", level=1, ranks=1, jobs=1, warm=True, stop="coeffs")
    assert fake["stops"] == ["coeffs"] * 2 + ["residual"] * 4 + ["coeffs"] * 2
    warm = [r is not None for _, r, _ in fake["calls"]]
    assert warm == [False, True, False, False, False, False, False, True]


def test_resume_refuses_changed_warm(fake, tmp_path):
    build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)
    with pytest.raises(ValueError, match="meta.json"):
        build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1, warm=True)
    assert not list(tmp_path.glob("*.tmp"))


def test_cli_pidfile_removed_at_exit(tmp_path):
    script = Path(__file__).parents[1] / "scripts" / "run_hf.py"
    r = subprocess.run([sys.executable, str(script), "--cases", str(tmp_path / "missing.parquet"), "--out",
                        str(tmp_path / "o"), "--level", "1", "--pidfile", str(tmp_path / "pid")], capture_output=True)
    assert r.returncode != 0 and not (tmp_path / "pid").exists()


def test_core_budget_enforced(tmp_path):
    with pytest.raises(ValueError):
        build_hf_dataset(make_cases(3), tmp_path, level=2, ranks=4, jobs=3)


def test_dataset_layout(fake, tmp_path):
    build_hf_dataset(make_cases(2), tmp_path, level=1, ranks=1, jobs=1)
    df = load_hf_dataset(tmp_path)
    assert list(df.columns) == COLS and len(df) == 4
    assert (df.model == "SA").all() and (df.level == 1).all() and df.converged.dtype == bool
    assert (tmp_path / "work" / "d1_re6e6" / "a2" / "history.csv").exists()


def test_resume_skips_done_cases(fake, tmp_path):
    fake["raise_on_call"] = 2  # killed at the first alpha of the second case, after shard 1 was written
    with pytest.raises(KeyboardInterrupt):
        build_hf_dataset(make_cases(3), tmp_path, level=1, ranks=1, jobs=1)
    assert len(list(tmp_path.glob("shard_*.parquet"))) == 1
    fake["raise_on_call"], fake["calls"] = None, []
    build_hf_dataset(make_cases(3), tmp_path, level=1, ranks=1, jobs=1)
    df = load_hf_dataset(tmp_path)
    assert len(df) == 6 and not df.duplicated(["design_id", "re", "alpha"]).any()
    assert len(fake["calls"]) == 4  # the finished case was not re-run


def test_resume_refuses_changed_parameters(fake, tmp_path):
    build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)
    with pytest.raises(ValueError, match="meta.json"):
        build_hf_dataset(make_cases(1), tmp_path, level=2, ranks=1, jobs=1)


def test_all_error_polar_written_with_error_status(fake, tmp_path, monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("mesh failed")

    monkeypatch.setattr(pipeline, "build_cmesh", boom)
    build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)  # logged, not raised; recorded
    df = load_hf_dataset(tmp_path)
    assert len(df) == 2 and (df.status == "error").all()


def _alive(pids):
    out = subprocess.run(["ps", "-o", "pid=,stat=", "-p", ",".join(map(str, pids))], capture_output=True, text=True)
    return [line for line in out.stdout.splitlines() if not line.split()[1].startswith("Z")]


@pytest.mark.parametrize("jobs", [1, 2])
def test_sigterm_leaves_no_solver_processes(tmp_path, jobs):
    """SIGTERM to the parent of a running build must take every mpirun/prterun and rank down with it."""
    pids = tmp_path / "pids"
    fake = tmp_path / "fake_su2"
    fake.write_text(f"#!/bin/sh\necho $$ $PPID >> {pids}\nexec sleep 300\n")
    fake.chmod(0o755)
    code = f"""
import sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_pipeline import make_cases
from airfoilnet.hf import pipeline
from airfoilnet.hf.pipeline import build_hf_dataset
pipeline.su2_version = lambda: "fake"  # the fake solver would hang on --help
build_hf_dataset(make_cases(2), {str(tmp_path / "out")!r}, level=1, ranks=2, jobs={jobs})
"""
    p = subprocess.Popen([sys.executable, "-c", code], env={**os.environ, "AIRFOILNET_SU2": str(fake)})
    recorded = []
    try:
        t0 = time.time()
        while time.time() - t0 < 60 and (not pids.exists() or len(pids.read_text().split()) < 4 * jobs):
            time.sleep(0.2)
        recorded = sorted({int(x) for x in pids.read_text().split()})
        assert len(recorded) >= 2 * jobs  # ranks plus their launcher
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=30) != 0
        t0 = time.time()
        while _alive(recorded) and time.time() - t0 < 15:
            time.sleep(0.2)
        assert not _alive(recorded), _alive(recorded)
    finally:
        p.kill()
        for pid in recorded:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


# ---------------------------------------------------------------- slow: real SU2 on L1 meshes


@pytest.mark.slow
@pytest.mark.parametrize("stop", ["residual", "coeffs"])
def test_warm_start_matches_cold(tmp_path, stop):     # Review Focus 4
    naca0012 = load_named("naca0012")
    t0 = time.perf_counter()
    warm = run_polar_hf(naca0012, 6e6, np.array([0.0, 2.0, 4.0]), 1, tmp_path / "w", ranks=4,
                        stop=stop, warm=True).set_index("alpha")
    t_warm = time.perf_counter() - t0
    mesh_L1 = build_cmesh(naca0012, 6e6, 1, tmp_path / "m.su2").path
    cold = run_case(mesh_L1, 6e6, 4.0, tmp_path / "c", ranks=4, stop=stop)
    print(f"\n[{stop}] warm sweep {t_warm:.0f} s\n{warm}\ncold a=4: {cold}")
    print(f"dCl {warm.cl[4.0] - cold.cl:.2e} dCd {(warm.cd[4.0] - cold.cd) * 1e4:.3f} counts "
          f"iters warm {warm.iters[4.0]} cold {cold.iters}")
    assert warm.converged.all() and cold.converged
    assert abs(warm.cl[4.0] - cold.cl) <= 1e-3 and abs(warm.cd[4.0] - cold.cd) <= 0.5e-4


@pytest.mark.slow
def test_parallel_equals_serial(tmp_path):      # Review Focus 5
    cases = make_cases(3, alphas=(2.0,))
    for k in range(3):  # three different sections
        cases.loc[k, "c1"] += 0.01 * k
    kw = dict(level=1, ranks=3, max_iter=400)
    t0 = time.perf_counter()
    build_hf_dataset(cases, tmp_path / "par", jobs=3, **kw)
    t1 = time.perf_counter()
    build_hf_dataset(cases, tmp_path / "ser", jobs=1, **kw)
    t2 = time.perf_counter()
    par, ser = (load_hf_dataset(tmp_path / d).sort_values("design_id").reset_index(drop=True) for d in ("par", "ser"))
    diff = (par[["cl", "cd", "cm"]] - ser[["cl", "cd", "cm"]]).abs().to_numpy().max()
    print(f"\njobs=3 {t1 - t0:.0f} s, jobs=1 {t2 - t1:.0f} s, max |diff| {diff:.3e}\n{par[['cl', 'cd', 'iters']]}")
    assert diff <= 1e-8 and (par.iters == ser.iters).all()


@pytest.mark.slow
def test_failed_alpha_does_not_stop_sweep(tmp_path, monkeypatch):
    real, calls = pipeline.run_case, []

    def flaky(mesh, re, alpha, workdir, **kw):
        calls.append((alpha, kw.get("restart_from")))
        if alpha == 2.0:
            return CaseResult(alpha, np.nan, np.nan, np.nan, False, "diverged", 0, 0.0, np.nan,
                              Path(workdir) / "restart_flow.dat")
        return real(mesh, re, alpha, workdir, **kw)

    monkeypatch.setattr(pipeline, "run_case", flaky)
    df = run_polar_hf(load_named("naca0012"), 6e6, np.array([0.0, 2.0, 4.0]), 1, tmp_path, ranks=4,
                      max_iter=300)
    print(df)
    assert list(df.alpha) == [0.0, 2.0, 4.0] and df.status[1] == "diverged"
    assert [a for a, _ in calls] == [0.0, 2.0, 4.0] and calls[2][1] is None  # alpha 4 ran, cold
    assert np.isfinite(df.cl[2]) and df.iters[2] == 300


def test_resume_refuses_changed_template(fake, tmp_path, monkeypatch):
    import airfoilnet.hf.pipeline as pl
    build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)
    assert json.loads((tmp_path / "meta.json").read_text())["template_sha256"] == pl.template_sha256()
    other = tmp_path / "other.cfg"
    other.write_text(pl.TEMPLATE.read_text() + "\n% changed\n")
    monkeypatch.setattr(pl, "TEMPLATE", other)
    with pytest.raises(ValueError, match="template_sha256"):
        build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)


def test_resume_accepts_legacy_meta_without_template_hash(fake, tmp_path, caplog):
    build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)
    mf = tmp_path / "meta.json"
    mf.write_text(json.dumps({k: v for k, v in json.loads(mf.read_text()).items() if k != "template_sha256"}))
    build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)
    assert "legacy" in caplog.text


def test_resume_refuses_changed_mesh_or_solver_code(fake, tmp_path, monkeypatch):
    import airfoilnet.hf.pipeline as pl
    build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["code_sha256"] == pl.code_sha256() and meta["su2_version"].startswith("SU2")
    monkeypatch.setattr(pl, "code_sha256", lambda: "changed")
    with pytest.raises(ValueError, match="code_sha256"):
        build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)
    monkeypatch.undo()
    monkeypatch.setattr(pl, "su2_version", lambda: "SU2 v0.0")
    with pytest.raises(ValueError, match="su2_version"):
        build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)


def test_legacy_meta_without_code_keys_resumes_with_warning(fake, tmp_path, caplog):
    build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)
    mf = tmp_path / "meta.json"
    mf.write_text(json.dumps({k: v for k, v in json.loads(mf.read_text()).items()
                              if k not in ("code_sha256", "su2_version")}))
    build_hf_dataset(make_cases(1), tmp_path, level=1, ranks=1, jobs=1)
    assert "code_sha256" in caplog.text


def test_pidfile_removed_at_exit_only_if_ours(tmp_path):
    code = ("import sys; from pathlib import Path; from airfoilnet.hf.pipeline import write_pidfile\n"
            "write_pidfile(Path(sys.argv[1]))\n"
            "if len(sys.argv) > 2: Path(sys.argv[1]).write_text('1')\n")
    mine, other = tmp_path / "a.pid", tmp_path / "b.pid"
    subprocess.run([sys.executable, "-c", code, str(mine)], check=True)
    subprocess.run([sys.executable, "-c", code, str(other), "replace"], check=True)
    assert not mine.exists() and other.read_text() == "1"
