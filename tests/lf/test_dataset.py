import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airfoilnet.geometry.sampling import sample_designs
from airfoilnet.lf import dataset
from airfoilnet.lf.dataset import build_lf_dataset, load_lf_dataset

ALPHAS = np.array([0.0, 4.0])
KEY = ["design_id", "re", "alpha"]
COLS = (["design_id", "split"] + [f"c{i}" for i in range(14)] +
        ["re", "alpha", "cl", "cd", "cdp", "cm", "xtr_top", "xtr_bot", "converged", "suspect", "transition"])


@pytest.fixture(scope="module")
def designs():
    return sample_designs(4, seed=1)


def _build(designs, out, workers=1, transition="free"):
    build_lf_dataset(designs, 2, ALPHAS, transition, out, workers=workers, seed=0, shard_size=2)
    return load_lf_dataset(out)


def test_row_count(designs, tmp_path):
    df = _build(designs, tmp_path)
    assert len(df) == 16 and list(df.columns) == COLS
    assert df.re.between(1e6, 6e6).all() and (df.transition == "free").all()


def test_split_constant_per_design(designs, tmp_path):
    assert (_build(designs, tmp_path).groupby("design_id").split.nunique() == 1).all()


def test_parallel_matches_serial(designs, tmp_path):
    a = _build(designs, tmp_path / "a", workers=1).sort_values(KEY).reset_index(drop=True)
    b = _build(designs, tmp_path / "b", workers=4).sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_resume_no_duplicates(designs, tmp_path):
    _build(designs, tmp_path)
    (tmp_path / "shard_0001.parquet").unlink()
    df = _build(designs, tmp_path)
    assert len(df) == 16 and not df.duplicated(KEY).any()


def test_tmp_shard_ignored(designs, tmp_path):
    (tmp_path / "shard_0000.parquet.tmp").write_bytes(b"garbage")
    df = _build(designs, tmp_path)  # must still build shard 0
    assert len(df) == 16


def test_tripped_small(designs, tmp_path):
    build_lf_dataset(designs[:1], 1, np.array([2.0]), "tripped", tmp_path, workers=1)
    df = load_lf_dataset(tmp_path)
    assert len(df) == 1 and (df.transition == "tripped").all()


def test_worker_exception_gives_nan_rows(designs, tmp_path, monkeypatch):
    real = dataset.run_polar
    calls = []

    def flaky(coords, re, alphas, transition, **kw):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("boom")
        return real(coords, re, alphas, transition, **kw)

    monkeypatch.setattr(dataset, "run_polar", flaky)
    df = _build(designs, tmp_path)  # workers=1 runs in-process so the patch applies
    assert len(df) == 16
    bad = df[df.cl.isna()]
    assert len(bad) == 2 and not bad.converged.any() and not bad.suspect.any()
    assert bad.design_id.nunique() == 1 and bad.re.nunique() == 1


SCRIPT = str(Path(__file__).parents[2] / "scripts" / "build_lf_dataset.py")  # independent of the cwd


def test_cli_runs_parallel(tmp_path):
    r = subprocess.run([sys.executable, SCRIPT, "--n-designs", "2", "--re-per-design", "1", "--workers", "2",
                        "--transition", "free", "--alphas", "0", "4", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert len(load_lf_dataset(tmp_path)) == 4


def test_resume_param_mismatch_raises(designs, tmp_path):
    _build(designs, tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        build_lf_dataset(designs, 2, ALPHAS, "free", tmp_path, workers=1, seed=1, shard_size=2)


def test_load_rejects_duplicate_keys(designs, tmp_path):
    _build(designs, tmp_path)
    (tmp_path / "shard_0001.parquet").write_bytes((tmp_path / "shard_0000.parquet").read_bytes())
    with pytest.raises(AssertionError, match="duplicate"):
        load_lf_dataset(tmp_path)


def _group(pgid):
    out = subprocess.run(["pgrep", "-g", str(pgid)], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def test_sigterm_kills_workers(tmp_path):
    # own session => own process group: only this run's processes are inspected/killed
    p = subprocess.Popen([sys.executable, SCRIPT, "--n-designs", "40", "--transition",
                          "tripped", "--workers", "2", "--shard-size", "40", "--out", str(tmp_path)],
                         start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):  # wait up to 20 s for the parent + 2 workers to appear
            if len(_group(p.pid)) >= 3:
                break
            time.sleep(0.2)
        assert len(_group(p.pid)) >= 3, "workers not up"
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=10)
        for _ in range(100):
            if not _group(p.pid):
                break
            time.sleep(0.1)
        assert _group(p.pid) == []
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_missing_xfoil_fails_before_any_shard(designs, tmp_path, monkeypatch):
    def gone():
        raise FileNotFoundError("xfoil")
    monkeypatch.setattr(dataset, "xfoil_path", gone)
    with pytest.raises(FileNotFoundError):
        _build(designs, tmp_path)
    assert not list(tmp_path.glob("shard_*"))


def test_mostly_errored_shard_not_written(designs, tmp_path, monkeypatch):
    from airfoilnet.lf import xfoil
    monkeypatch.setattr(xfoil, "xfoil_path", lambda: tmp_path / "no_such_xfoil")  # Popen -> FileNotFoundError
    with pytest.raises(RuntimeError, match="errored"):
        _build(designs, tmp_path)
    assert not list(tmp_path.glob("shard_*"))
