import re
import subprocess

import pytest

from airfoilnet.tools import su2_path, xfoil_path


def test_xfoil_found():
    assert xfoil_path().exists()


def test_su2_version_at_least_8():
    out = subprocess.run([su2_path(), "--help"], capture_output=True, text=True, timeout=30)
    assert int(re.search(r"SU2 v(\d+)", out.stdout + out.stderr).group(1)) >= 8


def test_missing_binary_raises(monkeypatch):
    monkeypatch.setenv("AIRFOILNET_XFOIL", "/nonexistent/xfoil")
    with pytest.raises(FileNotFoundError):
        xfoil_path()
