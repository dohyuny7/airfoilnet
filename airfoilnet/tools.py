"""Locate external solver binaries (XFOIL, SU2_CFD)."""
import os
import shutil
from pathlib import Path

_HINT = "see docs/setup.md, or set {env} to the binary path"


def _resolve(env: str, name: str, default: Path) -> Path:
    override = os.environ.get(env)
    found = override or shutil.which(name) or (str(default) if default.exists() else None)
    if not found or not Path(found).exists():
        raise FileNotFoundError(f"{name} not found ({env}={override!r}); " + _HINT.format(env=env))
    return Path(found)


def xfoil_path() -> Path:
    return _resolve("AIRFOILNET_XFOIL", "xfoil", Path.home() / "opt/xfoil/bin/xfoil")


def su2_path() -> Path:
    return _resolve("AIRFOILNET_SU2", "SU2_CFD", Path.home() / "opt/su2/bin/SU2_CFD")
