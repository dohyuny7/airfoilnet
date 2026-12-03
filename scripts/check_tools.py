"""Print resolved solver paths and versions."""
import re
import subprocess

from airfoilnet.tools import su2_path, xfoil_path

x, s = xfoil_path(), su2_path()
print("XFOIL:", x)
xo = subprocess.run([x], input="QUIT\n", capture_output=True, text=True, timeout=30).stdout
print("  ", (re.search(r"XFOIL\s+Version\s+[\d.]+", xo) or re.search(r"Version\s+[\d.]+", xo)).group(0))
print("SU2_CFD:", s)
so = subprocess.run([s, "--help"], capture_output=True, text=True, timeout=30)
print("  ", re.search(r"SU2 v[\d.]+\s*\S*", so.stdout + so.stderr).group(0))
