# Toolchain setup (macOS, Apple Silicon)

Verified 2026-12-02: macOS 26 (Darwin 25.6), arm64, Homebrew Python 3.12.15, gcc/gfortran 16, open-mpi 5.0.11, XFOIL 6.99, SU2 8.6.0.
Binaries live outside the repo: `~/opt/xfoil/bin/xfoil`, `~/opt/su2/bin/SU2_CFD`. Override with `AIRFOILNET_XFOIL` / `AIRFOILNET_SU2`.

## Python
```
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]' meson ninja   # meson/ninja only needed to build SU2
```
Gmsh >= 4.15, verified with 4.15.2 (Python wheel, bundles the Gmsh library; used by `airfoilnet/hf/mesh.py`) comes in with the
project dependencies; on its own: `.venv/bin/pip install gmsh==4.15.2`. Check: `.venv/bin/python -c "import gmsh; print(gmsh.__version__)"`.

## Compilers
```
brew install gcc open-mpi
# Command Line Tools ship a MacOSX27.0 SDK that Apple clang's linker cannot parse
# ("tapi error: malformed file"); build with the 26.5 SDK instead:
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
```

## XFOIL 6.99 (headless, no X11)
```
mkdir -p ~/opt/src/xfoil && cd ~/opt/src/xfoil
curl -LO https://web.mit.edu/drela/Public/web/xfoil/xfoil6.99.tgz && tar xzf xfoil6.99.tgz
cd Xfoil
FF="-O2 -fdefault-real-8 -std=legacy -fallow-argument-mismatch -w"
# plotlib: compile only the Fortran sources (skip Xwin*.c, which needs X11)
(cd plotlib && for f in plt_base plt_font plt_util plt_color set_subs gw_subs ps_subs plt_old plt_3D; do gfortran -c $FF $f.f; done && ar rs libPlt_gDP.a *.o)
cd bin
for f in xfoil xpanel xoper xtcam xgdes xqdes xmdes xsolve xbl xblsys xpol xplots pntops xgeom xutils \
         modify blplot polplt aread naca spline plutil iopol gui sort dplot profil userio frplot ntcalc; do
  gfortran -c $FF ../src/$f.f -o $f.o; done
gfortran -c $FF ../osrc/osmap.f -o osmap.o
cc -O -DUNDERSCORE -c ../osrc/getosfile.c -o getosfile.o
```
The only source change is replacing the X11 layer: a stub C file defines every undefined `gwx*_` symbol
(`xwin` entry points) as an empty function, generated from the linker's undefined-symbol list:
```
echo "/* headless stub */" > stub_gwx.c
gfortran -o xfoil *.o ../plotlib/libPlt_gDP.a 2>&1 | grep -o "_gwx[a-z_0-9]*" | sort -u | sed 's/^_//; s/.*/void &(void){}/' >> stub_gwx.c
cc -c stub_gwx.c -o stub_gwx.o
gfortran -o xfoil *.o ../plotlib/libPlt_gDP.a
mkdir -p ~/opt/xfoil/bin && cp xfoil ~/opt/xfoil/bin/
```
Smoke test: `printf 'NACA 0012\nOPER\nVISC 1e6\nITER 100\nALFA 5\n\nQUIT\n' | ~/opt/xfoil/bin/xfoil` gives CL 0.558, CD 0.00848.
Plot commands do nothing; always drive it via stdin and write results with `PACC`/`PWRT`, never rely on windows.

## SU2 8.6.0 (MPI, no Python wrapper)
```
mkdir -p ~/opt/src/su2 && cd ~/opt/src/su2
curl -LO https://github.com/su2code/SU2/archive/refs/tags/v8.6.0.tar.gz && tar xzf v8.6.0.tar.gz   # -> SU2-8.6.0
cd SU2-8.6.0
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk PATH=<repo>/.venv/bin:$PATH
touch su2preconfig.timestamp   # the release tarball lacks the git submodules ./meson.py would fetch; use pip meson/ninja
meson setup build --prefix=$HOME/opt/su2 -Dwith-mpi=enabled -Denable-pywrapper=false --buildtype=release
ninja -C build -j10 install
```
Check: `~/opt/su2/bin/SU2_CFD --help` prints `SU2 v8.6.0 "Harrier"`. Then `python scripts/check_tools.py` and `pytest`.
Run in parallel with `mpirun -n N ~/opt/su2/bin/SU2_CFD case.cfg` (unverified: not yet tried on this machine).

## Named airfoil coordinates (`data/airfoils/`)
`sd7037.dat` is the UIUC Airfoil Coordinates Database file, copied unchanged from the aerosandbox 4.2.10 wheel (`aerosandbox-4.2.10-py3-none-any.whl`, path `aerosandbox/geometry/airfoil/airfoil_database/sd7037.dat`); m-selig.ae.illinois.edu was unreachable on 2026-12-02. aerosandbox is not installed or a dependency.
S809 deferred to Phase 2 (not in aerosandbox 4.2.10; UIUC unreachable 2026-12-02).
`load_named` uses the XFOIL convention: LE = point farthest from the TE midpoint to (0,0), rotate so the TE midpoint is on +x, chord 1. Max CST-6 fit error at the file's x stations: naca0012 1.4e-4, naca4412 7.3e-4, sd7037 2.1e-3 (exceeds the 1.5e-3 target: coarse 61-point file, LE region; order kept at 6).
