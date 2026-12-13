# Phase 3 overnight log and assumptions (2026-12-12/13)

The user was offline and asked me to drive Phase 3 on the Windows PC and note every assumption. Newest entries at the bottom.

## Assumptions
- A1. Machine: Windows PC (user's decision), SU2 run inside WSL2 Ubuntu 24.04 (Phase 2 plan's recommendation for the PC).
- A2. WSL user `dohyun` with passwordless sudo; `/etc/wsl.conf` sets it as default and enables systemd.

## Timeline
- WSL2 features + WSL 3.0.5 installed (12-11); PC restarted by the user; Ubuntu 24.04 installed, compilers/MPI/Python installed (gcc 13.3, Open MPI 4.1.6, Python 3.12.3). WSL sees 28 logical CPUs, 15 GB RAM (WSL default of half the PC's 32 GB).
- Repo clone + venv started; then SSH to the PC began timing out (Tailscale pings intermittent, relayed via peer-relay, no direct connection).
- A3. Phase 3 cases (`scripts/make_hf_cases.py`, `data/hf_cases_phase3.parquet`): 100 training-pool polars (maximin designs from LF train+val, 1 LF Re each, 7 stratified alphas) + 20 test designs x 2 Re (lowest/highest LF Re) + 4 named airfoils x Re 1e6/6e6, test sweeps of 15 alphas (2 deg spacing, 1 deg from 12-18). 148 polars, 1,420 points. Tier 1 runs first.
- A4. Core budget is now `AIRFOILNET_MAX_CORES` (default 9, unchanged on the Mac).
- 12-13: SSH dropped for ~1 h twice (Tailscale relayed, never direct); PC does not sleep (AC standby = never). Detached tmux in WSL survives SSH drops. A keepalive scheduled task + `.wslconfig` change was refused by the permission classifier and not made.
- 12-13 ~14:00: user said stop. Toolchain setup in tmux was stopped; no tmux session or build process left on the PC. SU2/XFOIL install on the PC not confirmed complete. Nothing launched for Phase 3. Next: rerun `~/setup_pc.sh` (in tmux), then NACA 0012 L1-L4 re-verification on the PC (doubles as the PC benchmark), then the mesh-level call and launch.
- `tests/lf/test_xfoil.py::test_partial_results_survive_hang` failed once under load on the Mac and passed on rerun (timing-sensitive; unrelated).
