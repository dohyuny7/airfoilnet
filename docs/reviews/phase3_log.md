# Phase 3 overnight log and assumptions (2026-12-12/13)

The user was offline and asked me to drive Phase 3 on the Windows PC and note every assumption. Newest entries at the bottom.

## Assumptions
- A1. Machine: Windows PC (user's decision), SU2 run inside WSL2 Ubuntu 24.04 (Phase 2 plan's recommendation for the PC).
- A2. WSL user `dohyun` with passwordless sudo; `/etc/wsl.conf` sets it as default and enables systemd.

## Timeline
- WSL2 features + WSL 3.0.5 installed (12-11); PC restarted by the user; Ubuntu 24.04 installed, compilers/MPI/Python installed (gcc 13.3, Open MPI 4.1.6, Python 3.12.3). WSL sees 28 logical CPUs, 15 GB RAM (WSL default of half the PC's 32 GB).
- Repo clone + venv started; then SSH to the PC began timing out (Tailscale pings intermittent, relayed via peer-relay, no direct connection).
