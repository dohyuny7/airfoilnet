# Phase 3 setup notes (2026-12-12/13)

RANS case list and settings fixed before the Phase 3 run. The production run was done later on the Mac.

- A3. Phase 3 cases (`scripts/make_hf_cases.py`, `data/hf_cases_phase3.parquet`): 100 training-pool polars (maximin designs from LF train+val, 1 LF Re each, 7 stratified alphas) + 20 test designs x 2 Re (lowest/highest LF Re) + 4 named airfoils x Re 1e6/6e6, test sweeps of 15 alphas (2 deg spacing, 1 deg from 12-18). 148 polars, 1,420 points. Tier 1 runs first.
- A4. Core budget is now `AIRFOILNET_MAX_CORES` (default 9, unchanged on the Mac).
- `tests/lf/test_xfoil.py::test_partial_results_survive_hang` failed once under load on the Mac and passed on rerun (timing-sensitive; unrelated).
