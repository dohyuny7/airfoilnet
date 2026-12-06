# Phase 2 Task 5: SU2 wall-time benchmark

Machine: this Mac (9 usable SU2 slots assumed by the (ranks x jobs) grid). Script: `scripts/benchmark_su2.py` (resumable; raw data in git-ignored `data/raw/hf_benchmark/`).
Benchmark set: 2 training designs (ids 1307 cambered, 8005 plain) x Re {1e6, 6e6} x alpha {0, 8, 14}, mesh L2 (~50k cells), SA model, `stop="residual"`, `warm=False`. Every case is a single-alpha job.

**The benchmark was stopped early at the user's request.** Only stage A (config comparison) ran, and its second config is incomplete. Everything below comes from that data.

## Per-config results (L2)

| Config (ranks x jobs) | Cases done | Throughput (cases/h) | Mean wall (s) | Max wall (s) | Mean iters | Status |
|---|---|---|---|---|---|---|
| 1 x 9 | 12 / 12 | 36.2 (measured); 54.8 (ideal-packing) | 592 | 947 | 2589 | 12 converged |
| 3 x 3 | 10 / 12 | 13.7 (measured); 15.5 (ideal-packing) | 696 | 1218 | 6455 | 10 converged |
| 9 x 1 | 0 | not measured | - | - | - | - |

Throughput methods (labelled):
- 1x9, measured: 12 cases / stage wall 1193.6 s (`stages.json`). With 12 cases on 9 slots there are two waves, so the tail leaves slots idle and this underestimates steady state.
- 1x9, ideal-packing: 3600 x 9 / mean per-case wall. Upper bound for a long queue.
- 3x3, measured: no stage wall was recorded. The stage start is the mtime of its `meta.json` (1796497925, which equals the 1x9 start + 1193.6 s, consistent). The last finished shard is at 1796500559, so 10 cases in 2634 s. Two cases (d8005, Re 6e6, alpha 0 and 14) were still running when stopped, so this slightly underestimates, and a mtime-derived time has about 1 s resolution.
- 3x3, ideal-packing: 3600 x 3 / mean per-case wall (696 s), over the 10 finished cases.

Note: on the 10 cases both configs finished, 3x3 ran 2.73x more iterations per case (mean 6455 vs 2364 at 1x9; mean wall 696 s vs 589 s) to reach the same residual stop, with matching coefficients to ~1e-5 relative (e.g. d1307 Re 1e6 alpha 14 cl 1.238105 vs 1.238108). Per-iteration cost fell from ~239 ms to ~109 ms, so 3 ranks give about 2.2x speedup per iteration but lose it to the extra iterations, and never recover the 3x lost from running 3 jobs instead of 9. Partitioned multigrid/linear-solver convergence is the likely cause; I did not diagnose it.

## Ranking

1. 1 rank x 9 jobs: 2.3x (measured) to 3.5x (ideal) the throughput of 3x3.
2. 3 ranks x 3 jobs.
3. 9 ranks x 1 job: not measured. Expected to be worst at 50k cells: 3 ranks already showed ~2.2x per-iteration speedup on 3x the cores plus an iteration-count penalty, and 9 partitions of a 50k-cell mesh (~5.5k cells per rank) would have even worse communication-to-compute ratio. This is an expectation, not a measurement.

## Phase 3 budget projection (L2, provisional)

Assumptions: Phase 3 is ~1,500 single-alpha cases (500-800 training points plus test set, per the spec); L2 mesh; 1x9; residual stop; cold start; case mix similar to this 12-case set (mean 592 s, mean 2589 iters, incl. alpha 14 near stall); no failures needing reruns; machine not thermally throttled over days.

| Throughput basis | Cases/h | 1,500 cases |
|---|---|---|
| Measured (conservative) | 36.2 | ~41 h |
| Ideal packing | 54.8 | ~27 h |

Plan for 30-45 h on this Mac at L2. This is a planning estimate, not an uncertainty bound: it rests on 2 designs and alpha 0/8/14 only (mean 1x9 wall by alpha: 580 / 439 / 756 s; alpha 16, likely the slowest, was not run), so the real figure could fall outside it. Scaling to the Windows PC (i7-14700, 20 cores) by core count (9 -> 20 slots, ~2.2x) would give roughly 12-20 h; this is an estimate only, not measured, and ignores clock, memory-bandwidth and P/E-core differences. L3 (~99k cells) and L4 (~199k) costs were not measured; Task 6's grid study should supply them. As a rough prior only, wall scales at least with cell count (~2x per level) and with more iterations, so L3 could be 2x or more of the L2 figures.

## Machine recommendation (Phase 3)

Recommendation: run Phase 3 on the Mac at 1x9, in chunks over roughly 2 nights (about 27-41 h of compute at L2, resumable shards), and keep the PC as an option if L3 turns out to be needed.
- Mac: already set up and verified (Phase 2 was run here because remote-controlling the PC was too much overhead). Cost: sustained 9-core load for 1-2 days, with thermal and noise concerns; run in chunks with breaks if it runs hot.
- Windows PC (i7-14700, 20 cores): estimated ~12-20 h at L2 (core-count scaling only, unmeasured) and better for long hot runs, but needs WSL2/SU2 setup, a re-verification of the pipeline and remote-control overhead.
- If Task 6 picks L3 or finer, the Mac time grows to 2x or more and the PC becomes more attractive. The final call is the user's.

## Recommended production configuration

`ranks=1, jobs=9, warm=False, stop="residual"`. Warm start stays off by default: Task 4 on NACA 0012 L1 alpha 4 showed warm was slower for residual stop (cold 1733 iters vs warm 2761) and about equal for the coefficient stop (2377 vs 2449).

## What was not measured

- Stage cut short by user stop: 3x3 is 10/12 cases with no recorded stage wall (derived from file times above).
- 9 ranks x 1 job.
- The full 72-case L2 set (stage B) and the repeat on all 6 designs.
- The L3 subset (24 cases), so no L3/L4 timing.
- Warm vs cold alpha sweeps on cambered designs (stage C); only the Task 4 NACA 0012 data point exists.
- Windows PC timing (estimate only).
- Only 2 designs were timed; wall varies ~3x across cases (328-947 s at 1x9), so these means carry wide uncertainty.
