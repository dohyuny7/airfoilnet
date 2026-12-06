# Phase 2 validation (Task 7)

SU2 SA RANS at level L3 (about 98k cells), residual stop, cold start, 1 rank per case; XFOIL tripped 0.01/0.10 (dataset setting), plus both trips at 0.05 for the Ladson comparison.
Figures: `docs/figures/phase2/{naca0012_validation,naca4412_tmr_case,naca4412_re3e6_sweep,naca4412_cp_a13.87,s809_validation}.png`; table CSV: `docs/figures/phase2/validation_errors.csv`.

**Turbulence state.** SU2 SA is fully turbulent from the leading edge. The experiments (Ladson, Coles & Wadcock) and XFOIL are tripped (XFOIL at 0.01/0.10 or 0.05/0.05, with e^N transition ahead of the trip where applicable). This likely explains part of the low-alpha Cd offset (SU2 is +5.6 counts vs Ladson at alpha <= 10, XFOIL +0.2 to +1.8) and part of the S809 Cd and Cm gap between SU2 and XFOIL; no separate attribution was made.

Error = source minus reference, source interpolated linearly at the reference alphas. `_lo`: reference alpha <= 10; `_near`: reference points within 4 deg below the reference Cl_max alpha (up to it, so for Ladson the window ends at 17.24 deg and says nothing about post-stall behaviour). Cl and Cm absolute, Cd in counts. NACA 4412 at 13.87 has no experimental Cl/Cd in the repo (only Cp), so its "reference" is the TMR CFL3D/FUN3D SA values (codes, not experiment). S809 has no experimental data in the repo (RANS vs XFOIL only, Re 1e6, M 0.15 assumed). Ladson has no Cm, so Cm errors are empty.

**Cl_max rows.** Alpha step is 1-2 deg. Where the peak is the last computed alpha it is not bracketed, so the value is a lower bound (marked in `note`): XFOIL NACA 0012 (>= 1.739 / 1.744 at >= 18 deg), SU2 NACA 4412 Re 3e6 (>= 1.83 at >= 16 deg), S809 both sources (SU2 >= 1.318, XFOIL >= 1.166, at >= 16 deg). The NACA 4412 TMR case is a single alpha, so it has no Cl_max row. Statements such as "XFOIL overpredicts Cl_max by about 0.1" are therefore lower bounds on the overprediction.

**Oscillating cases.** NACA 4412 alpha 13.87 (Re 1.52e6, M 0.09) and NACA 4412 Re 3e6 alpha 10 did not converge in 20000 iterations (`oscillating`; coefficients are window means). Table rows that use them carry a `note` ("non-converged SU2 alpha: ..."): both NACA 4412 TMR rows for SU2, and the NACA 4412 Re 3e6 SU2-vs-XFOIL row (alpha 10 enters the alpha <= 10 mean). The Cp figure shows a final-iterate snapshot of the oscillating alpha 13.87 case and is labelled so.

| set | ref | source | n_lo | cl_lo | cd_lo | n_near | cl_near | cd_near | note | clmax | alpha_clmax | cm_lo | cm_near |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n0012 | Ladson exp (tripped) | SU2 SA L3 | 21 | 0.01563 | 5.58 | 14 | 0.03668 | 54.8 |  |  |  |  |  |
| n0012 | Ladson exp (tripped) | XFOIL 0.01/0.10 | 21 | 0.02148 | 1.76 | 14 | 0.103 | 8.722 |  |  |  |  |  |
| n0012 | Ladson exp (tripped) | XFOIL 0.05/0.05 | 21 | 0.02286 | 0.2325 | 14 | 0.1046 | 0.9092 |  |  |  |  |  |
| n0012 | Cl_max | SU2 SA L3 |  |  |  |  |  |  |  | 1.648 | 17 |  |  |
| n0012 | Cl_max | XFOIL 0.01/0.10 |  |  |  |  |  |  | LOWER BOUND: peak at last alpha, unbracketed | 1.739 | 18 |  |  |
| n0012 | Cl_max | XFOIL 0.05/0.05 |  |  |  |  |  |  | LOWER BOUND: peak at last alpha, unbracketed | 1.744 | 18 |  |  |
| n0012 | Cl_max | Ladson exp (tripped) |  |  |  |  |  |  |  | 1.635 | 17.24 |  |  |
| n4412_tmr | TMR CFL3D SA (code) | SU2 SA L3 |  |  |  | 1 | -0.02238 | 2.155 | non-converged SU2 alpha: 13.87 (oscillating) |  |  |  |  |
| n4412_tmr | TMR CFL3D SA (code) | XFOIL 0.01/0.10 |  |  |  | 1 | -0.0742 | 7.4 |  |  |  |  |  |
| n4412_tmr | TMR FUN3D SA (code) | SU2 SA L3 |  |  |  | 1 | -0.01838 | -6.445 | non-converged SU2 alpha: 13.87 (oscillating) |  |  |  |  |
| n4412_tmr | TMR FUN3D SA (code) | XFOIL 0.01/0.10 |  |  |  | 1 | -0.0702 | -1.2 |  |  |  |  |  |
| n4412_re3 | Cl_max | SU2 SA L3 |  |  |  |  |  |  | LOWER BOUND: peak at last alpha, unbracketed | 1.83 | 16 |  |  |
| n4412_re3 | Cl_max | XFOIL 0.01/0.10 |  |  |  |  |  |  | LOWER BOUND: peak at last alpha, unbracketed | 1.784 | 16 |  |  |
| n4412_re3 | XFOIL 0.01/0.10 (no exp data) | SU2 SA L3 | 8 | -0.01403 | 3.614 | 3 | 0.03074 | -0.5866 | non-converged SU2 alpha: 10 (oscillating) |  |  | 0.001234 | -0.01339 |
| s809 | Cl_max | SU2 SA L3 |  |  |  |  |  |  | LOWER BOUND: peak at last alpha, unbracketed | 1.318 | 16 |  |  |
| s809 | Cl_max | XFOIL 0.01/0.10 |  |  |  |  |  |  | LOWER BOUND: peak at last alpha, unbracketed | 1.166 | 16 |  |  |
| s809 | XFOIL 0.01/0.10 (no exp data) | SU2 SA L3 | 8 | 0.04587 | -6.835 | 3 | 0.1799 | -51.29 |  |  |  | -0.009263 | -0.03411 |

Non-converged: the two cases above (yellow X marker in the figures). All other 35 cases converged. NACA 0012 alpha 17 and 18 took about 15k iterations. Longest case 168 min wall (9 cases sharing the CPU).

Observations (no tuning was done): on NACA 0012 SU2's computed Cl_max (1.648 at 17 deg, 1 deg resolution) is close to Ladson's 1.635 at 17.24 deg, while XFOIL is at least 0.1 higher. However, Ladson stalls abruptly at alpha >= 18 (Cl falls to about 1.0-1.2, Cd rises to 1800-4300 counts), whereas SU2 SA (Cl 1.64 at 18) and XFOIL (1.74 at 18) stay near their maximum: neither captures the experimental stall, and the near-Cl_max window (ends 17.24 deg) does not measure this. At alpha <= 10 all are within about 0.02 in Cl. SU2 Cd near Cl_max is +55 counts (stall onset). SU2 Cm differs from XFOIL above 15 deg.
