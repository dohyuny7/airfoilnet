# Phase 2 validation (Task 7)

SU2 SA RANS at level L3 (about 98k cells), residual stop, cold start, 1 rank per case; XFOIL tripped 0.01/0.10 (dataset setting), plus both trips at 0.05 for the Ladson comparison.
Figures: `docs/figures/phase2/{naca0012_validation,naca4412_tmr_case,naca4412_re3e6_sweep,naca4412_cp_a13.87,s809_validation}.png`; table CSV: `docs/figures/phase2/validation_errors.csv`.

Error = source minus reference, source interpolated linearly at the reference alphas. `_lo`: reference alpha <= 10; `_near`: reference points within 4 deg below the reference Cl_max alpha (up to it). Cl and Cm absolute, Cd in counts. NACA 4412 at 13.87 has no experimental Cl/Cd in the repo (only Cp), so its "reference" is the TMR CFL3D/FUN3D SA values (codes, not experiment). S809 has no experimental data in the repo (RANS vs XFOIL only, Re 1e6, M 0.15 assumed). Ladson has no Cm, so Cm errors are empty. Cl_max rows list max Cl over the computed points (alpha step 1-2 deg, so alpha at Cl_max is coarse; XFOIL's 18 is the end of its range).

| set | ref | source | n_lo | cl_lo | cd_lo | n_near | cl_near | cd_near | clmax | alpha_clmax | cm_lo | cm_near |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n0012 | Ladson exp (tripped) | SU2 SA L3 | 21 | 0.01563 | 5.58 | 14 | 0.03668 | 54.8 |  |  |  |  |
| n0012 | Ladson exp (tripped) | XFOIL 0.01/0.10 | 21 | 0.02148 | 1.76 | 14 | 0.103 | 8.722 |  |  |  |  |
| n0012 | Ladson exp (tripped) | XFOIL 0.05/0.05 | 21 | 0.02286 | 0.2325 | 14 | 0.1046 | 0.9092 |  |  |  |  |
| n0012 | Cl_max | SU2 SA L3 |  |  |  |  |  |  | 1.648 | 17 |  |  |
| n0012 | Cl_max | XFOIL 0.01/0.10 |  |  |  |  |  |  | 1.739 | 18 |  |  |
| n0012 | Cl_max | XFOIL 0.05/0.05 |  |  |  |  |  |  | 1.744 | 18 |  |  |
| n0012 | Cl_max | Ladson exp (tripped) |  |  |  |  |  |  | 1.635 | 17.24 |  |  |
| n4412_tmr | TMR CFL3D SA (code) | SU2 SA L3 |  |  |  | 1 | -0.02238 | 2.155 |  |  |  |  |
| n4412_tmr | TMR CFL3D SA (code) | XFOIL 0.01/0.10 |  |  |  | 1 | -0.0742 | 7.4 |  |  |  |  |
| n4412_tmr | TMR FUN3D SA (code) | SU2 SA L3 |  |  |  | 1 | -0.01838 | -6.445 |  |  |  |  |
| n4412_tmr | TMR FUN3D SA (code) | XFOIL 0.01/0.10 |  |  |  | 1 | -0.0702 | -1.2 |  |  |  |  |
| n4412_tmr | Cl_max | SU2 SA L3 |  |  |  |  |  |  | 1.699 | 13.87 |  |  |
| n4412_tmr | Cl_max | XFOIL 0.01/0.10 |  |  |  |  |  |  | 1.647 | 13.87 |  |  |
| n4412_re3 | Cl_max | SU2 SA L3 |  |  |  |  |  |  | 1.83 | 16 |  |  |
| n4412_re3 | Cl_max | XFOIL 0.01/0.10 |  |  |  |  |  |  | 1.784 | 16 |  |  |
| n4412_re3 | XFOIL 0.01/0.10 (no exp data) | SU2 SA L3 | 8 | -0.01403 | 3.614 | 3 | 0.03074 | -0.5866 |  |  | 0.001234 | -0.01339 |
| s809 | Cl_max | SU2 SA L3 |  |  |  |  |  |  | 1.318 | 16 |  |  |
| s809 | Cl_max | XFOIL 0.01/0.10 |  |  |  |  |  |  | 1.166 | 16 |  |  |
| s809 | XFOIL 0.01/0.10 (no exp data) | SU2 SA L3 | 8 | 0.04587 | -6.835 | 3 | 0.1799 | -51.29 |  |  | -0.009263 | -0.03411 |

Non-converged: NACA 4412 Re 1.52e6 M 0.09 alpha 13.87 and NACA 4412 Re 3e6 alpha 10 are `oscillating` (20000 iterations, coefficients are window means; plotted with a yellow X marker). All other 35 cases converged. NACA 0012 alpha 17 and 18 took about 14.5k-15k iterations. Longest case 168 min wall (9 cases sharing the CPU).

Observations (no tuning was done): on NACA 0012 RANS matches Ladson Cl_max (1.648 at 17 deg vs 1.635 at 17.24) while XFOIL overpredicts it by about 0.1 (1.74); at alpha <= 10 both are within about 0.02 in Cl, RANS Cd is +5.6 counts high, XFOIL +1.8 (0.05 trips: +0.2). Near Cl_max RANS Cd is +55 counts (at 17-18 deg it is already heading into stall); Cm from RANS differs from XFOIL above 15 deg.
