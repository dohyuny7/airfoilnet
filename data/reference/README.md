# V&V reference data (fetched 2026-12-05)

TMR files come from https://tmbwg.github.io/turbmodels/ , the official mirror of
https://turbmodels.larc.nasa.gov/ (same paths). Raw downloads were converted to CSV; every number comes from a source file or page table.
Common columns: re, mach, alpha (deg), cl, cd, source, condition. NaN = not given by the source.

| File | Source URL (under the mirror) | Conditions | Trip / turbulence state |
|---|---|---|---|
| tmr_naca0012_sa.csv | naca0012numerics_val_sa_withpv.html and naca0012numerics_val_sa_withoutpv.html; data NACA0012numerics_val/{fun3d,cfl3d}_results_sa_withN.dat, {fun3d,cfl3d,tau}_results_sa_nopv_withN.dat, cfl3d_results_sa_nopv_2ndorderturbadvection_withN.dat | NACA 0012, Re 6e6, M 0.15, **alpha 10 only** (the TMR verification case has no alpha 0/15). Finest grid of grid family II (TMR's preferred family): N = 14.69M cells (7169x2049). Columns cl, cd, cm (about 0.25c) | Fully turbulent SA (CFL3D) / SA-neg (FUN3D, TAU). `condition` gives farfield point-vortex BC or not and turbulence-advection order (CFL3D default 1st order; FUN3D/TAU 2nd). TMR's infinite-grid bounds with PV: CL 1.0912-1.0913, CD 0.01221-0.01222. |
| tmr_naca0012_sa_897x257.csv | naca0012_val_sa.html (summary table, validation page) | alpha 0/10/15, Re 6e6, M 0.15; 7 codes (CFL3D, FUN3D, NTS, JOE, SUMB, TURNS, GGNS) | Fully turbulent SA on the 897x257 grid (GGNS adaptive), coarser than the file above; kept only because it is the sole TMR SA source for alpha 0 and 15. CL at alpha 0 is listed as "approx 0" and stored as 0.0 (exactly 0 by symmetry of the section). cm not given (NaN). |
| tmr_naca0012_cp_cfl3d.csv | NACA0012_validation/n0012cp_cfl3d_sa.dat (linked from naca0012_val_sa.html; fetched 2026-12-06) | NACA 0012, Re 6e6, M 0.15, alpha 0/10/15; CFL3D SA, 897x257 grid, point-vortex farfield; columns alpha, x, cp (one Tecplot zone per alpha, upper and lower surface in file order) | Fully turbulent SA. Source notes results very near the TE carry high numerical error. |
| ladson_naca0012.csv | NACA0012_validation/CLCD_Ladson_expdata.dat (Ladson, NASA TM 4074, 1988) | Re 6e6, M 0.15, alpha -4..19 | Experiment, tripped (80/120/180 grit, in `condition`). Points past stall (CL drop) are included as in the source. |
| tmr_naca4412.csv | naca4412sep_val_sa.html (text) | NACA 4412 (Coles & Wadcock case), alpha 13.87, Re 1.52e6, M 0.09; CFL3D and FUN3D | Fully turbulent SA, 897x257 (second-finest) grid. Experiment was tripped (2.5%c upper, 10.3%c lower). The page gives no experimental CL/CD. |
| tmr_naca4412_cp_exp.csv | NACA4412sep_validation/naca4412.cp.expt.dat | alpha 13.87, Re 1.52e6 | Experimental surface Cp (x, y, cp), tripped. |
| tmr_naca4412_cp_cfl3d.csv | NACA4412sep_validation/n4412_cfl3d_cp_sa.dat | same, CFL3D SA, 897x257 | Fully turbulent. |

Geometry (data/airfoils/):
- naca0012_tmr.dat: generated from the sharp-TE formula on naca0012_val.html, coefficients verbatim:
  y = +-0.594689181*[0.298222773*sqrt(x) - 0.127125232*x - 0.357907906*x^2 + 0.291984971*x^3 - 0.105174606*x^4]. 1001 cosine-spaced points per side (2001 total, shared LE), Selig order. Max thickness 11.894%.
- s809.dat: Table 2 of Somers, "Design and Experimental Results for the S809 Airfoil", NREL/SR-440-6918 (March 1989), fetched from https://www.osti.gov/servlets/purl/437668 (OSTI 437668; the OCR text layer was read, coordinates checked for monotone x and smooth z). The source table has no LE point; (0,0) was added.

Skipped:
- S809 rough (tripped) and clean Cl/Cd/Cm: the report gives them only as figures (Delft low-speed tunnel plots, pp. 24+); no data tables. No hand-digitizing. There is therefore no `s809_*` reference CSV.
- TMR NACA 0012 Cf file, Gregory/Abbott/McCroskey data, and CFL3D CL/CD curve (n0012clcd_cfl3d_sa.dat): not needed by the brief.
