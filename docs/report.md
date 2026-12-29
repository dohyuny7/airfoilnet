# Predicting RANS airfoil polars from XFOIL and 100 RANS airfoils

Dohyun Yang, December 2026. Code, data and model weights are in this repository.

## Summary

XFOIL takes seconds per polar but is least reliable near stall. RANS took about 47 core-minutes per point here. This project trains a neural network on many XFOIL results, fine-tunes it on RANS results for 100 airfoils, and asks how close it gets to RANS on airfoils it has never seen.

On 20 unseen airfoils, the multi-fidelity model is closer to the project's own fully turbulent RANS than NeuralFoil: 2.8 % mean Cd error before stall (8.5 counts) against 6.5 % (18.3 counts). RANS-only models trained on the same runs reached 29.3 counts at best. The errors are measured against RANS, not experiment, and most of what remains is near stall.

1 count = 1e-4 in Cd. "Before stall" means up to the angle of the RANS Cl_max.

![Drag error by method](figures/portfolio/method_comparison.png)

## 1. Problem and scope

- Inputs: airfoil shape (14 CST coefficients [1], 0.25 % chord trailing edge), Re from 1 to 6 million, alpha from -4 to 18 deg, Mach 0.15.
- Outputs: Cl, Cd and Cm about the quarter chord, each with a standard deviation.
- Shapes: random CST airfoils, 8 to 18 % thick, with bounds built around NACA 0012, NACA 4412 and SD7037.
- Flow: fully turbulent. RANS has no transition model, and XFOIL is tripped at x/c = 0.01 on the suction side and 0.10 on the pressure side.

## 2. Data

**XFOIL [2].** 10,000 airfoils, 3 Reynolds numbers each, 23 angles: 690,000 points, of which 94.9 % are usable. A converged XFOIL point can still be wrong, for example when a trip sits upstream of the stagnation point and has no effect, so points that fail a trip or smoothness check are dropped.

**RANS.** SU2 8.6 [3] with the Spalart-Allmaras model [4] on structured C-meshes of about 98,000 cells, 500 chords to the far field, resolved to the wall (y+ near 1, at most 1.75). In total 1,420 points, about 1,120 core-hours.

| Set | Airfoils | Points | Usable |
|---|---|---|---|
| Training | 100 random | 700 (7 angles, one Re each) | 684 |
| Test, random | 20 | 600 (15 angles, two Re each) | 582 |
| Test, named | NACA 0012, NACA 4412, SD7037, S809 | 120 | 112 |

Of the 1,420 points, 1,053 converged fully. Another 325 hit the 10,000-iteration cap but were steady: Cl within ±0.002 and Cd within ±1 count over 1,000 iterations. Those are kept as window averages. The other 42 are not used. Keeping only fully converged points gives the same ranking of methods.

## 3. How good is the RANS?

**Verification.** NACA 0012 at Re 6 million on four mesh levels, against NASA's Turbulence Modeling Resource [5]. At alpha 10 the grid-extrapolated result is within 0.03 % on Cl and 0.2 counts on Cd, with observed order about 2.

![Grid convergence](figures/phase2/naca0012_grid_convergence.png)

The production mesh (level 3 of 4) does not meet the targets I set. At alpha 10 its Cd is 4.4 counts above the extrapolated value against a target of 1 count, and its grid convergence index [6] is 4.5 % against 2 %. The finest level missed the 1-count target too. Level 3 was a trade between bias and run time, and the models inherit its bias.

**Validation.** Against Ladson's tripped wind-tunnel data [7] for NACA 0012 up to alpha 10, Cl is 0.016 high and Cd 5.6 counts high on average. Cl_max is 1.648 against 1.635 measured. Neither SU2 nor XFOIL reproduces the abrupt stall in the experiment at 18 deg and above.

![NACA 0012 against experiment](figures/phase2/naca0012_validation.png)

So the RANS carries errors of about 5 counts in attached flow on this airfoil. The models are trained to match this RANS, and a smaller error against it is not a smaller error against reality.

## 4. Models

Five models learn from RANS, all on the same training airfoils:

| Model | Idea | Uses XFOIL |
|---|---|---|
| Transfer | XFOIL network, fine-tuned on RANS | yes |
| Delta | XFOIL network plus a learned correction | yes |
| Co-kriging | Gaussian process on RANS with the XFOIL network as a scaled mean [8] | yes |
| Network, Gaussian process | RANS only | no |

NeuralFoil [9], XFOIL itself and the XFOIL network before fine-tuning are references that use no RANS.

The **XFOIL network** is an ensemble of five MLPs (5 hidden layers of 256) that maps shape, log Re and alpha to Cl, ln Cd and Cm. It trained on 7,924 airfoils, with 970 more for early stopping. The 100 RANS training airfoils and all test airfoils were left out.

**Transfer** starts 15 networks from those weights θ₀ and minimizes a smooth L1 error on the RANS points plus λ‖θ - θ₀‖², which holds the weights near the XFOIL solution where RANS says nothing. Each network stops early on a fifth of the training airfoils. The spread of the 15, plus a term fitted to their errors on those held-out airfoils, gives the uncertainty band.

**Test protocol.** Splits are by airfoil, so no test shape appears in training at any Re or alpha. Settings were tuned by cross-validation on the training airfoils and committed before the code would load the test set. The test ran once and nothing was retuned. Budgets run from 4 to 100 airfoils, each repeated with 10 seeds. Intervals are 95 %, from resampling test airfoils.

## 5. Results

Mean |ΔCd| on the random test airfoils with 100 training airfoils, in counts:

| | Attached | Near stall | Before stall (both) | Before stall, % |
|---|---|---|---|---|
| **Transfer** | **1.4** | **22.2** | **8.5** | **2.8** |
| NeuralFoil | 5.2 | 43.5 | 18.3 | 6.5 |
| Delta | 4.0 | 47.9 | 19.0 | 6.5 |
| Co-kriging | 4.9 | 53.4 | 21.5 | 7.3 |
| XFOIL | 6.3 | 57.8 | 23.4 | 8.6 |
| XFOIL network | 6.1 | 68.6 | 27.4 | 10.3 |
| RANS-only network | 7.5 | 71.3 | 29.3 | 8.2 |
| RANS-only Gaussian process | 8.5 | 118.7 | 46.2 | 13.9 |

Near stall means within 4 deg below the RANS Cl_max angle. XFOIL is scored on the 452 of 462 points where it converged. Transfer beats NeuralFoil by 9.8 counts before stall (95 % interval 4.5 to 15.1). Its Cl error before stall is 0.011 against 0.028, and its Cl_max error is 0.049 against 0.102.

**How much RANS is needed.** Transfer passes NeuralFoil clearly from 57 airfoils. From 7 to 29 airfoils the two cannot be separated, and at 4 airfoils NeuralFoil is better.

![Learning curves](figures/portfolio/learning_curve.png)

Transfer with 4 airfoils (25.3 counts) already has a lower mean error than the best RANS-only model with 100 (29.3). That is a data saving of more than 25 times, with a 95 % interval that starts at 11, but at that budget NeuralFoil is still the better choice and needs no RANS.

**An example polar.** This is the middle one of the 40 random test polars when ranked by drag error, so it shows typical behaviour. Before stall, fine-tuning lowers the mean drag error from 8.9 to 6.2 counts here. The bands open up near and past stall, where the model is least sure.

![Example polar](figures/portfolio/example_polar.png)

**Uncertainty.** The bands are wider than they need to be. Before stall the 95 % band holds 97 to 99 % of test points and the 50 % band holds 77 to 86 %. I left them alone, because recalibrating them fairly would need new test airfoils.

## 6. Does it change which airfoil you pick?

I compared every pair of unseen airfoils at similar Re (within 25 %) and checked whether each method puts them in the same drag order as RANS. Drag is the mean Cd at three lift coefficients.

| Pairs ranked wrongly, % (95 % interval) | XFOIL | NeuralFoil | Transfer |
|---|---|---|---|
| Cruise, Cl 0.4 to 0.8 (144 pairs) | 8.3 (1.8-17.3) | 8.3 (1.9-17.2) | **1.5** (0-5.2) |
| Higher lift, Cl 0.8 to 1.2 (95 pairs) | 13.7 (2.3-28.4) | 13.7 (2.4-30.2) | 7.4 (0-20.0) |

![Pairs ranked wrongly](figures/phase5/wrong_pairs.png)

At cruise lift the improvement is clear, but small in practice: the pairs XFOIL swaps are nearly tied, and a wrong choice costs about 1.5 counts on average. At higher lift the difference is not clear with 18 airfoils. For attached cruise design, XFOIL is nearly good enough for choosing between airfoils like these.

This test was designed after the main one and reuses its airfoils, so it is a second look at the same data.

## 7. Limits

- **RANS is the target, not experiment.** Accuracy here means agreement with one SU2 setup on one mesh level. Part of the gap for NeuralFoil and XFOIL is a systematic difference between solvers that transfer is trained to remove.
- **Near stall** the mean error is still 22 counts, and transfer overpredicts Cd there by 13 counts on average. I tested whether a slightly wrong stall angle explains it: lining up the predicted and RANS Cl peaks did not reduce the error. The test is coarse, with 1 to 2 deg between angles, so the cause is open. The training set has only about two near-stall points per airfoil.
- **No transition model.** Laminar-flow airfoils get no credit for low drag. This was a deliberate scope choice.
- **No optimized shapes.** The model has not been used to design an airfoil and check it in RANS, so I make no claim about optimization.
- **Small test set.** 20 random airfoils give wide intervals.
- **Outside the training range** accuracy drops. S809 is 21 % thick, and transfer's Cl is visibly low there, where XFOIL alone does better.
- **One RANS code.** A planned cross-check in OpenFOAM was not done.

## References

1. B. M. Kulfan, "Universal Parametric Geometry Representation Method," J. Aircraft 45(1), 2008. [10.2514/1.29958](https://doi.org/10.2514/1.29958)
2. M. Drela, "XFOIL: An Analysis and Design System for Low Reynolds Number Airfoils," in Low Reynolds Number Aerodynamics, Springer, 1989. [10.1007/978-3-642-84010-4_1](https://doi.org/10.1007/978-3-642-84010-4_1)
3. T. D. Economon et al., "SU2: An Open-Source Suite for Multiphysics Simulation and Design," AIAA J. 54(3), 2016. [10.2514/1.J053813](https://doi.org/10.2514/1.J053813)
4. P. R. Spalart and S. R. Allmaras, "A One-Equation Turbulence Model for Aerodynamic Flows," AIAA 92-0439, 1992. [10.2514/6.1992-439](https://doi.org/10.2514/6.1992-439)
5. NASA Turbulence Modeling Resource, [tmbwg.github.io/turbmodels](https://tmbwg.github.io/turbmodels/)
6. I. B. Celik et al., "Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD Applications," J. Fluids Eng. 130(7), 2008. [10.1115/1.2960953](https://doi.org/10.1115/1.2960953)
7. C. L. Ladson, "Effects of Independent Variation of Mach and Reynolds Numbers on the Low-Speed Aerodynamic Characteristics of the NACA 0012 Airfoil Section," NASA TM-4074, 1988. [NTRS 19880019495](https://ntrs.nasa.gov/citations/19880019495)
8. M. C. Kennedy and A. O'Hagan, "Predicting the Output from a Complex Computer Code When Fast Approximations Are Available," Biometrika 87, 1-13, 2000. [Abstract](https://tonyohagan.co.uk/academic/abs/techrep9.html)
9. P. Sharpe and R. J. Hansman, "NeuralFoil: An Airfoil Aerodynamics Analysis Tool Using Physics-Informed Machine Learning," 2025. [arXiv:2503.16323](https://arxiv.org/abs/2503.16323)

More detail: [XFOIL dataset](reviews/phase1.md), [RANS verification and validation](reviews/phase2.md), [model comparison](reviews/phase4.md), [ranking test](reviews/phase5.md).
