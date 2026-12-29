# airfoilnet

A neural network that predicts airfoil lift, drag and moment close to RANS, trained on cheap XFOIL runs plus RANS on only 100 airfoils.

**On 20 airfoils it never saw, its mean drag error before stall is 8.5 counts (2.8 %) against my own fully turbulent RANS. NeuralFoil is at 18.3 counts (6.5 %) and XFOIL at 23.4.** Models trained on the same RANS without XFOIL reached 29.3 at best.

![Drag error by method](docs/figures/method_comparison.png)

1 count = 1e-4 in Cd. The target is RANS, not experiment, and NeuralFoil and XFOIL were not built to match this RANS setup, which explains part of their gap.

**[Read the short report](docs/report.md)** for the method, mesh checks, results and limits.

## Try it

![The interactive demo](docs/figures/demo.png)

Drag an airfoil, enter a NACA 4-digit code or paste a .dat file, then set Re and alpha. The page shows Cl, Cd and Cm with 95 % bands, and the RANS points for the test airfoils. The model runs in the browser.

    git clone https://github.com/dohyuny7/airfoilnet && cd airfoilnet
    python3 -m http.server 8000 -d web     # then open http://localhost:8000

## How it works

1. **XFOIL, 10,000 airfoils.** 690,000 points over Re 1 to 6 million and alpha -4 to 18 deg. A network learns Cl, Cd and Cm from them.
2. **RANS, 124 airfoils.** 1,420 SU2 runs (Spalart-Allmaras, about 98,000 cells, about 1,120 core-hours), with 100 airfoils for training and 24 held out for testing.
3. **Fine-tuning.** The XFOIL network is retrained on the RANS points while being held close to its starting weights. An ensemble of 15 gives the uncertainty band.
4. **One locked test.** Settings were committed before the test airfoils could be loaded, and the test ran once.

## What the results show

**Few RANS airfoils go a long way, but not from the first one.** The fine-tuned model clearly beats NeuralFoil from 57 training airfoils. With only 4, NeuralFoil is better.

![Learning curves](docs/figures/learning_curve.png)

**A typical test case.** The middle one of 40 test polars when ranked by drag error:

![Example polar](docs/figures/example_polar.png)

**Choosing between airfoils.** At cruise lift the model puts 1.5 % of unseen airfoil pairs in the wrong drag order, against 8.3 % for XFOIL. The pairs XFOIL swaps are nearly tied, so little drag is at stake. At higher lift the difference was not clear.

## How far to trust it

- The RANS itself is 4.4 counts above its grid-extrapolated Cd for NACA 0012 at alpha 10, and 5.6 counts above wind-tunnel data on average up to alpha 10. The production mesh missed my 1-count target.
- Near stall the mean error is still 22 counts, against 1.4 in attached flow. I have not found the cause.
- The uncertainty bands are wider than needed: the 95 % band holds 97 to 99 % of test points before stall.
- Everything is fully turbulent, so laminar-flow airfoils get no credit for low drag.
- Newly optimized shapes have not been checked in RANS.

## Reproduce it

Python 3.12 or newer.

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -e '.[dev]'
    python scripts/portfolio_figures.py    # the three result figures, from data in the repo

| What | Where |
|---|---|
| RANS results, all 1,420 points | `data/hf_labels_L3.parquet` |
| Model weights: XFOIL network and fine-tuned model | `models/` |
| Error of every method and training budget | `results/model_errors.csv` |
| Geometry, XFOIL and SU2 pipelines, models | `airfoilnet/` |
| Full pipeline, one script per step | `scripts/` |

Rerunning the whole pipeline needs XFOIL, SU2 ([docs/setup.md](docs/setup.md)) and PyTorch (`pip install -e '.[mf]'`). In order: `build_lf_dataset.py`, `verify_naca0012.py`, `validate.py`, `make_hf_cases.py`, `run_hf.py`, `hf_labels.py`, `train_lf.py`, `tune.py`, `run_curves.py`, `mf_report.py`, `mf_figures.py`, `rank_airfoils.py`. Then `save_transfer.py` and `export_web.py` build the demo. Each script's docstring has its full command.

## License

[MIT](LICENSE) for the code, model weights and results. The reference data in `data/reference/` and the airfoil coordinates for SD7037 and S809 come from NASA, UIUC and NREL and are not covered by it. Sources: [data/reference/README.md](data/reference/README.md) and [docs/setup.md](docs/setup.md).
