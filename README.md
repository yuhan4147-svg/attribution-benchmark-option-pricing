# When Accurate Prices Hide Unreliable Explanations

Code and results for the paper *When Accurate Prices Hide Unreliable Explanations: A Ground-Truth Benchmark of
Feature Attribution for Machine-Learning Option Pricing*.

Machine-learning models are trained on Black–Scholes and Heston prices. Their feature attributions (Baseline
Shapley, interventional, marginal and oracle conditional SHAP, Integrated Gradients) are compared with the
attributions that the same method assigns to the known pricing function. The repository reproduces all eleven
experiments, tables and figures.

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

No GPU is needed. Everything runs on a single CPU core.

## Quick start

```
python3 exp12.py 0 1      # Experiments 1-2, one seed (a few minutes)
python3 fig12.py          # summary table and figure for Experiments 1-2
```

Each experiment script takes a seed range `first last` (Python `range`, so `0 5` means seeds 0-4) and **appends** to
its `results_*.csv` file. Delete the file first to start fresh. `run_all.sh` reproduces everything in the paper
(about 8 hours).

Experiments 7, 9 and 10 need two FRED series in `data/` (see `data/README.md`).

## Files

| Paper | Script | Results | Figure script → figure |
| --- | --- | --- | --- |
| Experiments 1–2: dependence, reference choice (MLP, BS) | `exp12.py` | `results_exp12.csv` | `fig12.py` → `fig_exp12.png` (Figure 1) |
| Experiments 3–4: model class, IG, Greeks | `exp34.py` | `results_exp34.csv`, `results_greeks.csv` | `fig34.py` → `fig_exp34.png` (Figure 3) |
| Experiment 5: Heston ground truth | `exp5.py` | `results_exp5.csv` | `fig56.py` → `fig_exp56.png` (Figure 4) |
| Experiment 6: truth-free indicators | `exp6.py` | `results_exp6.csv` (+ `points_exp6.csv`, not tracked) | `fig56.py` |
| Experiment 7: empirically calibrated dependence | `exp7.py` | `results_exp7.csv` | `fig7.py` → `fig_exp7.png` (Figure 5) |
| Experiment 8: query locations, marginal and oracle conditional SHAP | `exp8.py` | `results_exp8.csv` | `fig8.py` → `fig_exp8.png` (Figure 2) |
| Experiment 9: input representation | `exp9.py` | `results_exp9.csv` | `fig9.py` → `fig_exp9.png` (Figure 6) |
| Experiment 10: query-level mechanism, query_ood sensitivity, warning rule | `exp10.py` | `results_exp10_bins.csv`, `results_exp10_diag.csv` | `fig10.py` → `fig_exp10.png` (Figure 7) |
| Experiment 11: network architecture | `exp11.py` | `results_exp11.csv` | — (table in the paper) |

Shared modules:

- `common.py`: Black–Scholes pricer, copula sampler, MLP, exact Baseline Shapley (32 coalitions)
- `exp34_lib.py`: Integrated Gradients, metrics, gradient-boosted trees and random forest
- `heston.py`: semi-closed-form Heston pricer ("little trap" characteristic function)
- `real_lib.py`: sampler and empirical references calibrated to the S&P 500 and VIX

`summary_*.csv` files are the aggregated tables written by the figure scripts. `summary_exp9_paired.csv` holds the
paired (S, K) versus (S, ln K/S) differences with 95% confidence intervals.

## Notes

- Error bars in all figures are 95% confidence intervals across seeds (t-distribution).
- Results were produced with Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.9, pandas 3.0 and matplotlib 3.11.
  Other versions may change the last digits of trained-model results.
- The "ground truth" is method-specific: each attribution method applied to the known pricing function. The
  benchmark measures functional attribution fidelity, not economic interpretation.

## Citation

If you use this code, please cite the paper (citation to be added on publication).

## License

MIT (see `LICENSE`).
