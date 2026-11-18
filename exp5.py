"""Experiment 5: robustness under Heston stochastic volatility (sigma0 = sqrt(v0) plays the role of sigma).
Same data design and metrics as experiments 1-4; fewer seeds because the ground truth is costlier."""
import sys, time, csv, os
import numpy as np
from common import sample, fit_mlp, baseline_shapley, SUBSETS
from heston import heston_call
from exp34_lib import metrics, fit_gbt, fit_rf, grad, integrated_gradients

RHOS = [0.0, 0.6, 0.9, 0.99]
SEEDS = range(int(sys.argv[1]), int(sys.argv[2]))
N_TRAIN, N_TEST, N_IG = 40000, 2000, 500
BASELINES = {'center': [100, 100, 1.0, 0.04, 0.35], 'calm': [130, 100, 1.0, 0.04, 0.15]}
COLS = ['rho','seed','model','method','baseline','price_mae','query_mae','attr_l1','amplification',
        'rel_err_median','rel_err_p90','top1','full_rank','kendall','sign_flip']
new = not os.path.exists('results_exp5.csv')
fh = open('results_exp5.csv', 'a', newline=''); w = csv.DictWriter(fh, fieldnames=COLS)
if new: w.writeheader()
for seed in SEEDS:
    for rho in RHOS:
        t0 = time.time(); rng = np.random.default_rng(5000 + 1000 * seed + int(rho * 100))
        Xtr = sample(N_TRAIN, rho, rng); ytr = heston_call(Xtr); Xte = sample(N_TEST, rho, rng); yte = heston_call(Xte)
        truth = {b: baseline_shapley(heston_call, Xte, np.array([v])) for b, v in BASELINES.items()}
        ig_truth = integrated_gradients(heston_call, Xte[:N_IG], np.array([BASELINES['calm']]), truth_fn=heston_call)[0]
        for mname, fitter in [('MLP', fit_mlp), ('GBT', fit_gbt), ('RF', fit_rf)]:
            g = fitter(Xtr, ytr, seed); pmae = np.abs(g(Xte) - yte).mean()
            row = dict(rho=rho, seed=seed, model=mname, price_mae=pmae)
            for b, v in BASELINES.items():
                pt, vt = truth[b]; pg, vg = baseline_shapley(g, Xte, np.array([v]))
                m = metrics(pt, pg); q = np.mean([np.abs(vg[k] - vt[k]).mean() for k in SUBSETS])
                w.writerow({**row, 'method': 'BShap', 'baseline': b, 'query_mae': q, **m, 'amplification': m['attr_l1'] / pmae})
            if mname == 'MLP':
                ig, q = integrated_gradients(g, Xte[:N_IG], np.array([BASELINES['calm']]), truth_fn=heston_call)
                m = metrics(ig_truth, ig); pm = np.abs(g(Xte[:N_IG]) - yte[:N_IG]).mean()
                w.writerow({**row, 'method': 'IG', 'baseline': 'calm', 'query_mae': q, **m, 'amplification': m['attr_l1'] / pm})
        fh.flush(); print(f'seed {seed} rho {rho} done in {time.time()-t0:.0f}s', flush=True)
