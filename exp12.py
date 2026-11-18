"""Experiments 1-2: explanation error vs. pricing error as the S-sigma dependence grows,
for several baseline choices. Results appended to results_exp12.csv."""
import sys, time, csv, os
import numpy as np
from scipy.stats import kendalltau
from common import *

RHOS = [0.0, 0.3, 0.6, 0.9, 0.99]
SEEDS = range(int(sys.argv[1]), int(sys.argv[2]))
N_TRAIN, N_TEST, N_BG = 40000, 2000, 20
BASELINES = {'center': [100, 100, 1.0, 0.04, 0.35],
             'calm':   [130, 100, 1.0, 0.04, 0.15],
             'crisis': [70, 100, 1.0, 0.04, 0.55]}
OUT = 'results_exp12.csv'
COLS = ['rho','seed','baseline','price_mae','price_rmse','query_mae','attr_l1','amplification',
        'rel_err_median','rel_err_p90','top1','full_rank','kendall','sign_flip']

def metrics(pt, pg, vt, vg):
    aerr = np.abs(pg - pt); big = np.abs(pt) > 0.5
    rel = aerr[big] / np.abs(pt[big])
    kt = np.mean([kendalltau(np.abs(a), np.abs(b)).statistic for a, b in zip(pt[:500], pg[:500])])
    q = np.mean([np.abs(vg[m] - vt[m]).mean() for m in SUBSETS])
    return dict(query_mae=q, attr_l1=aerr.sum(1).mean(), rel_err_median=np.median(rel),
                rel_err_p90=np.percentile(rel, 90),
                top1=np.mean(np.argmax(np.abs(pt), 1) == np.argmax(np.abs(pg), 1)),
                full_rank=np.mean(np.all(np.argsort(-np.abs(pt), 1) == np.argsort(-np.abs(pg), 1), 1)),
                kendall=kt, sign_flip=((np.sign(pt) != np.sign(pg)) & big).sum() / big.sum())

new = not os.path.exists(OUT)
with open(OUT, 'a', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=COLS)
    if new: w.writeheader()
    for seed in SEEDS:
        for rho in RHOS:
            t0 = time.time(); rng = np.random.default_rng(1000 * seed + int(rho * 100))
            Xtr = sample(N_TRAIN, rho, rng); g = fit_mlp(Xtr, bs_call(Xtr), seed)
            Xte = sample(N_TEST, rho, rng); perr = np.abs(g(Xte) - bs_call(Xte))
            common_ = dict(rho=rho, seed=seed, price_mae=perr.mean(), price_rmse=np.sqrt((perr**2).mean()))
            for name, b in BASELINES.items():
                base = np.array([b])
                pt, vt = baseline_shapley(bs_call, Xte, base); pg, vg = baseline_shapley(g, Xte, base)
                m = metrics(pt, pg, vt, vg)
                w.writerow({**common_, 'baseline': name, **m, 'amplification': m['attr_l1'] / perr.mean()})
            # background-data baseline: average over N_BG training points (interventional SHAP)
            bg = Xtr[rng.choice(N_TRAIN, N_BG, replace=False)]
            pts, pgs, q = [], [], []
            for b in bg:
                pt, vt = baseline_shapley(bs_call, Xte, b[None]); pg, vg = baseline_shapley(g, Xte, b[None])
                pts.append(pt); pgs.append(pg); q.append(np.mean([np.abs(vg[k] - vt[k]).mean() for k in SUBSETS]))
            pt, pg = np.mean(pts, 0), np.mean(pgs, 0)
            m = metrics(pt, pg, vt, vg); m['query_mae'] = np.mean(q)
            w.writerow({**common_, 'baseline': 'background', **m, 'amplification': m['attr_l1'] / perr.mean()})
            fh.flush(); print(f'seed {seed} rho {rho} done in {time.time()-t0:.0f}s', flush=True)
