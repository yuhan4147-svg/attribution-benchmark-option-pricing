"""Experiment 11: robustness to the neural-network architecture.
Black-Scholes, copula DGP rho in {0, 0.9, 0.99}; MLPs with 2x64, 3x64 (the default used elsewhere) and 3x128 tanh units,
otherwise identical training; Baseline Shapley (calm, crisis) and Integrated Gradients (calm)."""
import sys, time, csv, os
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from common import sample, bs_call, baseline_shapley, SUBSETS
from exp34_lib import integrated_gradients, metrics

SEEDS = range(int(sys.argv[1]), int(sys.argv[2]))
N_TRAIN, N_TEST, N_IG = 40000, 2000, 500
ARCHS = {'2x64': (64, 64), '3x64': (64, 64, 64), '3x128': (128, 128, 128)}
B = {'calm': [130, 100, 1.0, 0.04, 0.15], 'crisis': [70, 100, 1.0, 0.04, 0.55]}

def fit(X, y, seed, h):
    sx = StandardScaler().fit(X); my, sy = y.mean(), y.std()
    m = MLPRegressor(hidden_layer_sizes=h, activation='tanh', max_iter=300, tol=1e-7, n_iter_no_change=20,
                     learning_rate_init=2e-3, batch_size=512, random_state=seed).fit(sx.transform(X), (y - my) / sy)
    return lambda Z: m.predict(sx.transform(Z)) * sy + my

COLS = ['rho', 'seed', 'arch', 'method', 'baseline', 'price_mae', 'query_mae', 'attr_l1', 'attr_true_l1', 'attr_rel',
        'amplification', 'rel_err_median', 'rel_err_p90', 'top1', 'full_rank', 'kendall', 'sign_flip']
new = not os.path.exists('results_exp11.csv')
fh = open('results_exp11.csv', 'a', newline=''); w = csv.DictWriter(fh, fieldnames=COLS)
if new: w.writeheader()
for seed in SEEDS:
    for rho in [0.0, 0.9, 0.99]:
        t0 = time.time(); rng = np.random.default_rng(11000 + 100 * seed + int(rho * 100))
        Xtr = sample(N_TRAIN, rho, rng); ytr = bs_call(Xtr); Xte = sample(N_TEST, rho, rng); yte = bs_call(Xte)
        truth = {b: baseline_shapley(bs_call, Xte, np.array([v])) for b, v in B.items()}
        igt = integrated_gradients(bs_call, Xte[:N_IG], np.array([B['calm']]))[0]
        for an, h in ARCHS.items():
            g = fit(Xtr, ytr, seed, h); pmae = np.abs(g(Xte) - yte).mean()
            for b, v in B.items():
                pt, vt = truth[b]; pg, vg = baseline_shapley(g, Xte, np.array([v])); mt = metrics(pt, pg)
                q = np.mean([np.abs(vg[k] - vt[k]).mean() for k in SUBSETS]); tl = np.abs(pt).sum(1).mean()
                w.writerow(dict(rho=rho, seed=seed, arch=an, method='BShap', baseline=b, price_mae=pmae, query_mae=q, **mt,
                                attr_true_l1=tl, attr_rel=mt['attr_l1'] / tl, amplification=mt['attr_l1'] / pmae))
            ig, q = integrated_gradients(g, Xte[:N_IG], np.array([B['calm']])); mt = metrics(igt, ig)
            pm = np.abs(g(Xte[:N_IG]) - yte[:N_IG]).mean(); tl = np.abs(igt).sum(1).mean()
            w.writerow(dict(rho=rho, seed=seed, arch=an, method='IG', baseline='calm', price_mae=pmae, query_mae=q, **mt,
                            attr_true_l1=tl, attr_rel=mt['attr_l1'] / tl, amplification=mt['attr_l1'] / pm))
        fh.flush(); print(f'seed {seed} rho {rho} done in {time.time()-t0:.0f}s', flush=True)
