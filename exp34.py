"""Experiments 3-4.
Exp 3: model classes (MLP, gradient-boosted trees, random forest), exact Baseline Shapley.
Exp 4: attribution methods on the MLP: Baseline Shapley vs. Integrated Gradients, plus local sensitivities vs. Greeks.
Uses the same data and seeds as exp12.py. Results appended to results_exp34.csv and results_greeks.csv."""
import sys, time, csv, os
import numpy as np
from scipy.stats import kendalltau
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from common import *

RHOS = [0.0, 0.3, 0.6, 0.9, 0.99]
SEEDS = range(int(sys.argv[1]), int(sys.argv[2]))
N_TRAIN, N_TEST, N_BG, IG_STEPS = 40000, 2000, 20, 64
BASELINES = {'center': [100, 100, 1.0, 0.04, 0.35], 'calm': [130, 100, 1.0, 0.04, 0.15], 'crisis': [70, 100, 1.0, 0.04, 0.55]}
H = np.array([0.08, 0.08, 0.002, 0.0001, 0.0005])       # finite-difference steps per feature
COLS = ['rho','seed','model','method','baseline','price_mae','query_mae','attr_l1','amplification',
        'rel_err_median','rel_err_p90','top1','full_rank','kendall','sign_flip']

def grad(f, X):
    G = np.zeros_like(X)
    for i in range(5):
        A = X.copy(); B = X.copy(); A[:, i] += H[i]; B[:, i] -= H[i]
        G[:, i] = (f(A) - f(B)) / (2 * H[i])
    return G

def integrated_gradients(f, X, base):
    """Midpoint-rule IG along the straight path from the baseline to each point.
    Also returns the mean absolute model-vs-truth error along the path (the IG query set)."""
    phi = np.zeros_like(X); qerr = 0.0
    for a in (np.arange(IG_STEPS) + 0.5) / IG_STEPS:
        P = base + a * (X - base)
        phi += grad(f, P); qerr += np.abs(f(P) - bs_call(P)).mean()
    return phi / IG_STEPS * (X - base), qerr / IG_STEPS

def metrics(pt, pg):
    aerr = np.abs(pg - pt); big = np.abs(pt) > 0.5; rel = aerr[big] / np.abs(pt[big])
    kt = np.mean([kendalltau(np.abs(a), np.abs(b)).statistic for a, b in zip(pt[:500], pg[:500])])
    return dict(attr_l1=aerr.sum(1).mean(), rel_err_median=np.median(rel), rel_err_p90=np.percentile(rel, 90),
                top1=np.mean(np.argmax(np.abs(pt), 1) == np.argmax(np.abs(pg), 1)),
                full_rank=np.mean(np.all(np.argsort(-np.abs(pt), 1) == np.argsort(-np.abs(pg), 1), 1)),
                kendall=kt, sign_flip=((np.sign(pt) != np.sign(pg)) & big).sum() / big.sum())

def fit_gbt(X, y, seed):
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.08, max_leaf_nodes=63, random_state=seed).fit(X, y).predict
def fit_rf(X, y, seed):
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1).fit(X, y).predict

new = not os.path.exists('results_exp34.csv')
fh = open('results_exp34.csv', 'a', newline=''); w = csv.DictWriter(fh, fieldnames=COLS)
fg = open('results_greeks.csv', 'a', newline=''); wg = csv.writer(fg)
if new:
    w.writeheader(); wg.writerow(['rho','seed','price_nmae'] + ['nmae_d' + f for f in FEATURES])
for seed in SEEDS:
    for rho in RHOS:
        t0 = time.time(); rng = np.random.default_rng(1000 * seed + int(rho * 100))
        Xtr = sample(N_TRAIN, rho, rng); ytr = bs_call(Xtr); Xte = sample(N_TEST, rho, rng); yte = bs_call(Xte)
        bg = Xtr[rng.choice(N_TRAIN, N_BG, replace=False)]
        for mname, fitter in [('MLP', fit_mlp), ('GBT', fit_gbt), ('RF', fit_rf)]:
            g = fitter(Xtr, ytr, seed); pmae = np.abs(g(Xte) - yte).mean()
            row = dict(rho=rho, seed=seed, model=mname, price_mae=pmae)
            for bname, b in BASELINES.items():
                base = np.array([b])
                pt, vt = baseline_shapley(bs_call, Xte, base); pg, vg = baseline_shapley(g, Xte, base)
                m = metrics(pt, pg); q = np.mean([np.abs(vg[k] - vt[k]).mean() for k in SUBSETS])
                w.writerow({**row, 'method': 'BShap', 'baseline': bname, 'query_mae': q, **m, 'amplification': m['attr_l1'] / pmae})
                if mname == 'MLP':            # IG needs a differentiable model
                    it, _ = integrated_gradients(bs_call, Xte, base); ig, q = integrated_gradients(g, Xte, base)
                    m = metrics(it, ig)
                    w.writerow({**row, 'method': 'IG', 'baseline': bname, 'query_mae': q, **m, 'amplification': m['attr_l1'] / pmae})
            pts, pgs, qs = [], [], []
            for b in bg:
                pt, vt = baseline_shapley(bs_call, Xte, b[None]); pg, vg = baseline_shapley(g, Xte, b[None])
                pts.append(pt); pgs.append(pg); qs.append(np.mean([np.abs(vg[k] - vt[k]).mean() for k in SUBSETS]))
            m = metrics(np.mean(pts, 0), np.mean(pgs, 0))
            w.writerow({**row, 'method': 'BShap', 'baseline': 'background', 'query_mae': np.mean(qs), **m, 'amplification': m['attr_l1'] / pmae})
            if mname == 'MLP':                # local sensitivities vs. Greeks (normalised MAE)
                Gt, Gg = grad(bs_call, Xte), grad(g, Xte)
                wg.writerow([rho, seed, pmae / yte.mean()] + list(np.abs(Gg - Gt).mean(0) / np.abs(Gt).mean(0)))
        fh.flush(); fg.flush(); print(f'seed {seed} rho {rho} done in {time.time()-t0:.0f}s', flush=True)
