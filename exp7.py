"""Experiment 7a: realistic feature manifold from real S&P 500 / VIX data (FRED, 2021-11 to 2026-11).
Each synthetic option uses a REAL trading day d: S = SPX_d, sigma = VIX_d / 100.
Strikes are listed around spot (K = S * exp(m)), so S and K are strongly dependent, as in real option panels.
Prices (and therefore the ground-truth attributions) still come from Black-Scholes or Heston.
Conditions
  real5y : all 1,254 trading days
  real1y : 2023 only (one-year training window; level correlation of SPX and VIX = -0.90)
  indep  : each feature drawn independently from the real5y marginals (same marginals, no dependence)
S and K are rescaled by 100 / median(SPX) so magnitudes match Exps 1-6 (prices are homogeneous in S, K).
r is drawn independently (no rate data used) - stated as a limitation."""
import sys, time, csv, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from common import bs_call, fit_mlp, baseline_shapley, SUBSETS
from exp34_lib import integrated_gradients, metrics, fit_gbt, fit_rf
from heston import heston_call

SEEDS = range(int(sys.argv[1]), int(sys.argv[2]))
TRUTHS = {'BS': bs_call, 'Heston': heston_call}
N_TRAIN, N_TEST, N_IG = 40000, 2000, 500

s = pd.read_csv('data/SP500.csv', parse_dates=[0]); v = pd.read_csv('data/VIXCLS.csv', parse_dates=[0])
D = s.merge(v, on='observation_date').dropna().reset_index(drop=True)
SCALE = 100 / D.SP500.median()
DAYS = {'real5y': D, 'real1y': D[D.observation_date.dt.year == 2023].reset_index(drop=True)}

def sample(n, cond, rng):
    days = DAYS['real5y' if cond == 'indep' else cond]
    i = rng.integers(0, len(days), n)
    S = days.SP500.values[i] * SCALE; sig = days.VIXCLS.values[i] / 100
    if cond == 'indep':                                  # break all dependence, keep marginals
        S = days.SP500.values[rng.integers(0, len(days), n)] * SCALE
        sig = days.VIXCLS.values[rng.integers(0, len(days), n)] / 100
    m = rng.uniform(-0.30, 0.15, n)                      # log-moneyness of listed strikes
    K = S * np.exp(m)
    if cond == 'indep':
        K = (D.SP500.values[rng.integers(0, len(D), n)] * SCALE) * np.exp(rng.uniform(-0.30, 0.15, n))
    T = rng.uniform(0.02, 1.0, n); r = rng.uniform(0.0, 0.06, n)
    return np.c_[S, K, T, r, sig]

def baselines(cond):
    days = DAYS['real5y' if cond == 'indep' else cond]
    lo = days[days.VIXCLS <= days.VIXCLS.quantile(0.1)]; hi = days[days.VIXCLS >= days.VIXCLS.quantile(0.9)]
    mk = lambda x: [x.SP500.median() * SCALE, x.SP500.median() * SCALE, 0.5, 0.03, x.VIXCLS.median() / 100]
    return {'calm': mk(lo), 'crisis': mk(hi)}

COLS = ['cond', 'truth', 'seed', 'model', 'method', 'baseline', 'price_mae', 'query_mae', 'attr_l1', 'amplification',
        'rel_err_median', 'rel_err_p90', 'top1', 'full_rank', 'kendall', 'sign_flip', 'auroc_point_ood', 'auroc_query_ood']
new = not os.path.exists('results_exp7.csv')
fh = open('results_exp7.csv', 'a', newline=''); w = csv.DictWriter(fh, fieldnames=COLS)
if new: w.writeheader()
for seed in SEEDS:
    for tname, truth_fn in TRUTHS.items():
        for cond in ['real5y', 'real1y', 'indep']:
            t0 = time.time(); rng = np.random.default_rng(7000 + 100 * seed + len(cond) + 10 * len(tname))
            Xtr = sample(N_TRAIN, cond, rng); ytr = truth_fn(Xtr); Xte = sample(N_TEST, cond, rng); yte = truth_fn(Xte)
            mu, sd = Xtr.mean(0), Xtr.std(0); nn = NearestNeighbors(n_neighbors=10).fit((Xtr[:20000] - mu) / sd)
            dist = lambda Z: nn.kneighbors((Z - mu) / sd)[0].mean(1)
            point_ood = dist(Xte)
            B = baselines(cond)
            truth = {b: baseline_shapley(truth_fn, Xte, np.array([vv])) for b, vv in B.items()}
            qood = {b: np.mean([dist(np.where(np.array(mm, bool), Xte, np.array([vv]))) for mm in SUBSETS], 0) for b, vv in B.items()}
            ig_truth = integrated_gradients(truth_fn, Xte[:N_IG], np.array([B['calm']]), truth_fn=truth_fn)[0]
            for mname, fitter in [('MLP', fit_mlp), ('GBT', fit_gbt), ('RF', fit_rf)]:
                g = fitter(Xtr, ytr, seed); pmae = np.abs(g(Xte) - yte).mean()
                row = dict(cond=cond, truth=tname, seed=seed, model=mname, price_mae=pmae)
                for b, vv in B.items():
                    pt, vt = truth[b]; pg, vg = baseline_shapley(g, Xte, np.array([vv]))
                    mt = metrics(pt, pg); q = np.mean([np.abs(vg[k] - vt[k]).mean() for k in SUBSETS])
                    err = np.abs(pg - pt).sum(1); worst = err >= np.percentile(err, 90)
                    w.writerow({**row, 'method': 'BShap', 'baseline': b, 'query_mae': q, **mt,
                                'amplification': mt['attr_l1'] / pmae,
                                'auroc_point_ood': roc_auc_score(worst, point_ood), 'auroc_query_ood': roc_auc_score(worst, qood[b])})
                if mname == 'MLP':
                    ig, q = integrated_gradients(g, Xte[:N_IG], np.array([B['calm']]), truth_fn=truth_fn)
                    mt = metrics(ig_truth, ig); pm = np.abs(g(Xte[:N_IG]) - yte[:N_IG]).mean()
                    w.writerow({**row, 'method': 'IG', 'baseline': 'calm', 'query_mae': q, **mt, 'amplification': mt['attr_l1'] / pm})
            fh.flush(); print(f'seed {seed} {tname} {cond} done in {time.time()-t0:.0f}s', flush=True)
