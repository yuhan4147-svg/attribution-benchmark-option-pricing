"""Experiment 6: can explanation error be flagged WITHOUT a ground truth?
For every explained point we compute three truth-free indicators and test how well they rank
the true per-point attribution error (Spearman) and detect the worst 10% (AUROC).
  point_ood  : distance of the explained point itself to its 10 nearest training points (naive check)
  query_ood  : mean distance of the 32 Shapley query points to their 10 nearest training points
  ens_disagr : spread of attributions across 5 independently trained models
Black-Scholes data, calm and crisis baselines."""
import sys, time, csv, os
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from common import sample, bs_call, fit_mlp, baseline_shapley, SUBSETS
from exp34_lib import fit_gbt

RHOS = [0.6, 0.9, 0.99]; SEEDS = range(int(sys.argv[1]), int(sys.argv[2]))
N_TRAIN, N_TEST, N_ENS = 40000, 2000, 5
BASELINES = {'calm': [130, 100, 1.0, 0.04, 0.15], 'crisis': [70, 100, 1.0, 0.04, 0.55]}
new = not os.path.exists('results_exp6.csv')
fh = open('results_exp6.csv', 'a', newline=''); w = csv.writer(fh)
if new: w.writerow(['rho','seed','model','baseline','indicator','spearman','auroc_top10'])
fp = open('points_exp6.csv', 'a', newline=''); wp = csv.writer(fp)
if new: wp.writerow(['rho','seed','model','baseline','attr_err','point_ood','query_ood','ens_disagr'])
for seed in SEEDS:
    for rho in RHOS:
        t0 = time.time(); rng = np.random.default_rng(9000 + 1000 * seed + int(rho * 100))
        Xtr = sample(N_TRAIN, rho, rng); ytr = bs_call(Xtr); Xte = sample(N_TEST, rho, rng)
        mu, sd = Xtr.mean(0), Xtr.std(0); nn = NearestNeighbors(n_neighbors=10).fit((Xtr[:20000] - mu) / sd)
        dist = lambda Z: nn.kneighbors((Z - mu) / sd)[0].mean(1)
        point_ood = dist(Xte)
        for mname, fitter in [('MLP', fit_mlp), ('GBT', fit_gbt)]:
            models = []
            for k in range(N_ENS):                      # bootstrap resample + different seed
                idx = rng.integers(0, N_TRAIN, N_TRAIN); models.append(fitter(Xtr[idx], ytr[idx], 100 * seed + k))
            for b, v in BASELINES.items():
                base = np.array([v])
                query_ood = np.mean([dist(np.where(np.array(m, bool), Xte, base)) for m in SUBSETS], 0)
                pt, _ = baseline_shapley(bs_call, Xte, base)
                phis = np.array([baseline_shapley(g, Xte, base)[0] for g in models])
                err = np.abs(phis[0] - pt).sum(1)       # error of the first model is the target
                ens = phis.std(0).sum(1)
                worst = err >= np.percentile(err, 90)
                for name, ind in [('point_ood', point_ood), ('query_ood', query_ood), ('ens_disagr', ens)]:
                    w.writerow([rho, seed, mname, b, name, spearmanr(ind, err).statistic, roc_auc_score(worst, ind)])
                for row in zip(err, point_ood, query_ood, ens):
                    wp.writerow([rho, seed, mname, b, *np.round(row, 5)])
        fh.flush(); fp.flush(); print(f'seed {seed} rho {rho} done in {time.time()-t0:.0f}s', flush=True)
