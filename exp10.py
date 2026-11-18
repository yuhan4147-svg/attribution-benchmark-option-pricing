"""Experiment 10: (A) query-level mechanism and (B) robustness and deployment of the query_ood diagnostic.
Same attribution definition throughout (Baseline Shapley), so the attribution functional never changes.
(A) For every one of the 32 hybrid query points of every explained point we record its distance to the training data
    and the model's absolute error there, |g(z_S) - f(z_S)|. Errors are then binned by distance (pooled deciles).
(B) query_ood is recomputed with k in {5, 10, 20, 50} nearest neighbours, three feature scalings (z-score, min-max,
    median/IQR), and two index sizes (5,000 and 20,000 training points); AUROC for the worst 10% is reported for each.
    A deployable rule: flag an explanation if query_ood exceeds q95, the 95th percentile of the distance of fresh
    in-distribution validation points to the training data (defined before any attribution is computed).
    Precision, recall and false-positive rate are reported for detecting the worst 10% of explanations.
Settings: Black-Scholes; copula DGP rho in {0.6, 0.9, 0.99} and the empirically calibrated manifolds (real5y, real1y);
MLP and GBT; calm and crisis references."""
import sys, time, csv, os
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from common import sample, bs_call, fit_mlp, baseline_shapley, SUBSETS
from exp34_lib import fit_gbt
import real_lib as R

SEEDS = range(int(sys.argv[1]), int(sys.argv[2]))
N_TRAIN, N_TEST, N_VAL = 40000, 2000, 2000
CONDS = [('copula', 0.6), ('copula', 0.9), ('copula', 0.99), ('real5y', None), ('real1y', None)]
SYN_B = {'calm': [130, 100, 1.0, 0.04, 0.15], 'crisis': [70, 100, 1.0, 0.04, 0.55]}
KS = [5, 10, 20, 50]

def scaler(kind, X):
    if kind == 'z': c, s = X.mean(0), X.std(0)
    elif kind == 'minmax': c, s = X.min(0), X.max(0) - X.min(0)
    else: c, s = np.median(X, 0), np.subtract(*np.percentile(X, [75, 25], 0))
    return lambda Z: (Z - c) / s

fa = open('results_exp10_bins.csv', 'a', newline=''); wa = csv.writer(fa)
fb = open('results_exp10_diag.csv', 'a', newline=''); wb = csv.writer(fb)
if os.path.getsize('results_exp10_bins.csv') == 0:
    wa.writerow(['cond', 'rho', 'seed', 'model', 'baseline', 'bin', 'dist_lo', 'dist_hi', 'mean_dist', 'mean_abs_err', 'n', 'spearman_dist_err'])
    wb.writerow(['cond', 'rho', 'seed', 'model', 'baseline', 'scaling', 'index_size', 'k', 'auroc', 'spearman',
                 'flag_rate', 'precision', 'recall', 'fpr'])
for seed in SEEDS:
    for cond, rho in CONDS:
        t0 = time.time(); rng = np.random.default_rng(10000 + 100 * seed + (int(rho * 100) if rho else len(cond)))
        if cond == 'copula':
            draw = lambda n: sample(n, rho, rng); B = SYN_B
        else:
            draw = lambda n: R.sample(n, cond, rng); B = R.baselines(cond)
        Xtr = draw(N_TRAIN); ytr = bs_call(Xtr); Xte = draw(N_TEST); Xval = draw(N_VAL)
        # distance engines: (scaling, index size) -> fitted NN with max k
        eng = {}
        for sc in ['z', 'minmax', 'iqr']:
            for ns in [5000, 20000]:
                if sc != 'z' and ns != 20000: continue
                tr = scaler(sc, Xtr); eng[(sc, ns)] = (tr, NearestNeighbors(n_neighbors=max(KS)).fit(tr(Xtr[:ns])))
        models = {'MLP': fit_mlp(Xtr, ytr, seed), 'GBT': fit_gbt(Xtr, ytr, seed)}
        for b, v in B.items():
            base = np.array([v]); Q = [np.where(np.array(m, bool), Xte, base) for m in SUBSETS]
            fQ = [bs_call(q) for q in Q]
            # distances of all query points and of validation points, for every engine and k
            D, DV = {}, {}
            for key, (tr, nn) in eng.items():
                dq = np.stack([nn.kneighbors(tr(q))[0] for q in Q])          # (32, N, kmax)
                dv = nn.kneighbors(tr(Xval))[0]
                for k in KS: D[key + (k,)] = dq[:, :, :k].mean(2); DV[key + (k,)] = dv[:, :k].mean(1)
            pt, _ = baseline_shapley(bs_call, Xte, base)
            for mname, g in models.items():
                gQ = [g(q) for q in Q]
                err_q = np.abs(np.stack(gQ) - np.stack(fQ))                   # (32, N)
                # (A) pooled distance deciles, reference engine z / 20000 / k=10
                d = D[('z', 20000, 10)].ravel(); e = err_q.ravel()
                edges = np.quantile(d, np.linspace(0, 1, 11)); idx = np.clip(np.searchsorted(edges, d, 'right') - 1, 0, 9)
                rs = spearmanr(d, e).statistic
                for j in range(10):
                    sel = idx == j
                    wa.writerow([cond, rho, seed, mname, b, j, edges[j], edges[j + 1], d[sel].mean(), e[sel].mean(), sel.sum(), rs])
                # (B) attribution error target
                phi = np.zeros((len(Xte), 5)); import math
                vals = dict(zip(SUBSETS, gQ))
                for i in range(5):
                    for m in SUBSETS:
                        if m[i]: continue
                        kk = sum(m); wgt = math.factorial(kk) * math.factorial(4 - kk) / math.factorial(5)
                        m2 = list(m); m2[i] = 1; phi[:, i] += wgt * (vals[tuple(m2)] - vals[m])
                err = np.abs(phi - pt).sum(1); worst = err >= np.percentile(err, 90)
                for key in D:
                    qood = D[key].mean(0); q95 = np.percentile(DV[key], 95); flag = qood > q95
                    tp = (flag & worst).sum(); prec = tp / flag.sum() if flag.sum() else np.nan
                    wb.writerow([cond, rho, seed, mname, b, key[0], key[1], key[2], roc_auc_score(worst, qood),
                                 spearmanr(qood, err).statistic, flag.mean(), prec, tp / worst.sum(),
                                 (flag & ~worst).sum() / (~worst).sum()])
        fa.flush(); fb.flush(); print(f'seed {seed} {cond} {rho} done in {time.time()-t0:.0f}s', flush=True)
