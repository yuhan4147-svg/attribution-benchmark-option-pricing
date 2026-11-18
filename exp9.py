"""Experiment 9: does the input representation change attribution reliability?
Real-manifold sampler of Exp 7a (conditions real5y and real1y), Black-Scholes truth.
Three representations of the same option:
  SK : (S, K,          T, r, sigma)   raw strike
  SM : (S, K/S,        T, r, sigma)   moneyness
  SL : (S, ln(K/S),    T, r, sigma)   log-moneyness
In each representation the model is trained on the transformed inputs, the truth is f(T^-1(z)), and the references
are mapped into the same coordinates (an at-the-money reference has K/S = 1, ln(K/S) = 0). Attributions are compared
only WITHIN a representation, because the attributed quantities differ across representations.
Reported: raw price MAE and attribution L1 error, relative attribution error (L1 error / L1 size of the true
attribution, independent of price MAE), amplification, rankings and the query_ood AUROC."""
import sys, time, csv, os
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from common import bs_call, fit_mlp, baseline_shapley, SUBSETS
from exp34_lib import integrated_gradients, metrics, fit_gbt, fit_rf
import real_lib as R

SEEDS = range(int(sys.argv[1]), int(sys.argv[2]))
N_TRAIN, N_TEST, N_IG = 40000, 2000, 500
REPS = {
    'SK': (lambda X: X, lambda Z: Z),
    'SM': (lambda X: np.c_[X[:, 0], X[:, 1] / X[:, 0], X[:, 2:]], lambda Z: np.c_[Z[:, 0], Z[:, 1] * Z[:, 0], Z[:, 2:]]),
    'SL': (lambda X: np.c_[X[:, 0], np.log(X[:, 1] / X[:, 0]), X[:, 2:]], lambda Z: np.c_[Z[:, 0], np.exp(Z[:, 1]) * Z[:, 0], Z[:, 2:]]),
}
COLS = ['cond', 'rep', 'seed', 'model', 'method', 'baseline', 'price_mae', 'query_mae', 'attr_l1', 'attr_true_l1', 'attr_rel',
        'amplification', 'rel_err_median', 'rel_err_p90', 'top1', 'full_rank', 'kendall', 'sign_flip',
        'auroc_point_ood', 'auroc_query_ood', 'query_dist']
new = not os.path.exists('results_exp9.csv')
fh = open('results_exp9.csv', 'a', newline=''); w = csv.DictWriter(fh, fieldnames=COLS)
if new: w.writeheader()
for seed in SEEDS:
    for cond in ['real5y', 'real1y']:
        rng = np.random.default_rng(9900 + 100 * seed + len(cond))
        Xtr = R.sample(N_TRAIN, cond, rng); ytr = bs_call(Xtr); Xte = R.sample(N_TEST, cond, rng); yte = bs_call(Xte)
        B = R.baselines(cond)
        for rep, (fwd, inv) in REPS.items():
            t0 = time.time(); f = lambda Z, inv=inv: bs_call(inv(Z))
            Ztr, Zte = fwd(Xtr), fwd(Xte); Bz = {b: fwd(np.array([v])) for b, v in B.items()}
            mu, sd = Ztr.mean(0), Ztr.std(0); nn = NearestNeighbors(n_neighbors=10).fit((Ztr[:20000] - mu) / sd)
            dist = lambda Z: nn.kneighbors((Z - mu) / sd)[0].mean(1)
            point_ood = dist(Zte)
            truth = {b: baseline_shapley(f, Zte, bz) for b, bz in Bz.items()}
            qood = {b: np.mean([dist(np.where(np.array(m, bool), Zte, bz)) for m in SUBSETS], 0) for b, bz in Bz.items()}
            for mname, fitter in [('MLP', fit_mlp), ('GBT', fit_gbt), ('RF', fit_rf)]:
                g = fitter(Ztr, ytr, seed); pmae = np.abs(g(Zte) - yte).mean()
                row = dict(cond=cond, rep=rep, seed=seed, model=mname, price_mae=pmae)
                for b, bz in Bz.items():
                    pt, vt = truth[b]; pg, vg = baseline_shapley(g, Zte, bz)
                    mt = metrics(pt, pg); q = np.mean([np.abs(vg[k] - vt[k]).mean() for k in SUBSETS])
                    err = np.abs(pg - pt).sum(1); worst = err >= np.percentile(err, 90); tl1 = np.abs(pt).sum(1).mean()
                    w.writerow({**row, 'method': 'BShap', 'baseline': b, 'query_mae': q, **mt, 'attr_true_l1': tl1,
                                'attr_rel': mt['attr_l1'] / tl1, 'amplification': mt['attr_l1'] / pmae,
                                'auroc_point_ood': roc_auc_score(worst, point_ood), 'auroc_query_ood': roc_auc_score(worst, qood[b]),
                                'query_dist': qood[b].mean()})
            fh.flush(); print(f'seed {seed} {cond} {rep} done in {time.time()-t0:.0f}s', flush=True)
