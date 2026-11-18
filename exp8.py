"""Experiment 8: (i) where do the methods query the model?  (ii) does an on-manifold (conditional) Shapley value fix the error?
Black-Scholes, copula DGP of Exps 1-6, rho in {0, 0.9, 0.99}, MLP and GBT.
Methods (each compared with the SAME method applied to the true pricing function):
  BShap-calm    : Baseline Shapley, calm reference (as in Exps 1-6)
  IG-calm       : Integrated Gradients, calm reference, 32 steps (MLP only)
  Marginal SHAP : interventional SHAP, absent features drawn from their joint marginal (M draws)
  Cond. SHAP    : ORACLE conditional (observational) SHAP - absent features drawn from their TRUE conditional
                  distribution given the present ones (possible here because the copula is known). This is the most
                  favourable case for conditional SHAP; empirical estimators can only approximate it.
Marginal and conditional values use common random numbers for the model and the truth, so Monte Carlo noise cancels
in the error. Distances: mean distance (10-NN, standardised) of every point at which each method queries the model."""
import sys, time, csv, os, math
import numpy as np
from scipy.stats import norm
from sklearn.neighbors import NearestNeighbors
from common import sample, bs_call, fit_mlp, baseline_shapley, SUBSETS
from exp34_lib import integrated_gradients, metrics, fit_gbt, IG_STEPS

RHOS = [0.0, 0.9, 0.99]; SEEDS = range(int(sys.argv[1]), int(sys.argv[2]))
N_TRAIN, N_EXP, M = 40000, 500, 64
CALM = np.array([[130, 100, 1.0, 0.04, 0.15]])
W = {m: math.factorial(sum(m)) * math.factorial(4 - sum(m)) / math.factorial(5) for m in SUBSETS if sum(m) < 5}

def cond_draws(x, mask, rho, rng):
    """M draws of the full input vector with features in `mask` fixed at x and the others drawn from their
    conditional distribution under the copula DGP (conditional=True) - returns array (len(x), M, 5)."""
    n = len(x); Z = np.repeat(x[:, None, :], M, 1).copy()
    e = rng.standard_normal((n, M)); f = rng.standard_normal((n, M))
    if not mask[1]: Z[:, :, 1] = rng.uniform(60, 140, (n, M))
    if not mask[2]: Z[:, :, 2] = rng.uniform(0.05, 2, (n, M))
    if not mask[3]: Z[:, :, 3] = rng.uniform(0, 0.08, (n, M))
    zS = norm.ppf(np.clip((x[:, 0] - 60) / 80, 1e-9, 1 - 1e-9))[:, None]
    zV = norm.ppf(np.clip((x[:, 4] - 0.1) / 0.5, 1e-9, 1 - 1e-9))[:, None]   # v = Phi(-rho z + sqrt(1-rho^2) e)
    s = math.sqrt(1 - rho**2)
    if mask[0] and not mask[4]: Z[:, :, 4] = 0.1 + 0.5 * norm.cdf(-rho * zS + s * e)
    elif mask[4] and not mask[0]: Z[:, :, 0] = 60 + 80 * norm.cdf(-rho * zV + s * e)   # z | w ~ N(-rho w, 1-rho^2)
    elif not mask[0] and not mask[4]:
        Z[:, :, 0] = 60 + 80 * norm.cdf(e); Z[:, :, 4] = 0.1 + 0.5 * norm.cdf(-rho * e + s * f)
    return Z

def marg_draws(x, mask, rho, rng):
    """Interventional: absent features drawn from the joint marginal, ignoring the present ones."""
    n = len(x); B = sample(n * M, rho, rng).reshape(n, M, 5)
    return np.where(np.array(mask, bool), x[:, None, :], B)

def shapley_from_draws(fns, X, draws_fn, rho, rng, dist, n_dist=8):
    """Shapley values for every function in fns from one shared set of draws per coalition."""
    vals = {k: {} for k in fns}; dsum = 0.0
    for m in SUBSETS:
        Z = draws_fn(X, m, rho, rng); flat = Z.reshape(-1, 5)
        for k, f in fns.items(): vals[k][m] = f(flat).reshape(len(X), M).mean(1)
        dsum += dist(Z[:, :n_dist].reshape(-1, 5)).mean()
    out = {}
    for k in fns:
        phi = np.zeros((len(X), 5))
        for i in range(5):
            for m in SUBSETS:
                if m[i]: continue
                m2 = list(m); m2[i] = 1; phi[:, i] += W[m] * (vals[k][tuple(m2)] - vals[k][m])
        out[k] = phi
    return out, dsum / len(SUBSETS)

COLS = ['rho', 'seed', 'model', 'method', 'price_mae', 'query_mae', 'attr_l1', 'attr_true_l1', 'attr_rel',
        'amplification', 'rel_err_median', 'rel_err_p90', 'top1', 'full_rank', 'kendall', 'sign_flip', 'query_dist', 'test_dist']
new = not os.path.exists('results_exp8.csv')
fh = open('results_exp8.csv', 'a', newline=''); w = csv.DictWriter(fh, fieldnames=COLS)
if new: w.writeheader()
for seed in SEEDS:
    for rho in RHOS:
        t0 = time.time(); rng = np.random.default_rng(8000 + 100 * seed + int(rho * 100))
        Xtr = sample(N_TRAIN, rho, rng); ytr = bs_call(Xtr); Xte = sample(2000, rho, rng); X = Xte[:N_EXP]
        mu, sd = Xtr.mean(0), Xtr.std(0); nn = NearestNeighbors(n_neighbors=10).fit((Xtr[:20000] - mu) / sd)
        dist = lambda Z: nn.kneighbors((Z - mu) / sd)[0].mean(1)
        tdist = dist(X).mean()
        models = {'MLP': fit_mlp(Xtr, ytr, seed), 'GBT': fit_gbt(Xtr, ytr, seed)}
        fns = {'truth': bs_call, **models}
        rs = np.random.default_rng(seed)       # same draws for every function within a method
        cond, dc = shapley_from_draws(fns, X, cond_draws, rho, rs, dist)
        marg, dm = shapley_from_draws(fns, X, marg_draws, rho, rs, dist)
        bt, vt = baseline_shapley(bs_call, X, CALM)
        db = np.mean([dist(np.where(np.array(m, bool), X, CALM)).mean() for m in SUBSETS])
        P = [CALM + a * (X - CALM) for a in (np.arange(IG_STEPS) + 0.5) / IG_STEPS]
        di = np.mean([dist(p).mean() for p in P])
        igt = integrated_gradients(bs_call, X, CALM, truth_fn=bs_call)[0]
        for mname, g in models.items():
            pmae = np.abs(g(Xte) - bs_call(Xte)).mean()
            rows = [('BShap-calm', baseline_shapley(g, X, CALM)[0], bt, db,
                     np.mean([np.abs(g(np.where(np.array(m, bool), X, CALM)) - vt[m]).mean() for m in SUBSETS])),
                    ('Marginal SHAP', marg[mname], marg['truth'], dm, np.nan),
                    ('Cond. SHAP', cond[mname], cond['truth'], dc, np.nan)]
            if mname == 'MLP':
                ig, q = integrated_gradients(g, X, CALM, truth_fn=bs_call); rows.append(('IG-calm', ig, igt, di, q))
            for meth, pg, pt, qd, qm in rows:
                mt = metrics(pt, pg); tl1 = np.abs(pt).sum(1).mean()
                w.writerow(dict(rho=rho, seed=seed, model=mname, method=meth, price_mae=pmae, query_mae=qm, **mt,
                                attr_true_l1=tl1, attr_rel=mt['attr_l1'] / tl1, amplification=mt['attr_l1'] / pmae,
                                query_dist=qd, test_dist=tdist))
        fh.flush(); print(f'seed {seed} rho {rho} done in {time.time()-t0:.0f}s', flush=True)
