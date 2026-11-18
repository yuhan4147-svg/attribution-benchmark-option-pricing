import numpy as np
from scipy.stats import kendalltau
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from common import bs_call
H = np.array([0.08, 0.08, 0.002, 0.0001, 0.0005]); IG_STEPS = 32
def grad(f, X):
    G = np.zeros_like(X)
    for i in range(5):
        A = X.copy(); B = X.copy(); A[:, i] += H[i]; B[:, i] -= H[i]
        G[:, i] = (f(A) - f(B)) / (2 * H[i])
    return G
def integrated_gradients(f, X, base, truth_fn=bs_call):
    phi = np.zeros_like(X); qerr = 0.0
    for a in (np.arange(IG_STEPS) + 0.5) / IG_STEPS:
        P = base + a * (X - base); phi += grad(f, P); qerr += np.abs(f(P) - truth_fn(P)).mean()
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
