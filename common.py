"""Shared utilities: Black-Scholes ground truth, data generation, models, exact baseline Shapley."""
import itertools, math
import numpy as np
from scipy.stats import norm
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

FEATURES = ['S', 'K', 'T', 'r', 'sigma']

def bs_call(X):
    """Black-Scholes European call price. X columns: S, K, T, r, sigma."""
    S, K, T, r, s = X.T
    d1 = (np.log(S / K) + (r + 0.5 * s**2) * T) / (s * np.sqrt(T))
    d2 = d1 - s * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def sample(n, rho, rng):
    """S and sigma are linked by a Gaussian copula with correlation -rho (leverage effect).
    rho = 0 gives independent uniform inputs. Marginals are identical for every rho."""
    K = rng.uniform(60, 140, n); T = rng.uniform(0.05, 2, n); r = rng.uniform(0, 0.08, n)
    z = rng.standard_normal(n); e = rng.standard_normal(n)
    u = norm.cdf(z); v = norm.cdf(-rho * z + np.sqrt(1 - rho**2) * e)
    return np.c_[60 + 80 * u, K, T, r, 0.1 + 0.5 * v]

def fit_mlp(X, y, seed):
    sx = StandardScaler().fit(X); my, sy = y.mean(), y.std()
    m = MLPRegressor(hidden_layer_sizes=(64, 64, 64), activation='tanh', max_iter=300, tol=1e-7,
                     n_iter_no_change=20, learning_rate_init=2e-3, batch_size=512, random_state=seed)
    m.fit(sx.transform(X), (y - my) / sy)
    return lambda Z: m.predict(sx.transform(Z)) * sy + my

SUBSETS = list(itertools.product([0, 1], repeat=5))

def baseline_shapley(f, X, base):
    """Exact Baseline Shapley values (2^5 = 32 model evaluations per explained point).
    base: array of shape (1,5) or (n,5). Returns (phi, values_at_coalitions)."""
    vals = {m: f(np.where(np.array(m, bool), X, base)) for m in SUBSETS}
    phi = np.zeros((len(X), 5))
    for i in range(5):
        for m in SUBSETS:
            if m[i]:
                continue
            k = sum(m); w = math.factorial(k) * math.factorial(4 - k) / math.factorial(5)
            m2 = list(m); m2[i] = 1
            phi[:, i] += w * (vals[tuple(m2)] - vals[m])
    return phi, vals
