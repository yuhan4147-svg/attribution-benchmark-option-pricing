"""Semi-closed-form Heston (1993) European call, 'little trap' characteristic function (Albrecher et al. 2007).
Inputs follow the same column order as Black-Scholes: S, K, T, r, sigma0 (= sqrt(v0)).
Fixed dynamics: kappa=2, theta=0.09 (long-run vol 30%), xi=0.4, rho=-0.7."""
import numpy as np
KAPPA, THETA, XI, RHO_H = 2.0, 0.09, 0.4, -0.7
_x, _w = np.polynomial.legendre.leggauss(1024)
U_MAX = 300.0
U = (_x + 1) / 2 * U_MAX + 1e-8; W = _w / 2 * U_MAX

def _cf(u, S, T, r, v0):
    """Risk-neutral characteristic function of ln S_T; u complex (m,), others (n,1)."""
    iu = 1j * u
    b = KAPPA - RHO_H * XI * iu
    d = np.sqrt(b**2 + XI**2 * (iu + u**2))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = KAPPA * THETA / XI**2 * ((b - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / XI**2 * (1 - e) / (1 - g * e)
    return np.exp(iu * (np.log(S) + r * T) + C + D * v0)

def heston_call(X, chunk=4000):
    out = np.empty(len(X))
    for a in range(0, len(X), chunk):
        S, K, T, r, s0 = [c[:, None] for c in X[a:a + chunk].T]
        v0 = s0**2; lk = np.log(K)
        f2 = _cf(U, S, T, r, v0); f1 = _cf(U - 1j, S, T, r, v0) / (S * np.exp(r * T))
        ph = np.exp(-1j * U * lk) / (1j * U)
        P1 = 0.5 + (np.real(ph * f1) @ W) / np.pi
        P2 = 0.5 + (np.real(ph * f2) @ W) / np.pi
        c = S[:, 0] * P1 - K[:, 0] * np.exp(-r[:, 0] * T[:, 0]) * P2
        lb = np.maximum(S[:, 0] - K[:, 0] * np.exp(-r[:, 0] * T[:, 0]), 0)     # no-arbitrage bounds
        out[a:a + chunk] = np.clip(c, lb, S[:, 0])
    return out
