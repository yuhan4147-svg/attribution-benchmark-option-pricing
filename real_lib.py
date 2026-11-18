"""Shared real-manifold sampler and empirical references (from exp7.py)."""

import sys, time, csv, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from common import bs_call, fit_mlp, baseline_shapley, SUBSETS
from exp34_lib import integrated_gradients, metrics, fit_gbt, fit_rf
from heston import heston_call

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

