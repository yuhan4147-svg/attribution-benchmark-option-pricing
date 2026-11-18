"""Summary table and core figure for experiments 1-2."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
df = pd.read_csv('results_exp12.csv')
from scipy.stats import t as _t
def ci(x):
    import numpy as _np; x=_np.asarray(x); return _t.ppf(.975,len(x)-1)*x.std(ddof=1)/_np.sqrt(len(x))

g = df.groupby(['baseline', 'rho'])
tab = g[['price_mae','query_mae','attr_l1','amplification','rel_err_p90','top1','full_rank','kendall','sign_flip']].mean().round(3)
tab['amp_ci'] = g['amplification'].apply(ci).round(2)
pd.set_option('display.width', 220); print(tab.to_string())
tab.to_csv('summary_exp12.csv')
print('\nseeds per cell:', g.size().unique())
print('corr(log query_mae/price_mae, log amplification)=',
      np.corrcoef(np.log(df.query_mae/df.price_mae), np.log(df.amplification))[0,1].round(3))

labels = {'center':'Centre point','calm':'Calm market (high S, low σ)','crisis':'Crisis (low S, high σ)','background':'Background data (20 pts)'}
xs = sorted(df.rho.unique()); pos = range(len(xs))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for b, lab in labels.items():
    d = df[df.baseline == b].groupby('rho')
    for a, col in zip(ax[1:], ['amplification', 'full_rank']):
        m = d[col].mean(); e = d[col].apply(ci)
        a.errorbar(pos, m.values, yerr=e.values, marker='o', capsize=3, label=lab)
d = df[df.baseline == 'center'].groupby('rho')
ax[0].errorbar(pos, d.price_mae.mean().values, yerr=d.price_mae.apply(ci).values, marker='o', capsize=3, color='k', label='Test set (on-distribution)')
for b, lab in labels.items():
    dd = df[df.baseline == b].groupby('rho')
    ax[0].plot(pos, dd.query_mae.mean().values, marker='s', ls='--', label=f'Query set: {lab}')
ax[0].set_yscale('log'); ax[0].set_ylabel('Pricing MAE'); ax[0].set_title('(a) Model error: test set vs. SHAP query set'); ax[0].legend(fontsize=7)
ax[1].set_yscale('log'); ax[1].axhline(1, color='grey', lw=.8, ls=':'); ax[1].set_ylabel('Attribution L1 error / pricing MAE')
ax[1].set_title('(b) Amplification of explanation error'); ax[1].legend(fontsize=8)
ax[2].set_ylabel('Share of points with fully correct feature ranking'); ax[2].set_title('(c) Ranking agreement with ground truth')
for a in ax:
    a.set_xticks(list(pos)); a.set_xticklabels([str(x) for x in xs]); a.set_xlabel('Dependence between S and σ  (|ρ|)'); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig('fig_exp12.png', dpi=160)
