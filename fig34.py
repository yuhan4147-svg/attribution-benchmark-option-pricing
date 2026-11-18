"""Figure for experiments 3-4: model classes and attribution methods."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv('results_exp34.csv')
from scipy.stats import t as _t
def ci(x):
    import numpy as _np; x=_np.asarray(x); return _t.ppf(.975,len(x)-1)*x.std(ddof=1)/_np.sqrt(len(x))

xs = sorted(d.rho.unique()); pos = list(range(len(xs)))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
sel = d[(d.method == 'BShap') & (d.baseline == 'calm')]
for mdl, lab in [('MLP', 'Neural network'), ('GBT', 'Gradient-boosted trees'), ('RF', 'Random forest')]:
    s = sel[sel.model == mdl].groupby('rho')
    for a, col in zip(ax[:2], ['amplification', 'full_rank']):
        a.errorbar(pos, s[col].mean().values, yerr=s[col].apply(ci).values, marker='o', capsize=3, label=lab)
ax[0].set_yscale('log'); ax[0].set_ylabel('Attribution L1 error / pricing MAE'); ax[0].set_title('(a) Amplification by model class')
ax[1].set_ylabel('Share with fully correct ranking'); ax[1].set_title('(b) Ranking agreement by model class')
mlp = d[d.model == 'MLP']
for meth, b, lab, ls in [('BShap', 'calm', 'Baseline Shapley, calm baseline', '-'), ('IG', 'calm', 'Integrated Gradients, calm baseline', '--'),
                         ('BShap', 'crisis', 'Baseline Shapley, crisis baseline', '-'), ('IG', 'crisis', 'Integrated Gradients, crisis baseline', '--')]:
    s = mlp[(mlp.method == meth) & (mlp.baseline == b)].groupby('rho')
    ax[2].errorbar(pos, s.amplification.mean().values, yerr=s.amplification.apply(ci).values, marker='o', ls=ls, capsize=3, label=lab)
ax[2].set_yscale('log'); ax[2].set_ylabel('Attribution L1 error / pricing MAE'); ax[2].set_title('(c) Attribution method (neural network)')
for a in ax:
    a.set_xticks(pos); a.set_xticklabels([str(x) for x in xs]); a.set_xlabel('Dependence between S and σ  (|ρ|)'); a.grid(alpha=.3); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig('fig_exp34.png', dpi=160)
t = d.groupby(['model', 'method', 'baseline', 'rho'])[['price_mae','query_mae','amplification','rel_err_p90','top1','full_rank','kendall','sign_flip']].mean().round(3)
t.to_csv('summary_exp34.csv')
