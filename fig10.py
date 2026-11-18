import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import t as _t
def ci(x):
    x = np.asarray(x); return _t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
A = pd.read_csv('results_exp10_bins.csv'); D = pd.read_csv('results_exp10_diag.csv')
A['label'] = np.where(A.cond == 'copula', 'ρ=' + A.rho.astype(str), A.cond.map({'real5y': 'Real 5y', 'real1y': 'Real 2023'}))
D['label'] = np.where(D.cond == 'copula', 'ρ=' + D.rho.astype(str), D.cond.map({'real5y': 'Real 5y', 'real1y': 'Real 2023'}))
ORDER = ['ρ=0.6', 'ρ=0.9', 'ρ=0.99', 'Real 5y', 'Real 2023']
# (A) bins
sb = A.groupby(['label', 'model', 'baseline', 'bin']).agg(mean_dist=('mean_dist', 'mean'), err=('mean_abs_err', 'mean'), err_ci=('mean_abs_err', ci)).reset_index()
sb.to_csv('summary_exp10_bins.csv', index=False)
rat = A.pivot_table(index=['label', 'model', 'baseline', 'seed'], columns='bin', values='mean_abs_err')
rat = (rat[9] / rat[0]).groupby(['label', 'model', 'baseline']).agg(['mean', ci]).reset_index()
sp = A.drop_duplicates(['label', 'model', 'baseline', 'seed']).groupby(['label', 'model', 'baseline']).spearman_dist_err.mean().reset_index()
rat = rat.merge(sp); rat.to_csv('summary_exp10_ratio.csv', index=False)
# (B) diagnostics
ref = D[(D.scaling == 'z') & (D.index_size == 20000) & (D.k == 10)]
sr = ref.groupby(['label', 'model', 'baseline']).agg(auroc=('auroc', 'mean'), spearman=('spearman', 'mean'), flag_rate=('flag_rate', 'mean'),
                                                       precision=('precision', 'mean'), recall=('recall', 'mean'), fpr=('fpr', 'mean')).reset_index()
sr.to_csv('summary_exp10_threshold.csv', index=False)
D['variant'] = D.scaling + '/' + D.index_size.astype(str) + '/k' + D.k.astype(str)
sv = D.groupby(['label', 'model', 'baseline', 'variant']).auroc.mean().reset_index()
sens = sv.groupby(['label', 'model', 'baseline']).auroc.agg(['min', 'max']).reset_index(); sens.to_csv('summary_exp10_sensitivity.csv', index=False)
pd.set_option('display.width', 250)
print(rat.round(2).to_string()); print(sr.round(3).to_string()); print(sens.round(3).to_string())
# figure
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for (lab, mod), c, ls in zip([('ρ=0.99', 'MLP'), ('ρ=0.99', 'GBT'), ('Real 5y', 'MLP'), ('Real 5y', 'GBT')], ['C0', 'C1', 'C0', 'C1'], ['-', '-', '--', '--']):
    y = sb[(sb.label == lab) & (sb.model == mod) & (sb.baseline == 'crisis')]
    ax[0].errorbar(y.bin + 1, y.err, yerr=y.err_ci, color=c, ls=ls, marker='o', capsize=2, label=f'{mod}, {lab}')
ax[0].set(yscale='log', xlabel='Distance decile of the query point (1 = closest)', ylabel='Mean |g(z) − f(z)| at the query point',
          title='(a) Model error rises with query distance\n(Baseline Shapley, crisis reference)'); ax[0].legend(fontsize=8)
for mod, c in [('MLP', 'C0'), ('GBT', 'C1')]:
    for k, mk in zip([5, 10, 20, 50], ['o', 's', '^', 'D']):
        y = D[(D.model == mod) & (D.scaling == 'z') & (D.index_size == 20000) & (D.k == k)].groupby('label').auroc.mean().reindex(ORDER)
        ax[1].plot(range(5), y.values, color=c, marker=mk, alpha=.85, label=f'{mod}, k={k}')
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(ORDER); ax[1].axhline(.5, color='grey', lw=.8)
ax[1].set(ylabel='AUROC (worst 10%)', title='(b) query_ood is stable across k\n(z-score scaling, 20,000-point index)'); ax[1].legend(fontsize=6, ncol=2)
w = 0.2
for j, (mod, met, c, h) in enumerate([('MLP', 'precision', 'C0', ''), ('MLP', 'recall', 'C0', '//'), ('GBT', 'precision', 'C1', ''), ('GBT', 'recall', 'C1', '//')]):
    y = sr[sr.model == mod].groupby('label')[met].mean().reindex(ORDER)
    ax[2].bar(np.arange(5) + (j - 1.5) * w, y.values, w, color=c, hatch=h, edgecolor='white', label=f'{mod} {met}')
ax[2].set_xticks(range(5)); ax[2].set_xticklabels(ORDER)
ax[2].set(ylabel='Share', title='(c) Warning rule: query_ood > q95 of validation distances\n(worst 10% of attributions; calm and crisis averaged)'); ax[2].legend(fontsize=7)
for a in ax: a.grid(alpha=.3)
plt.tight_layout(); plt.savefig('fig_exp10.png', dpi=160)
