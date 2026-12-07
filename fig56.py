import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import t as _t
def ci(x):
    import numpy as _np; x=_np.asarray(x); return _t.ppf(.975,len(x)-1)*x.std(ddof=1)/_np.sqrt(len(x))

d5=pd.read_csv('results_exp5.csv'); d6=pd.read_csv('results_exp6.csv')
s5=d5.groupby(['model','method','baseline','rho']).agg(price_mae=('price_mae','mean'),query_mae=('query_mae','mean'),
  amp=('amplification','mean'),amp_ci=('amplification',ci),full_rank=('full_rank','mean'),top1=('top1','mean'),
  sign_flip=('sign_flip','mean'),p90=('rel_err_p90','mean')).reset_index()
s5.to_csv('summary_exp5.csv',index=False)
s6=d6.groupby(['model','baseline','indicator','rho']).agg(spearman=('spearman','mean'),auroc=('auroc_top10','mean'),auroc_sd=('auroc_top10','std')).reset_index()
s6.to_csv('summary_exp6.csv',index=False)
pd.set_option('display.width',200); print(s5.round(3).to_string()); print(s6.round(3).to_string())
fig,ax=plt.subplots(1,3,figsize=(14,4))
for (m,me),c in zip([('MLP','BShap'),('GBT','BShap'),('RF','BShap'),('MLP','IG')],['C0','C1','C2','C3']):
    x=s5[(s5.model==m)&(s5.method==me)&(s5.baseline=='calm')]
    ax[0].errorbar(x.rho,x.amp,yerr=x.amp_ci,marker='o',color=c,label=f'{m}-{me}',capsize=3)
    ax[1].plot(x.rho,x.full_rank,marker='o',color=c,label=f'{m}-{me}')
ax[0].set(xlabel='|ρ(S,σ)|',ylabel='Amplification (attr L1 / price MAE)',title='Heston: amplification (calm baseline)')
ax[1].set(xlabel='|ρ(S,σ)|',ylabel='Full-rank agreement',title='Heston: rank agreement (calm baseline)')
ax[0].legend(); ax[1].legend()
for ind,ls in zip(['point_ood','query_ood','ens_disagr'],['-','--',':']):
  for m,c in zip(['MLP','GBT'],['C0','C1']):
    x=s6[(s6.model==m)&(s6.baseline=='calm')&(s6.indicator==ind)]
    ax[2].plot(x.rho,x.auroc,marker='o',ls=ls,color=c,label=f'{m} {ind}')
ax[2].axhline(.5,color='grey',lw=.8); ax[2].set(xlabel='|ρ(S,σ)|',ylabel='AUROC (worst 10%)',title='Truth-free reliability indicators (calm)')
ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig('fig_exp56.png',dpi=160)
