import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import t as _t
def ci(x):
    import numpy as _np; x=_np.asarray(x); return _t.ppf(.975,len(x)-1)*x.std(ddof=1)/_np.sqrt(len(x))

d=pd.read_csv('results_exp7.csv')
s=d.groupby(['truth','cond','model','method','baseline']).agg(price_mae=('price_mae','mean'),query_mae=('query_mae','mean'),
  amp=('amplification','mean'),amp_ci=('amplification',ci),full_rank=('full_rank','mean'),top1=('top1','mean'),
  sign_flip=('sign_flip','mean'),auroc_point=('auroc_point_ood','mean'),auroc_query=('auroc_query_ood','mean')).reset_index()
s.to_csv('summary_exp7.csv',index=False); pd.set_option('display.width',250); print(s.round(3).to_string())
conds=['indep','real5y','real1y']; lab={'indep':'Independent','real5y':'Real 5y','real1y':'Real 2023'}
combos=[('MLP','BShap'),('GBT','BShap'),('RF','BShap'),('MLP','IG')]
fig,ax=plt.subplots(2,3,figsize=(15,8))
for r,t in enumerate(['BS','Heston']):
  for j,(metric,yl) in enumerate([('amp','Amplification (calm)'),('full_rank','Full-rank agreement (calm)')]):
    a=ax[r,j]; wd=0.2
    for k,(m,me) in enumerate(combos):
      x=s[(s.truth==t)&(s.model==m)&(s.method==me)&(s.baseline=='calm')].set_index('cond').loc[conds]
      a.bar(np.arange(3)+(k-1.5)*wd,x[metric],wd,yerr=x['amp_ci'] if metric=='amp' else None,capsize=2,label=f'{m}-{me}')
    a.set_xticks(range(3)); a.set_xticklabels([lab[c] for c in conds]); a.set_title(f'{t}: {yl}'); a.legend(fontsize=7)
  a=ax[r,2]
  for k,m in enumerate(['MLP','GBT','RF']):
    x=s[(s.truth==t)&(s.model==m)&(s.method=='BShap')&(s.baseline=='crisis')].set_index('cond').loc[conds]
    a.bar(np.arange(3)+(k-1)*0.27,x['amp'],0.27,yerr=x['amp_ci'],capsize=2,label=f'{m}-BShap')
  a.set_xticks(range(3)); a.set_xticklabels([lab[c] for c in conds]); a.set_title(f'{t}: Amplification (crisis)'); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig('fig_exp7.png',dpi=160)
