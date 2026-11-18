import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import t as _t
def ci(x):
    import numpy as _np; x=_np.asarray(x); return _t.ppf(.975,len(x)-1)*x.std(ddof=1)/_np.sqrt(len(x))

d=pd.read_csv('results_exp9.csv'); d['attr_rel']*=100
s=d.groupby(['cond','rep','model','baseline']).attr_rel.agg(['mean',ci]).reset_index()
reps=[('SK','(S, K)','#9aa5b1'),('SM','(S, K/S)','C0'),('SL','(S, ln K/S)','#1f3f73')]; models=['MLP','GBT','RF']
fig,ax=plt.subplots(1,4,figsize=(16,4.2),sharey=False)
for a,(c,b,t) in zip(ax,[('real5y','calm','Real 5y, calm'),('real5y','crisis','Real 5y, crisis'),('real1y','calm','Real 2023, calm'),('real1y','crisis','Real 2023, crisis')]):
    for k,(r,l,col) in enumerate(reps):
        y=s[(s.cond==c)&(s.baseline==b)&(s.rep==r)].set_index('model').loc[models]
        a.bar(np.arange(3)+(k-1)*0.27,y['mean'],0.27,yerr=y['ci'],capsize=2,color=col,label=l)
    a.set_xticks(range(3)); a.set_xticklabels(['Neural net','GBT','RF']); a.set_title(t); a.grid(axis='y',alpha=.3)
ax[0].set_ylabel('Relative attribution error (%)'); ax[0].legend(title='Input representation',fontsize=8)
plt.tight_layout(); plt.savefig('fig_exp9.png',dpi=160)
