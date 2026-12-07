import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
s=pd.read_csv('summary_exp8.csv'); R=[0,0.9,0.99]; x=np.arange(3)
meths=[('BShap-calm','Baseline Shapley (calm)','C0','-'),('Marginal SHAP','Marginal (interventional) SHAP','C1','-'),
       ('Cond. SHAP','Conditional SHAP (oracle)','C2','-'),('IG-calm','Integrated Gradients (calm)','C3','--')]
fig,ax=plt.subplots(1,3,figsize=(15,4.2))
m=s[s.model=='MLP']
for k,l,c,ls in meths:
    y=m[m.method==k].set_index('rho').loc[R]; ax[0].plot(x,y.qdist,marker='o',color=c,ls=ls,label=l)
ax[0].plot(x,m[m.method=='BShap-calm'].set_index('rho').loc[R].tdist,color='k',ls=':',marker='s',label='Explained (test) points')
ax[0].set(title='(a) Where each method queries the model',ylabel='Mean 10-NN distance to training data',xlabel='|ρ(S,σ)|')
for j,mod in enumerate(['MLP','GBT']):
    a=ax[j+1]; m=s[s.model==mod]
    for k,l,c,ls in meths:
        y=m[m.method==k]
        if len(y)==0: continue
        y=y.set_index('rho').loc[R]; a.errorbar(x,y.amp,yerr=y.amp_ci,marker='o',color=c,ls=ls,capsize=3,label=l)
    a.set(title=f'({"bc"[j]}) Amplification, {"neural network" if mod=="MLP" else "gradient-boosted trees"}',ylabel='Attribution L1 error / pricing MAE',xlabel='|ρ(S,σ)|')
for a in ax: a.set_xticks(x); a.set_xticklabels(['0','0.9','0.99']); a.grid(alpha=.3)
ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig('fig_exp8.png',dpi=160)
