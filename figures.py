import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
r=Path('results')
d=pd.read_csv(r/'scores.csv')
a=d.groupby(['method','nfe']).mean()
a['sd']=d.groupby(['method','nfe']).mmd2.std()
a.to_csv(r/'summary.csv')
print((a[['mmd2','sd','ms','radius95']]*[1000,1000,1,1]).round(3))
print(np.quantile(np.linalg.norm(np.load(r/'ref.npy'),axis=1),.95))
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors=['#20579A','#BC4A23']
def get(m,k):return np.load(r/f'{m}_{k}.npy')
def save(name):
    plt.savefig(r/(name+'.png'),dpi=230,bbox_inches='tight')
    plt.close()
fig,ax=plt.subplots(2,4,figsize=(9,4.6),layout='constrained')
for i,m in enumerate(['DDIM','FM']):
    for j,k in enumerate([0,2,8,64]):
        p=ax[i,j]
        x=get(m,k)[-1] if k else np.load(r/'ref.npy')
        p.scatter(*x.T,s=2,c=colors[i] if k else '#445560',alpha=.55,lw=0)
        p.set(xlim=(-3,3),ylim=(-3,3),xticks=[],yticks=[],aspect=1)
        if not i:p.set_title(f'NFE = {k}' if k else '真实样本')
        if not j:p.set_ylabel(m,fontsize=12)
save('samples')
fig,ax=plt.subplots(1,3,figsize=(9,3),layout='constrained')
for p,m,c in zip(ax,['DDIM','FM','DDIM-Q'],colors+[colors[0]]):
    x=get(m,8)[:,:24]
    p.plot(x[:,:,0],x[:,:,1],color=c,alpha=.65,marker='.',ms=3,lw=1)
    p.scatter(*x[0].T,c='#222222',s=10,zorder=4)
    p.scatter(*x[-1].T,c='#119370',s=20,zorder=5)
    p.set(xlim=(-3,3),ylim=(-3,3),aspect=1,title=m,xticks=[-2,0,2],yticks=[-2,0,2])
    print(m,np.abs(x).max())
save('paths')
fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
for i,m in enumerate(['DDIM','FM','DDIM-Q','FM-Q']):
    b=a.loc[m]
    for j,y in enumerate(['mmd2','ms']):
        p=ax[j]
        if j and i>1:continue
        p.plot(b.index,b[y],color=colors[i%2],label=m,ls='--' if i>1 else '-',marker='o' if i<2 else 'x',ms=4)
        p.set(xscale='log',yscale='log',xlabel='NFE',ylabel=['多核 MMD²','耗时（毫秒 / 批）'][j])
        p.set_xticks(b.index,b.index)
        p.grid(alpha=.18)
        p.legend(frameon=False,fontsize=9)
save('curves')
