import pandas as pd,numpy as np
from pathlib import Path
keys=['read','model','param','damping']
measures=['lag','err','false','wrong','missed']
dev=pd.read_csv('A_Dev.csv').groupby(keys)[measures].mean().reset_index()
locks=[]
for r,d in dev.groupby('read'):
    lim=d[d.damping.isin([0,.85])].groupby('model').err.min().max()
    for relax in [1.05,1.20]:
        for m in ['BA','FNA','EMA','SNA','IIR2','IIR2+']:
            t=d[d.model==m.rstrip('+')]
            if m=='IIR2':t=t[t.damping==.85]
            w=t[t.err<=lim*relax].sort_values(['lag','err','false']).iloc[0].to_dict()
            locks.append(dict(**w,choice=m,budget=lim*relax,factor=relax))
locks=pd.DataFrame(locks)
p=Path('A_locks.csv')
if p.exists():pd.testing.assert_frame_equal(locks,pd.read_csv(p))
else:locks.to_csv(p,index=False)
if not Path('A_Test.csv').exists():print(locks.round(4));quit()
test=pd.read_csv('A_Test.csv')
allparams=test.groupby(keys)[measures].mean().reset_index()
allparams.to_csv('A_front.csv',index=False)
t=test.merge(locks.drop(columns=measures),on=keys)
t.to_csv('A_paired.csv',index=False)
for name,cols in [('summary',[]),('by_input',['speed','regime'])]:
    a=t.groupby(keys+['choice','factor','budget']+cols)[measures].mean().reset_index()
    a['within']=a.err<=a.budget
    a.to_csv('A_'+name+'.csv',index=False)
    if name=='summary':print(a[a.factor==1.05].sort_values(['read','lag']).round(4).to_string(index=False))
rng=np.random.default_rng(1228)
rows=[]
for (r,x),d in t.groupby(['read','factor']):
 for val in measures:
    s=d.groupby(['seed','choice'])[val].mean().unstack()
    for c in s.drop(columns='BA'):
        v=s[c]-s.BA
        rows.append([r,x,c,val,v.mean(),*np.quantile(rng.choice(v,(20000,len(v))).mean(1),[.025,.975])])
pd.DataFrame(rows,columns='read factor control metric diff lo hi'.split()).to_csv('A_ci.csv',index=False)
