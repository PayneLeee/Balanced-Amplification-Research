"""Exploratory decomposition of existing seam coverage by time since lateral reversal. No trajectories refit."""
import numpy as np,pandas as pd
from pathlib import Path
from bench import P,Filter,F
def resp(m,v):
    f=Filter('Linear' if m=='BA' else m,v,P[m][1])
    t=np.arange(350)*F
    h=np.array([f.step(np.array([float(i==0)]))[0] for i in range(len(t))])
    H=np.sum(h*np.exp(-2j*np.pi*.5*t))
    return -np.angle(H)/np.pi*1000
rows=[]
for grp,start in [('timing',3000),('high',4000)]:
 for s in range(start,start+64):
  for m in ['BA','EMA','IIR2']:
   with np.load(f'out/{grp}/{s}_{m}.npz') as z:
    t,y,tip=z['t'],z['board_y']*1e3,z['tip']*1e3
    turns=np.flatnonzero(np.diff(np.sign(np.diff(y))))+1
    x=400+(np.arange(1800)+.5)*.1
    e=np.interp(x,tip[:,0],tip[:,1]-y)
    tx=np.interp(x,tip[:,0],t)
    age=tx-t[np.r_[0,turns]][np.searchsorted(t[turns],tx,side='right')]
    assert np.all(age>=0)
    # Same pre-warmup convention as bench.py. No turning point in observed period before crossing start -> remaining.
    early=(age<=.5)&(tx>=t[turns[0]])
    out=np.abs(e)>1.5
    b=dict(group=grp,seed=s,model=m,inside=180-.1*out.sum(),early_out=.1*np.sum(out&early),remaining_out=.1*np.sum(out&~early),len_early=.1*early.sum(),rmse=np.mean(e**2)**.5,turns=len(turns))
    for i in range(12):
        idx=(age>=i*.1)&(age<(i+1)*.1)
        b['out%02d'%i]=np.sum(idx&out)*.1
    rows.append(b)
d=pd.DataFrame(rows)
for grp in ['timing','high']:
 z=d[d.group==grp]
 a=z.groupby('model').mean(numeric_only=True)
 print(grp,a.drop(columns=['turns','seed']).round(3).T.to_string())
 for k in ['EMA','IIR2']:
    w=z[z.model==k].set_index('seed');u=z[z.model=='BA'].set_index('seed')
    ix=np.random.default_rng(8251).integers(0,64,(20000,64))
    for col in ['early_out','remaining_out']:
        r=(w[col]-u[col]).values
        print(k,col,round(r.mean(),4),np.round(np.percentile(r[ix].mean(axis=1),[2.5,97.5]),3))
for m in ('BA','EMA','IIR2'):
 q=pd.read_csv('results/high_summary.csv');v=q[(q.grid==25)&(q.budget==12)&(q.model==m)].speed.iloc[0]
 print(m,resp(m,P[m][0]),resp(m,v))
d.to_csv('logs/turns_explore.csv',index=False)
