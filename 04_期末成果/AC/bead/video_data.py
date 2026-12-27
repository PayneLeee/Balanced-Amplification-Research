from pathlib import Path
import numpy as np, json, pandas as pd
base=Path('results')
vid=json.loads((base/'clip.json').read_text())
s=pd.read_csv(base/'test.csv')
seed=vid['seed']
for phase in ['b08','b12']:
    with np.load('out/%d_%s.npz'%(seed,phase)) as z:
        t=z['tip'][500:]*1000
        err=np.interp(400+(np.arange(1800)+.5)*.1,t[:,0],t[:,1]-z['board_y'][500:]*1.e3)
    a=s[(s.phase==phase)&(s.model=='BA')]
    mt=['jerk','cover','rmse','longest']
    o=a[a.seed==seed].iloc[0][mt].to_dict()
    assert abs(o['cover']-np.mean(abs(err)<=1.5)*100)<1.e-6
    vid[phase]=dict(**o,avg=a[mt].mean().to_dict(),err=err.round(6).tolist())
for k in ['b08','BA','b12','EMA','IIR2']:
    e=np.abs(vid[k]['err'])
    vid[k]['cover_seq']=(100*np.cumsum(e<=1.5)/np.arange(1,len(e)+1)).round(5).tolist()
Path('clips/data.json').write_text(json.dumps(vid))
