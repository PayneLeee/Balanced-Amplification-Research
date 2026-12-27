"""Repeat the original complete-event decomposition with/without matched gains."""
from pathlib import Path
import numpy as np,pandas as pd
df=pd.read_csv('B_raw.csv')
rows=[]
for r in df.itertuples():
    if r.model=='No-FF':continue
    with np.load(Path('runs')/r.key/'trajectory.npz') as a:
        d=((a['eef'][:,:2]-a['target'][:,:2]+[.1,0])**2).sum(1)*1e6
        rev=np.flatnonzero(a['reversal'])
        rev=rev[(rev>=40)&(rev+10<len(d))]
        w=rev[:,None]+np.arange(1,11)
        mask=np.zeros(len(d),bool);mask[w]=True
        for variant in [r.controller]+(['own'] if r.model==r.controller else []):
            rows.append(dict(seed=r.seed,compare=variant,model=r.model,turn=(d*mask)[40:].mean(),other=(d*~mask)[40:].mean(),rmse=r.rmse,jerk=r.jerk))
t=pd.DataFrame(rows)
group=t.groupby(['compare','model'])[['turn','other','rmse','jerk']].mean()
result=group.sub(group.xs('BA',level=1),level='compare')
result.to_csv('B_windows.csv');print(result.xs('FNA',level=1).round(3))
