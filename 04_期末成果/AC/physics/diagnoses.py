import pandas as pd,numpy as np
from pathlib import Path
from itertools import groupby
def score(key):
    f=Path('runs',key,'trajectory.npz')
    a=np.load(f)
    t=80 if 'diag2' in key or key.startswith('X') else 30
    dist=np.linalg.norm((a['eef'][t:,:2]-a['target'][t:,:2]+[.1,0])*1000,axis=1)
    jump=a['jump_rejected'][t:]
    raw=np.linalg.norm(np.diff(a['raw_position'][t:,:2],axis=0),axis=1)*1000
    return dict(key=key,rmse=np.mean(dist**2)**.5,reject=jump.mean(),longest=max([len(list(g)) for k,g in groupby(jump) if k]+[0]),max_raw_jump=raw.max())
keys=['v323_4','diag4_BA','diag4_IIR2_scaled','diag4_FNA']
for m in ['BA','IIR2_scaled','EMA','FNA','SNA']:keys.extend(['X20_Q3_'+m+'_20','diag2_'+m])
d=pd.DataFrame([score(k) for k in keys]); d.to_csv('gate.csv',index=False)
print(d.round(3).to_string(index=False))
