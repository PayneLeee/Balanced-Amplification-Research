import pandas as pd,numpy as np
d=pd.read_csv('B_raw.csv')
rows=[]
for m,t in d[(d.kp==1.44)&(d.model!='No-FF')].groupby('model'):
    y=t.groupby('kv').jerk.mean()
    assert y.is_monotonic_increasing
    if y.min()<=21.5<=y.max():
        rows.append(dict(model=m,Kp=1.44,Kv=np.interp(21.5,y,y.index),target=21.5))
assert {r['model']for r in rows}=={'BA','FNA','EMA','IIR2'}
pd.DataFrame(rows).to_csv('M_lock.csv',index=False)
