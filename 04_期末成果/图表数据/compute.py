"""Impulse responses of the three frozen motion estimators at 20 Hz.
Run after 'cd 图表数据 && export PYTHONPATH=../AC/engineering'.
"""
from pathlib import Path
import csv, json, numpy as np
from common7 import DIR, DT, GAIN, SUB, FrozenFilter, gain, params
from filters import Filter, linear_map
dest=Path(__file__).resolve().parent
raw=np.maximum(DIR[:,0],0.)
assert abs((raw@DIR/4)[0]-1)<1e-12
N=160
res={}
for m in ('FNA','BA','EMA'):
    f=FrozenFilter(m)
    y=np.array([(f.step(raw*(i==0))@DIR/4/gain(m))[0] for i in range(N)])
    if m=='BA':
        # BA linearisation about an above-threshold population operating point.
        fl=Filter('Linear',params('BA')['tau'])
        y=np.array([fl.step(np.array([float(i==0)]))[0] for i in range(N)])
        # Validate reduction against the complete 16-direction network in its linear regime.
        p=FrozenFilter(m); q=FrozenFilter(m)
        for _ in range(100):
            p.step(np.ones(16)*2);q.step(np.ones(16)*2)
        u=np.array([((p.step(2.+raw*(i==0))-q.step(np.ones(16)*2))@DIR/4/GAIN)[0] for i in range(N)])
        assert np.max(abs(u-y))<1e-12, np.max(abs(u-y))
    if m=='FNA':
        dx=DT/SUB/params('FNA')['tau']
        a=1-(1-dx+dx**2/2)**SUB
        assert np.max(abs(y-a*(1-a)**np.arange(N)))<1e-13
    assert abs(y.sum()-1)<1e-6
    y=y/y.sum()
    res[m]=dict(params=params(m),w=y.tolist(),cum=np.cumsum(y).tolist())
    print(m,'one (%)',y[0]*100,'three (%)',sum(y[:3])*100,'old (%)',sum(y[3:])*100)
(dest/'weights.json').write_text(json.dumps(res,indent=2))
with open(dest/'weights.csv','w') as f:
    wr=csv.writer(f)
    wr.writerow(['frame','lag_ms']+[name+'_'+field for name in res for field in ('w','cum')])
    for i in range(N):
        wr.writerow([i,round(i*DT*1000)]+[res[name][field][i] for name in res for field in ('w','cum')])
