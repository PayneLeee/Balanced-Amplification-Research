import pandas as pd,numpy as np,json
from summarize import *
d=read('D')
assert len(d)==216
match={}
for m,t in d.groupby('model'):
    s=t.groupby('kv').jerk.mean()
    print(m,s.round(3).to_list())
    assert t.seed.nunique()==8
    if s.min()<=21.5<=s.max():
        v=s.sort_values()
        match[m]=float(np.interp(21.5,v,v.index))
json.dump(match,open('match.json','w'),indent=2)
print(match)
# Pre-test calibration amendment. Preserve original table without selecting on held-out data.
from pathlib import Path
Path('match.json').replace('match_all_dev.json')
bad=sorted(d.loc[d.flag,'seed'].unique())
print('Entire flagged development groups for calibration:',bad)
match={}
for m,t in d[~d.seed.isin(bad)].groupby('model'):
    v=t.groupby('kv').jerk.mean()
    assert len(v)==3
    if v.min()<=21.5<=v.max() and v.is_monotonic_increasing:
        roots=np.roots(np.polyfit(v.index,v.values-21.5,2))
        keep=[float(r.real)for r in roots if abs(r.imag)<1e-9 and v.index.min()<=r.real<=v.index.max()]
        assert len(keep)==1;match[m]=keep[0]
    else:print('outside interpolation range',m,v.to_dict())
print('locked revised Kv',match)
json.dump(match,open('match.json','w'),indent=2)
