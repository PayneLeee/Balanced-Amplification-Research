import pandas as pd, numpy as np
from summarize import score,Path
from paths_c import pathdata
summ=[]
for task,n in [('B',408),('C',288),('M',48)]:
    old=pd.read_csv(task+'_raw.csv').set_index('key').sort_index()
    raw=pd.DataFrame([score(p) for p in Path('runs').glob(task+'-*/result.json')]).set_index('key').sort_index()
    assert len(old)==len(raw)==n
    pd.testing.assert_frame_equal(raw,old,check_exact=False,rtol=1e-9,atol=1e-9)
    print(task,len(raw),'recalculated OK')
    for (seed,prof),g in raw.groupby(['seed','profile']):
        first=None
        for key in g.index:
            with np.load('runs/'+key+'/trajectory.npz') as a:
                if first is None:first={k:a[k][:30]for k in ['U','eef','action','target']}
                else:
                    for k,val in first.items():np.testing.assert_allclose(a[k][:30],val,atol=1e-8)
                if task=='C':
                    tt,xy=pathdata(prof,seed)
                    rev=np.flatnonzero(a['reversal'])
                    expected=tt[tt<=10.05][1:]
                    assert abs(len(expected)-len(rev))<=2
                    mismatch=np.array([np.min(abs(t-expected))for t in rev*.05])
                    summ.append([seed,prof,key,len(rev),mismatch.mean(),mismatch.max()])
print('same warm start all OK')
d=pd.DataFrame(summ,columns='seed profile key turns nearest_s max_s'.split())
d.to_csv('C_check.csv',index=False)
print(d.groupby('profile')[['turns','nearest_s','max_s']].agg(['min','mean','max']))
