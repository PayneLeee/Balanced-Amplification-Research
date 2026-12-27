from collections import Counter
from functools import lru_cache
import numpy as np,pandas as pd
def exact(delta):
    counts=Counter({0:1})
    for n in delta:
        new=Counter()
        for key,v in counts.items():
            new[key+int(n)]+=v;new[key-int(n)]+=v
        counts=new
    return sum(v for key,v in counts.items() if abs(key)>=abs(delta.sum()))/sum(counts.values())
@lru_cache(None)
def boot(n):
    return np.random.default_rng(721228).multinomial(n,[1/n]*n,size=50000).astype(float)
def paired(tab,m,ci=True):
    x=tab.BA-tab[m]
    grouped=x.groupby(level='seed')
    assert grouped.count().nunique()==1
    diff=grouped.sum().to_numpy().astype(int)
    lo,hi=np.quantile(boot(len(diff))@diff.astype(float)*100/len(tab),[.025,.975]) if ci else (np.nan,np.nan)
    return dict(baseline=m,n=len(x),clusters=len(diff),ba=tab.BA.sum(),base=tab[m].sum(),
        wins=(x>0).sum(),losses=(x<0).sum(),both=(tab.BA*tab[m]).sum(),neither=((1-tab.BA)*(1-tab[m])).sum(),
        win_seeds=(diff>0).sum(),loss_seeds=(diff<0).sum(),diff_pp=100*x.mean(),low=lo,high=hi,p=exact(diff))
def holm(s):
    ordered=s.sort_values()
    return pd.Series(np.minimum(1,np.maximum.accumulate(ordered.values*np.arange(len(s),0,-1))),index=ordered.index)
