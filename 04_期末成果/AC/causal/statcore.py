"""Recompute collision outcomes and paired statistics from archived MuJoCo steps.
Usage: python analyze.py. Requires only numpy and pandas.
"""
from pathlib import Path
import numpy as np, pandas as pd
from collections import Counter
from functools import lru_cache
import sys
BASE=Path(__file__).resolve().parent
MODELS=['BA','KF','AB']
SEEDS=[i for i in range(50) if i not in [10,11,12,13,40,41,42,43]]
def scores(f):
    with np.load(f) as z:
        seed,rep=int(z['seed']),int(z['rep'])
        assert list(z['model'])==['Linear','KF','AB'] and set(z['rad'])==set(range(8,17))
        assert set(z['ms'])==set(range(-20,21,10))
        a,b,pre=z['a'],z['b'],z['pre']
        assert a.shape==(3,5,9,50,8) and b.shape==(3,5,9,24,17)
        assert np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(pre).all()
        assert np.max(pre[...,6])==0 and pre.shape==(3,5,100,8)
        assert np.max(np.ptp(b[:,:,:,:23],axis=2))<1e-9
        assert np.max(np.ptp(a[:,:,:,0,:6],axis=2))<1e-9
        assert np.max(np.ptp(pre[...,:50,:],axis=1))<1e-9
        phase=z['ms']
        turn=pre[...,4].argmax(-1)*2-100
        assert np.max(abs(turn-20+phase))<=2
        rad=z['rad']
    force=a[...,6]
    valid=(force>=.5)&(a[...,7]>=.8)&(a[...,2]>a[...,5])
    dist=np.linalg.norm(a[...,:2]-a[...,3:5],axis=-1)*1000
    assert np.all((force<=0)|(dist<=rad[None,None,:,None]+5.001))
    length=np.zeros_like(valid,dtype='int16')
    for i in range(50):length[...,i]=(length[...,i-1]+1)*valid[...,i]
    longest=length.max(axis=-1)
    preerr=np.linalg.norm(b[...,:19,:2]-b[...,:19,3:5]+[.1,0],axis=-1)*1000
    when=np.where(length>=3,np.arange(50)*2+2,1000).min(-1)
    first=np.where(force>0,np.arange(50)*2,1000).min(-1)
    m,h,r=np.indices(a.shape[:3])
    def flat(x):return np.broadcast_to(x,m.shape).reshape(-1)
    return pd.DataFrame(dict(seed=seed,rep=rep,noise=981000+100*rep+seed,model=flat(np.array(MODELS)[m]),
        radius=flat(rad[r]),start_ms=flat(100+phase[h]),end_ms=flat(200+phase[h]),actual_start_ms=flat(100-turn[m,h]),
        hit=flat(longest>=3).astype(int),strict=flat(longest>=5).astype(int),any_touch=flat(first<1000).astype(int),
        hold_ms=flat(2*longest),first_contact_ms=flat(np.where(first<1000,first,np.nan)),qualified_ms=flat(np.where(when<1000,when,np.nan)),
        hit20=flat(when<=20).astype(int),hit40=flat(when<=40).astype(int),hit60=flat(when<=60).astype(int),
        error_mm=flat(dist[...,0]),height_mm=flat((a[...,0,2]-a[...,0,5])*1000),peak_N=flat(force.max(-1)),
        pre_error_mm=flat(np.median(preerr,axis=-1)),rejected=flat(b[...,-2].sum(-1)).astype(int)))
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
def pivot(data,score='hit'):
    return data.pivot(index=['seed','rep','start_ms','radius'],columns='model',values=score).sort_index()
def main():
    files=sorted((BASE/'raw').glob('i??_?.npz'))
    data=pd.concat([scores(f)for f in files],ignore_index=True)
    assert set(data.seed)==set(SEEDS) and set(data.rep)==set(range(5)) and len(files)==210
    data=data.sort_values(['seed','rep','start_ms','radius','model'])
    data.to_csv(BASE/'episodes.csv',index=False,float_format='%.9g')
    tab=pivot(data)
    assert not tab.isna().any().any() and tab.shape==(9450,3)
    print('time',data.groupby('start_ms').actual_start_ms.agg(['min','max']))
    print('large pre-error',data.query('pre_error_mm>80').groupby('seed').rep.nunique())
    rows=[]
    for (t,r),g in tab.groupby(level=['start_ms','radius']):
        for m in MODELS[1:]:
            rows.append(dict(start_ms=t,radius=r,**paired(g,m)))
    grid=pd.DataFrame(rows)
    grid['p_holm90']=holm(grid.p)
    grid.to_csv(BASE/'grid.csv',index=False,float_format='%.10g')
    primary=data.query('start_ms==100 and radius==12')
    near=data.query('90<=start_ms<=110 and 11<=radius<=13')
    groups={'primary':primary,'neighborhood':near,'all45':data,'new44_49':primary.query('seed>=44'),
        'previous36':primary.query('seed<40'),'exclude_visual_dev':primary.query('seed>=4'),
        'actual_100_200':data.query('actual_start_ms==100 and radius==12')}
    for rep in range(5):groups['noise'+str(rep)]=primary.query('rep==@rep')
    stats=[]
    for label,subset in groups.items():
        for metric in (['hit','strict','hit20','hit40','hit60','any_touch'] if label=='primary' else ['hit']):
            for m in MODELS[1:]:
                stats.append(dict(group=label,rule=metric,**paired(pivot(subset,metric),m)))
    stats=pd.DataFrame(stats)
    stats['p_holm2']=holm(stats.query("group=='primary' and rule=='hit'").p)
    stats.to_csv(BASE/'comparisons.csv',index=False,float_format='%.10g')
    print(stats.query("rule=='hit'").round(4).to_string(index=False))
    print(stats.query("rule!='hit'")[['rule','baseline','ba','base','diff_pp']].round(3))
    for m in MODELS[1:]:
        print(m,grid[grid.baseline==m].pivot(index='start_ms',columns='radius',values='diff_pp').round(1))
    print('sig',grid.query("p_holm90<.05").groupby('baseline').size())
    print('mean and median pre-contact offset', primary.groupby('model').error_mm.agg(['mean','median']))
    print('old cases',primary[primary.seed.isin([7,24])].groupby(['seed','model']).hit.sum())
    print(primary.groupby('model')[['hit','strict','any_touch']].sum())
    table=data.groupby(['start_ms','radius','model']).agg(n=('hit','size'),hits=('hit','sum'),rate=('hit','mean'),med_error_mm=('error_mm','median'),med_height_mm=('height_mm','median'),hit_20=('hit20','sum'),hit_40=('hit40','sum'),hit_60=('hit60','sum'),strict=('strict','sum')).reset_index()
    table.to_csv(BASE/'rates.csv',index=False,float_format='%.9g')
    facts=stats.query("rule=='hit'")
    main=facts[facts.group=='primary']; nearstats=facts[facts.group=='neighborhood']
    stable=((main.diff_pp>0)&(main.p_holm2<.05)).all() and (nearstats.low>0).all() and (facts[facts.group.str.startswith('noise')].diff_pp>0).all()
    print('stable',stable)
if __name__=='__main__':main()
