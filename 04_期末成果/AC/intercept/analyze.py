"""Re-score raw 2 ms contact logs and compute paired, seed-clustered comparisons."""
from pathlib import Path
import numpy as np, pandas as pd
from collections import Counter
from math import comb
import sys
root=Path(__file__).resolve().parent
def streak(mask):
    d=np.diff(np.r_[0,mask,0])
    return int(max(np.flatnonzero(d==-1)-np.flatnonzero(d==1),default=0))
def score(f):
    arm,seed,m,k=f.stem.split('_')
    k=int(k)
    with np.load(f) as z:
        a=z['a'];b=z['b'];kv=z['kv'].item();pre=z['pre_force'].item()
    assert len(a)==(k+5-48)*25 and len(b)==k+5
    t=np.arange(len(a))*2-100
    delay=(k-50)*50
    rel=t-delay
    window=(rel>=100)&(rel<200)
    valid=(a[:,6]>=.5)&(a[:,7]>=.8)&(a[:,2]>a[:,5])
    early=streak(valid[rel<100])
    longest=streak(valid[window])
    force=a[:,6]
    assert pre==0
    dist=1000*np.linalg.norm(a[:,:2]-a[:,3:5],axis=1)
    contact=np.flatnonzero(valid&window)
    turn=t[a[:,4].argmax()]
    dv=np.linalg.norm(b[30:50,:2]-b[30:50,3:5]+[.1,0],axis=1)
    return dict(control=arm,seed=int(seed),model='BA' if m=='Linear' else m,delay=delay,win_start=delay+100,win_end=delay+200,kv=kv,
        hit=int(longest>=3 and early<3),steps=longest,early_steps=early,
        strict=int(longest>=5 and early<5),any_touch=int(max(force[window])>0),
        side_only=int(max(force[window])>0 and not len(contact)),first_valid_ms=t[contact[0]] if len(contact) else None,
        max_N=max(force[window]),turn_ms=turn,pre_misaligned=int(np.median(dv)>.08),
        error_at_100ms_mm=dist[rel==100][0],launch_err_mm=dist[rel==0][0],prefix_err_mm=1000*np.median(dv),
        rejected=int(b[30:,-2].sum()),pre_contact_peak_N=max(force[rel<100]))
def exact(x):
    # Two-sided sign swap of entire paired seed vectors, exact under exchangeability
    cnt=Counter({0:1})
    for val in x:
        new=Counter()
        for i,n in cnt.items():
            new[i+val]+=n;new[i-val]+=n
        cnt=new
    return sum(n for i,n in cnt.items() if abs(i)>=abs(sum(x)))/sum(cnt.values())
def run():
    paths=sorted(f for f in (root/'raw').glob('*.npz') if '.tmp.' not in f.name)
    data=pd.DataFrame(map(score,paths)).sort_values(['control','seed','delay','model'])
    assert len(data)==1440 and len(data.drop_duplicates(['control','seed','delay','model']))==1440
    assert set(data.seed)==set(range(40))-set(range(10,14))
    assert set(data.delay)=={0,50,200,350,500}
    print(data.groupby('control')[['turn_ms','early_steps','pre_contact_peak_N','max_N']].agg(['min','max']))
    print('misaligned',sorted(data[data.pre_misaligned==1].seed.unique()))
    print('distinct patterns',data.groupby('seed').pre_misaligned.nunique().max())
    data.to_csv(root/'episodes.csv',index=False,float_format='%.8g')
    summary=[]
    for label,df in data.groupby('control'):
        print(label,df.groupby(['delay','model']).hit.sum().unstack(),df.groupby('model')[['hit','strict','any_touch','side_only']].sum())
        for rule in ['hit','strict','any_touch']:
            tab=df.pivot(index=['seed','delay'],columns='model',values=rule)
            assert not tab.isna().any().any() and tab.shape==(180,4)
            for delay in [-1,0,50,200,350,500]:
                z=tab if delay<0 else tab.xs(delay,level=1,drop_level=False)
                for m in ['KF','AB','EMA']:
                    x=z.BA-z[m];wins=int(sum(x==1));loss=int(sum(x==-1))
                    diff=x.groupby(level=0).sum().to_numpy()
                    rng=np.random.default_rng(12900)
                    ci=np.quantile(diff[rng.integers(len(diff),size=(50000,len(diff)))].sum(1)*100/len(x),[.025,.975])
                    p=exact(diff)
                    if delay>=0 and wins+loss:assert abs(p-min(1,2*sum(comb(wins+loss,j) for j in range(min(wins,loss)+1))/2**(wins+loss)))<1e-10
                    summary.append(dict(control=label,rule=rule,delay=delay,baseline=m,n=len(x),BA=z.BA.sum(),other=z[m].sum(),wins=wins,losses=loss,both_hit=int(sum((z.BA+z[m])==2)),diff_pp=x.mean()*100,lo=ci[0],hi=ci[1],p=p))
    stats=pd.DataFrame(summary)
    spec=stats.query("rule=='hit' and control=='fixed' and delay==-1 and baseline!='EMA'").sort_values('p')
    stats.loc[spec.index,'holm']=np.minimum(1,np.maximum.accumulate(spec.p.values*[2,1]))
    print(stats.query("rule=='hit' and (delay==-1 or control=='fixed')").round(4).to_string(index=False))
    stats.to_csv(root/'comparisons.csv',index=False,float_format='%.10g')
if __name__=='__main__':run()
