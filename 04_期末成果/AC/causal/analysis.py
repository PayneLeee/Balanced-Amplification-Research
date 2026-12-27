"""Rescore the simulated 2 ms contacts. All inference clusters on initial state."""
from statcore import boot, exact, holm, SEEDS
import pandas as pd
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
def read(path):
    with np.load(path) as z:
        a,b,code,start,rad,axis,dx=[z[k] for k in ['a','b','code','start','rad','axis','shift']]
        seed=int(z['seed']);rep=int(z['rep'])
    assert a.shape==(68,150,8) and b.shape==(68,24,22)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert not a[:,:100,6].any()
    assert np.all(120-2*(a[:,:,4].argmax(axis=1)-50)==start)
    xy=1000*(a[:,:,:2]-a[:,:,3:5])
    x=xy@axis; y=xy@np.array([axis[1],-axis[0]])
    dist=np.linalg.norm(xy,axis=-1)
    assert np.all((a[:,:,6]<=0)|(dist<=rad[:,None]+5.001))
    # audit the allocation: identical pre-switch inputs, no force before scoring
    for t,r in set(zip(start,rad)):
        inds=np.where((start==t)&(rad==r))[0]
        ix={code[i]:i for i in inds}
        for c in 'KA':
            assert abs(x[ix[c+c+'X'],50]-x[ix['BB'],50])<1e-8
            assert np.allclose(a[ix[c+c+'X'],:100,:3],a[ix[c+c],:100,:3],rtol=0,atol=1e-10)
            for pre,post in [('B',c),(c,'B')]:
                for sep,steps in ([('',50),('L',75)] if t==100 else [('',50)]):
                    assert np.array_equal(a[ix[pre+sep+post],:steps],a[ix[pre+pre],:steps])
                    assert np.array_equal(b[ix[pre+sep+post],:18+steps//25],b[ix[pre+pre],:18+steps//25])
        for m in 'BKA':
            assert np.array_equal(a[ix[m+'D'],:50],a[ix[m+'H'],:50])
            assert np.array_equal(b[ix[m+'D'],:20],b[ix[m+'H'],:20])
    valid=(a[:,:,6]>=.5)&(a[:,:,7]>=.8)&(a[:,:,2]>a[:,:,5])
    length=np.zeros_like(valid,dtype='int16')
    for i in range(150):length[:,i]=(length[:,i-1]+1)*valid[:,i]
    longest=length.max(axis=-1)
    when=np.where(length>=3,np.arange(150)*2-198,1000).min(-1)
    row=np.arange(len(a))
    along_vel=(x[:,50]-x[:,45])/10.
    return pd.DataFrame(dict(seed=seed,rep=rep,noise=1723000+rep*100+seed,start=start,actual=start-20,radius=rad,
        code=code,shift_mm=dx*1000,hit=(longest>=3).astype(int),strict=(longest>=5).astype(int),
        hold_ms=2*longest,qualified_ms=np.where(when<1000,when,np.nan),force_N=a[:,:,6].max(axis=1),
        gap_0=x[:,50],gap_turn=x[row,a[:,:,4].argmax(axis=1)],gap_50=x[:,75],gap_100=x[:,100],
        sideways_0=y[:,50],sideways_100=y[:,100],abs_sideways_100=abs(y[:,100]),
        dist_open=dist[:,100],axial_velocity_0=along_vel,pre_bad=(np.median(dist[:,:49],axis=1)>80).astype(int),
        clipped=(abs(b[:,10:20,6:8])>=1.).any(axis=(1,2)).astype(int)))
def mean_cluster(v):
    u=v.groupby(level='seed').mean().to_numpy(float)
    qs=np.quantile(boot(len(u))@u/len(u),[.025,.975])
    return u.mean(),*qs
def pair(tab,l,r):
    v=tab[l]-tab[r]
    pp,lo,hi=mean_cluster(100*v)
    totals=v.groupby(level='seed').sum().to_numpy()
    return dict(left=l,right=r,n=len(tab),left_hits=tab[l].sum(),right_hits=tab[r].sum(),wins=(v>0).sum(),losses=(v<0).sum(),
        net_seeds=(totals>0).sum(),negative_seeds=(totals<0).sum(),diff_pp=pp,lo=lo,hi=hi,p=exact(totals),
        within3=bool(lo>-3 and hi<3 and np.any(totals)))
def summarize(df):
    agg=[];comparisons=[];mediators=[];switch=[]
    for (t,r),g in df.groupby(['start','radius']):
        spec=dict(start=t,radius=r)
        def tab(k):return g.pivot(index=['seed','rep'],columns='code',values=k)
        hit=tab('hit')
        assert not hit.isna().any().any() and len(hit)==210
        for m0 in hit:
            q=g[g.code==m0]
            agg.append(dict(**spec,code=m0,hits=q.hit.sum(),rate=q.hit.mean()*100,strict=q.strict.sum(),
                            median_gap_0=q.gap_0.median(),median_gap_turn=q.gap_turn.median(),
                            median_dist_open=q.dist_open.median(),bad=q.pre_bad.sum(),clipped=q.clipped.sum()))
            for measure in ('gap_0','gap_turn','gap_50','gap_100','dist_open','axial_velocity_0','abs_sideways_100'):
                v=tab(measure)
                dif=v[m0]-v.BB
                mean,lo,hi=mean_cluster(dif)
                mediators.append(dict(**spec,code=m0,variable=measure,mean_vs_ba=mean,lo=lo,hi=hi,mae_vs_ba=abs(dif).mean(),median_diff=dif.median()))
        for rule in ('hit','strict'):
            d=tab(rule)
            for c in 'KA':
                cc=c+c
                tests=[('BB',cc),('BB',c+'D'),('BB',c+'H'),('BB',cc+'X'),('BB','B'+c),('BB',c+'B'),
                       (c+'H',cc),(c+'D',cc),(cc+'X',cc),(c+'B',cc),('B'+c,cc),(c+'H',c+'D')]
                if t==100:tests+=[('BB','BL'+c),(c+'LB',cc)]
                for l,rhs in tests:
                    comparisons.append(dict(**spec,rule=rule,**pair(d,l,rhs)))
                for cut in (['','L'] if t==100 else ['']):
                    r0='B'+cut+c;r1=c+cut+'B'
                    total=d.BB-d[cc]
                    pre=.5*(d.BB-d[r1]+d[r0]-d[cc])
                    post=.5*(d.BB-d[r0]+d[r1]-d[cc])
                    inter=d.BB-d[r0]-d[r1]+d[cc]
                    assert np.allclose(total,pre+post)
                    for label,delta in [('total',total),('history',pre),('later_filter',post),('interaction',inter)]:
                        mean,lo,hi=mean_cluster(100*delta)
                        switch.append(dict(**spec,rule=rule,baseline=c,cut_ms=50 if cut else 0,effect=label,diff_pp=mean,lo=lo,hi=hi,BB=d.BB.sum(),BC=d[r0].sum(),CB=d[r1].sum(),CC=d[cc].sum()))
            for rhs in ['BD','BH']:
                comparisons.append(dict(**spec,rule=rule,**pair(d,'BB',rhs)))
    stats=pd.DataFrame(comparisons)
    chosen=stats.query("rule=='hit' and start==100 and radius==12 and left=='BB' and right in ['KK','AA','KD','AD','KH','AH']")
    assert len(chosen)==6
    stats['p_holm6']=holm(chosen.p)
    return [pd.DataFrame(agg),stats,pd.DataFrame(mediators),pd.DataFrame(switch)]
def run():
    files=sorted((D/'raw').glob('i??_?.npz'))
    data=pd.concat([read(f) for f in files],ignore_index=True)
    assert set(data.seed)==set(SEEDS) and set(data.rep)==set(range(5)) and len(files)==210
    assert len(data)==14280 and len(data.noise.unique())==210
    data=data.sort_values(['seed','rep','start','radius','code'])
    data.to_csv(D/'episodes.csv',index=False,float_format='%.9g')
    results=summarize(data)
    for name,table in zip(['rates','comparisons','kinematics','decomposition'],results):
        table.to_csv(D/(name+'.csv'),index=False,float_format='%.10g')
    rate,stats,kin,switch=results
    print(rate.pivot(index='code',columns=['start','radius'],values='hits'))
    print(rate.query("start==100 and radius==12").round(3).to_string(index=False))
    print(stats.query("rule=='hit' and start==100 and radius==12")[['left','right','wins','losses','diff_pp','lo','hi','p','p_holm6','within3']].round(4).to_string(index=False))
    print('position, mean differences from BA')
    print(kin.query('start==100 and radius==12').pivot(index='code',columns='variable',values='mean_vs_ba').round(3).to_string())
    print(switch.query("rule=='hit' and effect in ['history','later_filter']").round(3).to_string(index=False))
    print(data.query('start==100 and radius==12').groupby(['rep','code']).hit.sum().unstack().to_string())
    print('bad',data.query('pre_bad==1').groupby('seed').rep.nunique())
if __name__=='__main__':run()
