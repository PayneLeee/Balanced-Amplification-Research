from study import *
def compare(d,group,cols,base='BA16',seed=887417):
    rows=[]
    for ids,u in d.groupby(group):
        if isinstance(ids,str):ids=[ids]
        by={k:a.set_index('seed').sort_index()[cols] for k,a in u.groupby('name')}
        if base not in by:continue
        n=len(by[base]);sample=np.random.default_rng(seed).integers(0,n,(20000,n))
        weights=np.array([np.bincount(j,minlength=n) for j in sample])/n
        for name,x in by.items():
            if name==base:continue
            v=(by[base]-x).values
            assert np.isfinite(v).all()
            boot=np.einsum('ij,jk->ik',weights,v,optimize=False)
            for j,m in enumerate(cols):
                r=v[:,j];times=1
                if m=='rmse' and name in ('BA4','LP','EMA'):
                    if list(ids) in (['line',40,'image',0,'fixed'],['line',40,'image',0,'equal']):times=6
                    elif list(ids)==['cluster']:times=3
                lo,hi=np.quantile(boot[:,j],[.025/times,1-.025/times])
                rows.append(dict(zip(group,ids),control=name,metric=m,n=n,BA16_minus_control=r.mean(),lo=lo,hi=hi,pct=100-5/times,negative=sum(r< -1e-8),positive=sum(r>1e-8)))
    return pd.DataFrame(rows)
def summary(d,keys):
    vals=['rmse','ok20','low','high','cv','eff','jerk','jerk20','track','radial','sat','ok10','ok15','ok25','ok30','minH','maxH','mean']
    av=d.groupby(keys+['name'])[vals].mean();av['n']=d.groupby(keys+['name']).size()
    return av.reset_index()
def aggregate(interim=False):
    assert json.load(open('results/frozen.json'))==froze()
    d=pd.concat([pd.read_csv(p) for p in sorted(Path('results').glob('trials*.csv'))])
    means=summary(d,KEYS)
    if not interim:
        assert len(set(tuple(a) for a in d[['mode','rpm','plugin']].values))==10 and (means.n==64).all()
        assert len(d)==sum(64*(38 if primary(k,r,p,az) else 14) for k,r,p,a in scenes() for az in a)
    print('primary rows',len(d),'min margin',d.margin.min(),'max torque fraction',d.ratio.max(),'max height mm',d.maxz.max(),flush=True)
    means.to_csv('results/means.csv',index=False)
    if not interim:
        cd=compare(d,KEYS,['rmse','ok20','jerk','eff','radial','track','cv'])
        cd.to_csv('results/paired.csv',index=False)
    if Path('results/replicate.csv').exists():
        v=pd.read_csv('results/replicate.csv')
        assert len(v)==96*(18+8) and np.isfinite(v[['rmse','ok20','jerk']]).all().all()
        m=summary(v,['pattern']);m.to_csv('results/repl_mean.csv',index=False)
        a=compare(v,['pattern'],['rmse','ok20','jerk','eff','radial','track','cv'])
        a.to_csv('results/repl_paired.csv',index=False)
        # Pair differences in treatment contrast between layouts on the same seeds.
        rows=[]
        for field in ['rmse','ok20']:
            mat=v.pivot(index='seed',columns=['pattern','name'],values=field)
            for name in ('BA4','LP','EMA'):
                z=mat['cluster','BA16']-mat['cluster',name]-(mat['spread','BA16']-mat['spread',name])
                ii=np.random.default_rng(7607).integers(0,len(z),(20000,len(z)))
                lo,hi=np.percentile(z.to_numpy()[ii].mean(1),[2.5,97.5])
                rows.append(dict(metric=field,control=name,diff=z.mean(),lo=lo,hi=hi))
        pd.DataFrame(rows).to_csv('results/interaction.csv',index=False)
        print('second run',len(v),flush=True)
    return d
if __name__=='__main__':
 import sys
 aggregate('--progress' in sys.argv)
