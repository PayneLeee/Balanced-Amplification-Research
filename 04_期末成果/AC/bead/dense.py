"""Denser temporal grid for both sampling rates. Same range, fixed damping, no further tuning."""
from timing import *
def grid(s):
    out=[]
    base=sim(s,'BA',.072,0.,'async')
    for m in MODELS[1:]:
        for n in range(25):
            if n%4==0:continue
            v=P[m][0]*2**((n-12)/12)
            out.append(dict(base,model=m,speed=v))
            for g in (1.,2.):
                out.append(sim(s,m,v,g,'async'))
    return out
def lock25(d):
    raw=[]
    for (m,v),u in d.groupby(['model','speed']):
        def poly(k):
            a,b,c=np.polyfit([0.,1.,2.],u.pivot(index='gain',columns='seed',values=k).values**2,2)
            return lambda x:np.mean(np.sqrt(np.maximum(0.,(a*x+b)*x+c)))
        r=poly('rmse')
        best=minimize_scalar(r,bounds=(0.,2.),method='bounded').x
        for metric,cap in [('jerk500',12.),('jerk',.9)]:
            j=poly(metric)
            g=best if j(best)<=cap else brentq(lambda x:j(x)-cap,0.,best)
            raw.append(dict(model=m,speed=v,budget=cap,gain=g,rmse=r(g),metric=metric,smooth=j(g)))
    a=pd.DataFrame(raw)
    a.to_csv('results/dense_candidates.csv',index=False)
    tuned=a.loc[a.groupby(['model','budget']).rmse.idxmin()]
    tuned.to_csv('results/dense_lock.csv',index=False)
    print(tuned.round(4).to_string(index=False))
if __name__=='__main__':
    d=pd.read_csv('results/timing_dev.csv')
    with ProcessPoolExecutor(max_workers=6) as pool:
        add=pd.DataFrame([u for task in pool.map(grid,DEV) for u in task])
    z=pd.concat([d[d['mode']=='async'],add],ignore_index=True)
    z.to_csv('results/dense_dev.csv',index=False)
    lock25(z)
