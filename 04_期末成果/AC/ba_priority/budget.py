"""Post hoc check. A ceiling may make unused jerk preferable to an equal-jerk target."""
from trial import *
from scipy.optimize import minimize_scalar
def best_dev(dev):
    rows=[]
    for (m,v),grp in dev.groupby(['model','setting']):
        def pred(k):
            a,b,c=np.polyfit([0.,1.,2.],grp.pivot(index='gain',columns='seed',values=k).values**2,2)
            return lambda g:np.sqrt(np.maximum(0.,(a*g+b)*g+c)).mean()
        j=pred('jerk');r=pred('rmse')
        for cap in [.8,.9,1.,1.1,1.2]:
            high=brentq(lambda x:j(x)-cap,0,2) if j(2)>cap else 2.
            g=minimize_scalar(r,bounds=(0,high),method='bounded',options={'xatol':1.e-10}).x
            if np.isclose(g,high):g=high
            rows.append(dict(model=m,setting=v,gain=g,cap=cap,phase='tuned' if v else 'main',dev_rmse=r(g),dev_jerk=j(g)))
    d=pd.DataFrame(rows)
    return d.loc[d.groupby(['phase','cap','model']).dev_rmse.idxmin()].copy()
def job(s):
    x=pd.read_csv('cap_lock.csv',float_precision='round_trip')
    cache={}
    rows=[]
    for t in x.itertuples():
        code=(t.model,t.setting,t.gain)
        if code not in cache:cache[code]=sim(s,'weave',*code)
        rows.append(dict(cache[code],phase=t.phase,cap=t.cap))
    return rows
if __name__=='__main__':
    best_dev(pd.read_csv('dev.csv',float_precision='round_trip')).to_csv('cap_lock.csv',index=False)
    with ProcessPoolExecutor(max_workers=6) as pool:d=pd.DataFrame([u for x in pool.map(job,range(68100,68164)) for u in x])
    d.to_csv('cap_eval.csv',index=False)
    z=d.groupby(['phase','cap','model'])[['setting','gain','cover','rmse','jerk','jerk500']].mean()
    z.to_csv('cap_means.csv')
    print(z.round(3).to_string())
