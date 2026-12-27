from trial import *
def choose(d):
    out=[]
    for (m,v),grp in d.groupby(['model','setting']):
        def poly(k):
            a,b,c=np.polyfit([0.,1.,2.],grp.pivot(index='gain',columns='seed',values=k).values**2,2)
            return lambda g:np.sqrt(np.maximum(0.,(a*g+b)*g+c)).mean()
        f=poly('jerk');r=poly('rmse')
        for cap in [.8,.9,1.,1.1,1.2]:
            if f(0)<cap<f(2):
                g=brentq(lambda x:f(x)-cap,0.,2.)
                out.append(dict(phase='tuned' if v else 'main',model=m,setting=v,gain=g,dev_rms=r(g),cap=cap))
    df=pd.DataFrame(out)
    best=df.loc[df.groupby(['phase','model','cap']).dev_rms.idxmin()].copy()
    assert len(best)==40
    orig=best.query("phase=='main' and cap==1 and model in ['BA','FNA']").copy()
    return pd.concat([best,orig.assign(phase='cross',gain=orig.gain.values[::-1],dev_rms=np.nan)],ignore_index=True)
def check(s):
    return [dict(sim(s,'weave',r.model,r.setting,r.gain),phase=r.phase,cap=r.cap) for r in pd.read_csv('sensitive_lock.csv',float_precision='round_trip').itertuples()]
if __name__=='__main__':
    cfg=choose(pd.read_csv('dev.csv',float_precision='round_trip'));cfg.to_csv('sensitive_lock.csv',index=False)
    with ProcessPoolExecutor(max_workers=6) as pool:
        a=pd.DataFrame([l for x in pool.map(check,range(68100,68164)) for l in x])
    a.to_csv('sweep.csv',index=False)
    code=['seed','phase','model'];old=pd.read_csv('test.csv').query("phase in ['main','tuned']").set_index(code).sort_index()
    new=a.query("cap==1 and phase in ['main','tuned']").set_index(code).sort_index()
    assert np.allclose(new[['cover','rmse','jerk']],old[['cover','rmse','jerk']])
    z=a.groupby(['phase','cap','model'])[['setting','gain','cover','rmse','jerk','jerk500']].mean();z.to_csv('sweep_means.csv')
    print(z.round(4).to_string())
