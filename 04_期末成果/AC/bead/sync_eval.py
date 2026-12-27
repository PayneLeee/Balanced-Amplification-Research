"""Paired alignment check. Run after sync_dev.py."""
from timing import *
def cases(seed):
    rows=[]
    for tag,mode,file in [('old','async','results/dense_lock.csv'),('same','sync','results/dense_lock.csv'),('fit','sync','sync/dev_lock.csv')]:
        for r in pd.read_csv(file).itertuples():
            y=sim(seed,r.model,r.speed,r.gain,mode)
            rows.append(dict(**y,configuration=tag,budget=r.budget,split='paired' if seed<5000 else 'new'))
    return rows
def analysis(t):
    assert t[['cover','jerk500','jerk','rmse']].notna().all().all() and len(t)==128*18
    s=t.query('configuration=="old" and split=="paired"')
    old=pd.read_csv('results/high_test.csv').query('grid==25')
    for metric in ['cover','rmse','jerk500']:
        key=['budget','seed','model']
        assert np.allclose(s.set_index(key).sort_index()[metric],old.set_index(key).sort_index()[metric])
    a=t.groupby(['split','budget','configuration','model']).mean(numeric_only=True).reset_index()
    a.to_csv('sync/means.csv',index=False)
    print(a[['split','budget','configuration','model','speed','gain','cover','rmse','jerk','jerk500']].round(4).to_string(index=False))
    ix=np.random.default_rng(37201).integers(0,64,(20000,64))
    out=[]
    for (split,budget),g in t.groupby(['split','budget']):
        for metric in ('cover','rmse','jerk500','jerk','longest'):
            d=g.pivot(index='seed',columns=['configuration','model'],values=metric)
            assert len(d)==64 and d.notna().all().all()
            pairs=[((tag,'BA'),(tag,m)) for tag in ('old','same','fit') for m in ('EMA','IIR2')]
            pairs+=[((tag,m),('old',m)) for tag in ('same','fit') for m in ('BA','EMA','IIR2')]
            for left,right in pairs:
                v=d[left].values-d[right].values
                l,r=np.percentile(v[ix].mean(axis=1),[2.5,97.5])
                out.append(dict(split=split,budget=budget,metric=metric,comparison='.'.join(left)+'-'+'.'.join(right),delta=v.mean(),lo=l,hi=r,positive=(v>1.e-7).sum(),negative=(v< -1.e-7).sum()))
    u=pd.DataFrame(out)
    u.to_csv('sync/paired_ci.csv',index=False)
    print(u[(u.metric=='cover')&(u.budget==12)&(u.comparison.str.startswith('fit.BA-fit'))].round(4))
if __name__=='__main__':
    files=['sync/plan.md','sync/dev_lock.csv','results/dense_lock.csv','sync_dev.py','sync_eval.py','timing.py','bench.py','arm.py','sensor.py']
    cfg={f:sha(f) for f in files}
    Path('sync/manifest.json').write_text(json.dumps(cfg,indent=2))
    with ProcessPoolExecutor(max_workers=6) as pool:
        tests=[]
        for start in [4000,5000]:
            d=pd.DataFrame([z for part in pool.map(cases,range(start,start+64)) for z in part])
            tests.append(d);print('done',start,flush=True)
            d.to_csv('sync/set_%d.csv'%start,index=False)
    assert all(sha(f)==v for f,v in cfg.items())
    analysis(pd.concat(tests,ignore_index=True))
