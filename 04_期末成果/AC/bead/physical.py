from timing import *
def check(s):
    cfg=pd.concat([pd.read_csv('results/high_lock.csv').assign(grid=7),pd.read_csv('results/dense_lock.csv').assign(grid=25)])
    out=[];cache={}
    for u in cfg.itertuples():
        key=(u.model,u.speed,u.gain)
        save=f'out/high/{s}_{u.model}.npz' if u.budget==12 and u.grid==25 else None
        if save or key not in cache:cache[key]=sim(s,*key,'async',save=save)
        out.append(dict(**cache[key],grid=u.grid,budget=u.budget))
    return out
def summarize(d):
    mean=d.groupby(['grid','budget','model']).mean(numeric_only=True).reset_index()
    mean.to_csv('results/high_summary.csv',index=False)
    ix=np.random.default_rng(411087).integers(0,64,(20000,64)); out=[]
    for (grid,budget),u in d.groupby(['grid','budget']):
        for m in ('EMA','IIR2'):
            for k in ('cover','rmse','jerk','jerk500','longest','flowdev','in10'):
                z=u.pivot(index='seed',columns='model',values=k)
                assert len(z)==64 and z.notna().all().all()
                x=(z.BA-z[m]).values;lo,hi=np.percentile(x[ix].mean(axis=1),[2.5,97.5])
                out.append(dict(grid=grid,budget=budget,contrast='BA-'+m,metric=k,diff=x.mean(),lo=lo,hi=hi,positive=(x>1.e-7).sum(),negative=(x<-1.e-7).sum()))
    ci=pd.DataFrame(out);ci.to_csv('results/high_paired.csv',index=False)
    print(mean.query('grid==25 or budget==12')[['grid','budget','model','speed','gain','jerk','jerk500','rmse','cover','in10']].round(4).to_string(index=False))
    print(ci.query('grid==25 and budget==12 and metric in ("cover","rmse","in10")').round(4).to_string(index=False))
    print(mean.pivot(index=['grid','budget'],columns='model',values='cover').round(2))
    print('unique physical conditions',len(d.drop_duplicates(['seed','model','speed','gain'])))
if __name__=='__main__':
    Path('out/high').mkdir(parents=True,exist_ok=True)
    lock={p:sha(p) for p in ['physical.md','physical.py','fullrate.py','dense.py','results/high_lock.csv','results/dense_lock.csv','timing.py','arm.py','bench.py','sensor.py']}
    Path('results/high_manifest.json').write_text(json.dumps(lock,indent=2))
    with ProcessPoolExecutor(max_workers=6) as pool:
        a=pd.DataFrame([r for cc in pool.map(check,range(4000,4064)) for r in cc])
    assert len(a)==1728
    a.to_csv('results/high_test.csv',index=False)
    assert all(sha(p)==h for p,h in lock.items())
    summarize(a)
