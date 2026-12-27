from timing import *
from heldout import choose
def trial(s):
    cfg=pd.read_csv('results/timing_lock.csv')
    rows=[];cache={}
    for u in cfg.itertuples():
        save=f'out/timing/{s}_{u.model}.npz' if u.mode=='async' and u.budget==.9 and u.selection=='frozen' else None
        key=(u.model,u.speed,u.gain,u.mode)
        if save or key not in cache:
            cache[key]=sim(s,*key,save=save)
        rows.append(dict(**cache[key],budget=u.budget,selection=u.selection))
    return rows
def analyze(a):
    idx=['mode','budget','selection']
    mean=a.groupby([*idx,'model']).mean(numeric_only=True).reset_index()
    mean.to_csv('results/time_summary.csv',index=False)
    b=a[(a['mode']=='async')&(a.budget==.9)&(a.selection=='frozen')]
    z=b.pivot(index='seed',columns='model',values=['cover','rmse','jerk'])
    rep=(((z-z.mean())/z.std())**2).sum(axis=1)
    s=int(rep.idxmin());print('example',s)
    Path('results/timing_example.txt').write_text(str(s))
    r=np.random.default_rng(304113);ix=r.integers(0,64,(20000,64))
    out=[]
    for (mode,budget,sel),u in a.groupby(idx):
        for m in ('EMA','IIR2'):
            for k in ('cover','rmse','jerk','jerk500','longest','flowdev'):
                z=u.pivot(index='seed',columns='model',values=k)
                assert len(z)==64 and z.notna().all().all()
                x=(z.BA-z[m]).values
                alpha=1.25 if mode=='async' and budget==.9 and sel=='frozen' and k=='cover' else 2.5
                lo,hi=np.percentile(x[ix].mean(axis=1),[alpha,100-alpha])
                out.append(dict(mode=mode,budget=budget,selection=sel,contrast='BA-'+m,metric=k,diff=x.mean(),lo=lo,hi=hi,confidence=100-2*alpha,positive=(x>1.e-7).sum(),negative=(x<-1.e-7).sum()))
    ci=pd.DataFrame(out);ci.to_csv('results/time_paired.csv',index=False)
    print(mean[mean.budget==.9][['mode','selection','model','speed','gain','jerk','jerk500','rmse','cover','longest']].round(4).to_string(index=False))
    print(ci[(ci.budget==.9)&(ci.metric=='cover')].round(3).to_string(index=False))
    print(mean[mean['mode']=='async'].pivot(index=['selection','budget'],columns='model',values='cover').round(1))
    print('physical simulations',len(a.drop_duplicates(['seed','model','speed','gain','mode'])))
if __name__=='__main__':
    Path('out/timing').mkdir(parents=True,exist_ok=True)
    lock={p:sha(p) for p in ['timing.md','timing.py','test_timing.py','results/timing_lock.csv','arm.py','bench.py','sensor.py']}
    Path('results/time_manifest.json').write_text(json.dumps(lock,indent=2))
    with ProcessPoolExecutor(max_workers=6) as pool:
        a=pd.DataFrame([r for cc in pool.map(trial,range(3000,3064)) for r in cc])
    assert len(a)==2688
    a.to_csv('results/time_test.csv',index=False)
    assert all(sha(p)==h for p,h in lock.items())
    analyze(a)
