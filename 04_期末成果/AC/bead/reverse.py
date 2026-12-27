from calibrate import *
from heldout import sha
def work(pair):
    s,configs=pair
    out=[]
    for group,settings in configs.items():
        for m in MODELS[1:]:
            g,kp=settings[m]
            r=run('weave',s,.2,m,g,kp,save=f'out/reverse/{s}_{m}.npz' if group=='r110' else None)
            out.append(dict(phase=group,**r))
    return out
def fix():
    a=pd.read_csv('results/calib.csv')
    configs={}
    for target in (1.10,1.05,1.20):
        cfg={}
        for m in MODELS[1:]:
            u=a[a.model==m]
            z=PchipInterpolator(u.x,u.rmse)
            root=brentq(lambda x:z(x)-target,0.,u.loc[u.rmse.idxmin(),'x'])
            cfg[m]=[root,KP]
        configs['r%03d'%int(round(target*100))]=cfg
    w=json.load(open('results/lock.json'))
    for group in ('b10','fixed'):configs[group]={m:w[group][m] for m in MODELS[1:]}
    Path('results/reverse_lock.json').write_text(json.dumps(configs,indent=2))
    return configs
def summarize(d):
    rng=np.random.default_rng(21539);ix=rng.integers(0,64,size=(20000,64))
    out=[]
    for group,u in d.groupby('phase'):
        for m in ('EMA','IIR2'):
            for v in ['rmse','cover','jerk','jerk500','cmd_jerk','longest','flowdev']:
                z=u.pivot(index='seed',columns='model',values=v)
                assert len(z)==64 and z.notna().all().all()
                a,b=z.BA.values,z[m].values
                delta=a-b
                lo,hi=np.percentile(delta[ix].mean(axis=1),[2.5,97.5])
                out.append(dict(phase=group,contrast='BA-'+m,metric=v,BA=a.mean(),other=b.mean(),diff=delta.mean(),lo=lo,hi=hi,rel_pct=100*(a.mean()/b.mean()-1),pos=(delta>1e-7).sum(),neg=(delta< -1.e-7).sum()))
    df=pd.DataFrame(out)
    df.to_csv('results/reverse_paired.csv',index=False)
    d.groupby(['phase','model']).mean(numeric_only=True).reset_index().to_csv('results/reverse_summary.csv',index=False)
    print(df.query('contrast=="BA-EMA" and metric in ("rmse","jerk","jerk500","cover")').round(5).to_string(index=False))
if __name__=='__main__':
    Path('out/reverse').mkdir(parents=True,exist_ok=True)
    cfg=fix()
    lock={p:sha(p) for p in ['reverse.py','reverse.md','results/reverse_lock.json','results/calib.csv','results/lock.json','arm.py','bench.py','sensor.py']}
    Path('results/reverse_manifest.json').write_text(json.dumps(lock,indent=2))
    with ProcessPoolExecutor(max_workers=6) as pool:
        d=pd.DataFrame([x for out in pool.map(work,[(s,cfg) for s in range(2000,2064)]) for x in out])
    assert len(d)==960 and d.margin.min()>0 and d.tau_ratio.max()<1 and d.start.max()<400.05 and d.finish.min()>579.95
    assert all(sha(p)==h for p,h in lock.items())
    d.to_csv('results/reverse.csv',index=False)
    summarize(d)
