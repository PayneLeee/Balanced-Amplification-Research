from held import *
def direct(u,tau,cap):
    n=u.shape[1]; W=8/n*(1+.8*np.einsum('nk,mk->nm',D(n),D(n)))
    a=np.zeros(n);b=a.copy();out=[];h=.05/20/tau
    def f(a,b,x):
        r=np.einsum('ij,j->i',W,a)-np.einsum('ij,j->i',1.05*W,b)
        return np.clip(r+x,0,cap)-a,np.clip(r+.25*x,0,cap)-b
    for v in u:
        for _ in range(20):
            aa,bb=f(a,b,v)
            aa,bb=f(a+h*.5*aa,b+h*.5*bb,v)
            a+=h*aa;b+=h*bb
        out.append(np.einsum('i,ij->j',a,D(n))*(4/n/3.0344818955335735))
    return np.stack(out)
def validate():
    b,pos,y,ext,ch=scenario('gain4',0)
    qa={}
    for n in [16,512]:
        u=ext['U' if n==16 else 'U512'][:16]*ext['scale']
        qa[f'max_direct_{n}']=float(np.max(abs(direct(u,TAU,CAP)-ring(u)[0])))
    f=Filter('Linear',TAU)
    v=np.array([f.step(x) for x in ext['mean']]);qa['max_linear']=float(np.max(abs(v-y['BA4'])))
    assert max(qa.values())<1e-10
    qa['cap_for_clip_px']=CLIP
    return qa
def summaries():
    t=pd.read_csv('results/test.csv')
    x=pd.read_csv('results/sensor.csv')
    assert (x.open_cap_pct==0).all()
    a=t.query('mode=="cap"').reset_index(drop=True);b=t.query('mode=="equal"').reset_index(drop=True)
    assert np.allclose(a[['cover','jerk500','rmse']],b[['cover','jerk500','rmse']])
    t=t[t['mode']!='equal'].copy()
    means=t.groupby(['case','mode','model']).mean(numeric_only=True).reset_index()
    means.to_csv('results/summary.csv',index=False)
    z=x.groupby('case').mean(numeric_only=True)
    for m in ['maxflow','frameerr_vs_512_xy_px','frameerr_vs_4_xy_px','open_vs_4_xy_px']:z['max_'+m]=x.groupby('case')[m].max()
    z.to_csv('results/sensor_stats.csv')
    ci=[]
    rng=np.random.default_rng(172221)
    ix=rng.integers(0,32,size=(20000,32))
    for (k,mode),q in t.groupby(['case','mode']):
        members={m:g.set_index('seed').sort_index() for m,g in q.groupby('model')}
        for m,h in members.items():
            if m=='BA16':continue
            for key in ['rmse','cover','jerk500','longest','in10','in20','in30']:
                delta=(members['BA16'][key]-h[key]).values
                lo,hi=np.percentile(delta[ix].mean(axis=1),[2.5,97.5])
                ci.append(dict(case=k,mode=mode,contrast='BA16-'+m,metric=key,diff=delta.mean(),lo=lo,hi=hi,positive=(delta>1.e-7).sum(),negative=(delta< -1.e-7).sum()))
    pd.DataFrame(ci).to_csv('results/paired.csv',index=False)
    qa=validate()
    qa.update(num_runs=len(t),test_seeds=t.seed.nunique(),max_tau_fraction=t.tau_ratio.max(),min_margin=t.margin.min(),max_height_dev_mm=t.maxheight.max(),max_500Hz_group_spread_pct=100*((means.query("mode=='cap'").groupby('case').jerk500.max()/means.query("mode=='cap'").groupby('case').jerk500.min()).max()-1))
    Path('results/checks.json').write_text(json.dumps(qa,indent=2));print(qa)
    jobs=[];ex=[]
    for (k,mode),q in t.groupby(['case','mode']):
        f=q.pivot(index='seed',columns='model',values=['rmse','cover','jerk500'])
        dist=(((f-f.mean())/f.std().replace(0.,1.))**2).sum(axis=1)
        s=int(dist.idxmin())
        ex.append(dict(case=k,mode=mode,seed=s))
        jobs.append((k,mode,s,q[q.seed==s].set_index('model')[['gain','rmse','cover','jerk500']].to_dict('index')))
    pd.DataFrame(ex).to_csv('results/exemplars.csv',index=False)
    print(pd.DataFrame(ex).to_string(index=False),flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(record,jobs))
def record(args):
    k,mode,s,config=args
    p=Path('examples')/f'{k}_{mode}_{s}'
    p.mkdir(exist_ok=True)
    for m,row in config.items():
        y=sim(k,s,m,row['gain'],p/f'{m}.npz')
        assert all(abs(row[col]-y[col])<1.e-8 for col in ['cover','rmse','jerk500'])
if __name__=='__main__':summaries()
