from tune import *
from functools import lru_cache
def job(seed,kind,rate,plugin='image',**kw):
    if plugin!='sector':return sample(seed,kind,rate,plugin,**kw)
    from optics.sector import measure
    p=center_motion(seed,kind,rate,**kw)
    p.pos,p.flow,p.diag=measure(p.c[::25],p.angle[::25],seed,jitter_mm=kw.get('jitter',.10))
    p.obs=p.diag['points_mm']
    ct=np.cos(p.angle[0]);st=np.sin(p.angle[0]);p.local=(p.obs[0]-p.pos[0])@np.array([[ct,-st],[st,ct]])
    return p
def experiment(key):
    kind,rpm,plugin,seed,wide=key
    p=job(seed,kind,rpm,plugin)
    # Deliberately include conventional baselines given access to rigid geometry, mark dispersion, or a chain encoder.
    methods=['Pos','Encoder','BA4','BA16','EMA','LP','G_EMA','Rigid','Contour']
    if wide==2:methods=['Pos','Encoder','BA4','BA16','EMA','LP']
    tables=[]
    for m in methods:
        if m=='G_EMA':
            par=[(b,0.,z) for b in [.025,.05,.08,.125,.16,.22,.29,.4,.5,.65,.8,1.] for z in (2.,4.,6.,8.,10.,15.,20.,30.,60.)]
        else:par=params(m,wide>0)
        tables.append(gridrow(p,m,par,gains=np.arange(41)*.05))
    for c in [5.,7.5,15.,20.,30.,40.]:
        a=gridrow(p,'BA16',params('BA16'),cap=c,gains=np.arange(41)*.05)
        a['gate']=c;a['name']='Adaptive'
        tables.append(a)
    d=pd.concat(tables)
    d['mode']=kind;d['rpm']=rpm;d['plugin']=plugin;d['scale']=1.
    assert np.isfinite(d[fields].values).all()
    return d
def fit(a):
    chunks=[]
    for f in [1.1,1.2,1.5,100]:
        b=choose(a,factor=f)
        b['factor']=f;chunks.append(b)
    return pd.concat(chunks)
def run_grid(joblist,n=16,wide=1,prefix='recipe'):
    t0=monotonic();ds=[]
    with ProcessPoolExecutor(5) as pool:
        for k,r,plug in joblist:
            u=pd.concat(pool.map(experiment,[(k,r,plug,s,wide) for s in range(n)]))
            # Save per-grid aggregate only. No use of test trajectories.
            a=u.groupby(keys,as_index=False,sort=False)[fields].mean()
            a.to_csv('results/%s_%s_%02d_%s.csv.gz'%(prefix,k,r,plug),index=False)
            ds.append(a);print(k,r,plug,round(monotonic()-t0,2),flush=True)
            print(fit(a).query("factor==1.2").pivot(index='az',columns='name',values='rms').round(3).to_string(),flush=True)
    x=pd.concat(ds);b=fit(x)
    b.to_csv('results/'+prefix+'_lock.csv',index=False)
    return b
if __name__=='__main__':run_grid([(k,r,'image') for k,r in [('line',40),('line',20),('start',20),('continuous',40),('index',40),('start',40)]])
