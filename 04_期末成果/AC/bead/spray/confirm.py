"""Prospective independent replication. Same dev 0:16 only. Fresh validation 19200:19296.
Fixed geometry: line 20 rpm leading edge. Hold the one-sided mark-layout settings for changed pitch
and symmetric holes. Include rigid fits and compensated methods. Report planned three paired RMSE
intervals at 98.33% of the new cohort, other comparisons nominal 95%.
"""
from study import *
from optics.sector.spread import measure as measure_spread
import hashlib
from copy import copy
newseeds=range(19200,19296)
def expanded(s):
    p=job(s,'line',20,'sector')
    tables=[]
    for m in MAINS:
        if m=='EMA':par=[(b,0.,0.)for b in [.002,.005,.01,.015,.025,.03,.035,.045,.05,.055,.065]]
        elif m=='LP':
            par=[(b,z,0.) for b in np.geomspace(.5,60,28) for z in [.08,.18,.3,.5,.75,1.,2.,3.5,4.,5.,6.,8.,10.,16.,24.] if b*z<275]
        else:par=[(t,0.,0.)for t in [.65,.7,.8,.9,1.,1.2,1.5,1.8,2.,2.5,3.,4.]]
        tables.append(gridrow(p,m,par,gains=np.arange(41)*.05,azs=[90.]))
    d=pd.concat(tables);d['mode']='line';d['rpm']=20;d['plugin']='sector';d['scale']=1.
    return d
def lock_again(ex):
    g=pd.read_csv('results/mark_line_20_sector.csv.gz').query('az==90').copy()
    a=pd.concat(ex.map(expanded,range(16))).groupby(keys,as_index=False)[fields].mean()
    a.to_csv('results/expanded.csv.gz',index=False)
    g=pd.concat((a,g))
    r=choose(g)
    r.to_csv('results/expanded_lock.csv',index=False)
    print('locked',r[['name','b','z','gain','rms','jerk']].round(4).to_string(index=False),flush=True)
    files=['confirm.py','results/expanded_lock.csv','optics/sector/spread.py']
    Path('results/confirm_sha.json').write_text(json.dumps({f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}))
def confirm(seed):
    v=job(seed,'line',20,'sector');v.aim=AIM*rot(np.pi/2)
    w=copy(v);w.pos,w.flow,dx=measure_spread(v.c[::25],v.angle[::25],seed);w.obs=dx['points_mm']
    holes=copy(v);holes.flow=v.flow[:,:8];holes.obs=v.obs[:,:8]
    assert np.allclose(v.pos,w.pos,atol=.005,rtol=0.)
    a=pd.read_csv('results/expanded_lock.csv').set_index('name')
    rows=[]
    for k,p in [('cluster',v),('spread',w),('bolts',holes)]:
        cfg={}
        for m in MAINS+['Encoder','G_EMA','Contour','Rigid','Pos']:
            r=a.loc[m]
            cfg[m]=(m,dict(tau=r.b,z=r.z,gain=r.gain,gate=r.gate or 5.))
        if k=='cluster':
            cfg['Range']=setting('line',20,'sector',90,'equal')['Range']
            for m in ('Open','MeanSat','BA512','Energy'):
                cfg[m]=(m,cfg['BA16'][1])
            for m in MAINS:
                cfg[m+'_original']=setting('line',20,'sector',90,'equal')[m]
        else:cfg={j:cfg[j] for j in MAINS}
        cache={}
        for name,(method,kw) in cfg.items():
            key=method,tuple(kw.items())
            if key not in cache:cache[key]=sim(p,method,**kw)
            rows.append(dict(cache[key],name=name,pattern=k,flow_error=rms(p.flow[24:-1].mean(1)-np.diff(p.pos,axis=0,prepend=p.pos[:1])[24:-1]),**kw))
    return rows
def run():
    assert json.load(open('results/frozen.json'))==froze()
    with ProcessPoolExecutor(4) as pool:
        lock_again(pool)
        d=pd.DataFrame([x for u in pool.map(confirm,newseeds)for x in u])
    assert d.groupby(['pattern','name']).size().eq(len(newseeds)).all()
    assert np.isfinite(d[['rmse','ok20','jerk']].values).all()
    d.to_csv('results/replicate.csv',index=False)
    print(d.groupby(['pattern','name'])[['rmse','ok20','jerk','eff','flow_error']].mean().round(4).to_string(),flush=True)
if __name__=='__main__':run()
