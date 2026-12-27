"""Sensitivity of result to layout-specific recalibration and alternative plume widths."""
from confirm import *
from stats import compare
def sec(seed):
    p=job(seed,'line',20,'sector');p.aim=AIM*rot(np.pi/2)
    p.pos,p.flow,d=measure_spread(p.c[::25],p.angle[::25],seed)
    p.obs=d['points_mm']
    return p
def widepar(m):
    if m=='EMA':ext=[(b,0.,0.)for b in [.002,.005,.01,.015,.025,.03,.035,.045,.05,.055,.065]]
    elif m=='LP':ext=[(b,z,0.) for b in np.geomspace(.5,60,28) for z in [.08,.18,.3,.5,.75,1.,2.,3.5,4.,5.,6.,8.,10.,16.,24.] if b*z<275]
    elif m in ['BA4','BA16']:ext=[(t,0.,0.)for t in [.65,.7,.8,.9,1.,1.2,1.5,1.8,2.,2.5,3.,4.]]
    else:ext=[]
    return params(m,True)+ext
def sweep(s):
    p=sec(s)
    u=pd.concat([gridrow(p,m,widepar(m),gains=np.arange(41)*.05,azs=[90.])for m in MAINS+['Pos']])
    u['mode']='line';u['plugin']='spread';u['scale']=1.;u['rpm']=20
    return u
def one(s):
    out=[]
    for label in ['spread_new','cluster']:
        if label=='spread_new':p=sec(s)
        else:p=job(s,'line',20,'sector');p.aim=AIM*rot(np.pi/2)
        z=pd.read_csv('results/'+('spread_lock' if label=='spread_new' else 'expanded_lock')+'.csv').set_index('name')
        for m in MAINS:
            r=z.loc[m];y,diag=est_motion(p,m,gain=r.gain,tau=r.b,z=r.z)
            a=dynamics(p,y)
            if label=='spread_new':
                out.append(dict(seed=s,pattern=label,name=m,**evaluate(p,a)))
            else:
                loc=local_hit(p,a['hit'])
                for w in [9.,10.5,12.]:
                    # Same target and nominal aim, flow independently normalized at the ideal pose for each width.
                    qty=dose(w)
                    H,rr=coating(loc,48,240,4,width=w,qty=qty)
                    vals=metrics(H,rr);vals['eff']*=Q/qty
                    out.append(dict(seed=s,pattern='sigma'+str(w),name=m,**vals))
    return out
def run():
    with ProcessPoolExecutor(4) as pool:
        d=pd.concat(pool.map(sweep,range(16)))
        lock=choose(d);lock.to_csv('results/spread_lock.csv',index=False)
        d=pd.DataFrame([r for a in pool.map(one,newseeds) for r in a])
        d.to_csv('results/robust.csv',index=False)
        pair=compare(d,['pattern'],['rmse','ok20'])
        pair.to_csv('results/robust_delta.csv',index=False)
        u=d.groupby(['pattern','name'])[['rmse','ok20','eff','jerk']].mean()
        u.to_csv('results/robust_summary.csv')
        print(u.round(4))
if __name__=='__main__':run()
