"""Position feedback and optical flow delivered on different frames. Additional study."""
from calibrate import *
from tune import points
from scipy.optimize import minimize_scalar
from heldout import sha
def sim(s,m,v,g,mode='async',save=None):
    b,c,p=scenario('weave',s,.2)
    disp=variant('weave',s,.2,m,v)
    if mode=='both':disp=np.r_[0.,disp[:-1]]
    lag=0 if mode=='sync' else 1
    r=control(c['pos'],disp,g,KP,24.,ref=b,lag=lag)
    st=score(r,b)
    model=setup()[0]; q=r['q']
    tau=np.max(abs(r['tau'])/model.actuator_ctrlrange[:,1]);mar=np.minimum(q-model.jnt_range[:,0],model.jnt_range[:,1]-q).min()
    assert tau<1 and mar>0 and st['start']<400.05 and st['finish']>579.95
    if save:np.savez_compressed(save,**r,board_y=b,pos=c['pos'],U=c['U'],disp=disp,kv=g,kp=KP,rate=24.,lag=lag)
    return dict(seed=s,model=m,speed=v,gain=g,mode=mode,tau=tau,margin=mar,**st)
def fit_seed(s):
    rows=[]
    for mode in ['async','sync','both']:
        base=sim(s,'BA',.072,0,mode)
        for m in MODELS[1:]:
            for v in (points(m) if mode=='async' else P[m][:1]):
                rows.append(dict(base,model=m,speed=v))
                for g in [1.,2.]:
                    rows.append(sim(s,m,v,g,mode))
    return rows
def lock(d):
    out=[]
    for (mode,m,v),u in d.groupby(['mode','model','speed']):
        def poly(k):
            a,b,c=np.polyfit([0.,1.,2.],u.pivot(index='gain',columns='seed',values=k).values**2,2)
            return lambda x:np.mean(np.sqrt(np.maximum(0.,(a*x+b)*x+c)))
        j=poly('jerk');r=poly('rmse')
        best=minimize_scalar(r,bounds=(0.,2.),method='bounded').x
        for budget in ([.8,.85,.9,.95,1.,1.1] if mode=='async' else [.9]):
            g=best if j(best)<=budget else brentq(lambda x:j(x)-budget,0.,best)
            out.append(dict(mode=mode,model=m,speed=v,budget=budget,gain=g,rmse=r(g),jerk=j(g),frozen=np.isclose(v,P[m][0])))
    a=pd.DataFrame(out)
    a.to_csv('results/timing_candidates.csv',index=False)
    orig=a[a.frozen].copy();orig['selection']='frozen'
    tuned=a.query("mode=='async'");tuned=tuned.loc[tuned.groupby(['model','budget']).rmse.idxmin()].copy();tuned['selection']='tuned'
    combo=pd.concat([orig,tuned],ignore_index=True)
    combo.to_csv('results/timing_lock.csv',index=False)
    print(combo.query('budget==.90').round(4).to_string(index=False))
    return combo
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        d=pd.DataFrame([r for cc in pool.map(fit_seed,DEV) for r in cc])
        d.to_csv('results/timing_dev.csv',index=False)
    lock(d)
