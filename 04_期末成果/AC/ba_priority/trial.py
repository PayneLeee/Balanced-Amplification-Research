import os,sys,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.optimize import brentq
import bench as b
from common7 import FrozenFilter,GAIN,DIR
from filters import Filter
from arm import control,setup,T
from functools import lru_cache
gaps={}
MOD=['BA','FNA','EMA','SNA','IIR2']
@lru_cache(256)
def obs(s,kind):
    board=b.path(kind,s);cam=b.measure(board[::25],s,.2)
    return board,cam
@lru_cache(128)
def signal(s,kind,m,setting):
    board,cam=obs(s,kind)
    u=cam['U']
    if m=='Pos':return np.zeros(len(u))
    f=FrozenFilter(m)
    if setting:
        if m=='BA':f.p=dict(f.p,tau=setting)
        if m=='EMA':f.p=dict(f.p,alpha=setting)
        if m=='IIR2':f.p=dict(f.p,omega=setting,zeta=1.1)
    y=np.array([f.step(w)@DIR/(4*(GAIN if m in ['BA','FNA','SNA'] else 1)) for w in u])
    if m in ['BA','FNA']:
        h=.05/20/.06
        filt=Filter('Linear',setting or .06) if m=='BA' else Filter('EMA',1-(1-h+h*h/2)**20)
        z=np.asarray([filt.step(w) for w in u@DIR/4])
        if m=="FNA":assert np.max(abs(z-y))<1.e-10,(m,np.max(abs(z-y)))
        if m=='BA':gaps[s,kind,m,setting]=float(np.max(np.linalg.norm(z-y,axis=1)))
    return y[:,0]*.001*cam['mm_per_px']
def sim(s,kind,m,v,g,save=None):
    board,cam=obs(s,kind)
    vel=signal(s,kind,m,v)
    r=control(cam['pos'],vel,g,.48,24.,ref=board,lag=0)
    sc=b.score(r,board)
    model=setup()[0];q=r['q']
    tau=np.max(abs(r['tau'])/model.actuator_ctrlrange[:,1]);mar=np.minimum(q-model.jnt_range[:,0],model.jnt_range[:,1]-q).min()
    assert tau<1 and mar>0 and sc['start']<400.05 and sc['finish']>579.95
    if save:
        np.savez_compressed(save,**r,board_y=board,pos=cam['pos'],U=cam['U'],disp=vel,kv=g,kp=.48,rate=24.,lag=0)
    return dict(seed=s,model=m,setting=v,gain=g,kind=kind,tau_ratio=tau,margin=mar,ba4_diff=gaps.get((s,kind,m,v),np.nan),**sc)
def dev(s):
    sets=[(m,0.) for m in MOD]+[(m,b.P[m][0]*2**((j-12)/12)) for m in ('BA','EMA','IIR2') for j in range(25)]
    z=sim(s,'weave','Pos',0.,0.)
    out=[]
    for m,v in sets:
        out.append(dict(z,model=m,setting=v))
        for g in (1.,2.):
            out.append(sim(s,'weave',m,v,g))
    return out
def fit(x):
    rows=[]
    for (m,v),grp in x.groupby(['model','setting']):
        def poly(k):
            a,b,c=np.polyfit([0.,1.,2.],grp.pivot(index='gain',columns='seed',values=k).values**2,2)
            return lambda g:np.sqrt(np.maximum(0.,(a*g+b)*g+c)).mean()
        rms=poly('rmse')
        for col,goal,label in [('jerk',1.,'main'),('jerk500',13.,'fast')]:
            if v and label=='fast':continue
            f=poly(col)
            if f(0.)<goal<f(2.):
                g=brentq(lambda t:f(t)-goal,0.,2.)
            elif v:continue
            else:raise ValueError((m,v,col,f(0),f(2)))
            rows.append(dict(model=m,setting=v,phase=label if not v else 'tuned',gain=g,dev_rms=rms(g),dev_jerk=f(g)))
    df=pd.DataFrame(rows);df.to_csv('candidates.csv',index=False)
    best=df.loc[df.groupby(['model','phase']).dev_rms.idxmin()].copy()
    main=best.query("phase=='main'")
    return pd.concat([best,main.assign(gain=1.,phase='fixed',dev_rms=np.nan,dev_jerk=np.nan),main.assign(phase='drift'),pd.DataFrame([dict(model='Pos',phase='fixed',setting=0.,gain=0.)])],ignore_index=True)
def run(s):
    return [dict(sim(s,'drift' if r.phase=='drift' else 'weave',r.model,r.setting,r.gain,('runs/%d_%s.npz'%(s,r.model)) if r.phase=='main' else None),phase=r.phase) for r in pd.read_csv('locked.csv',float_precision='round_trip').itertuples()]
def analyze(d):
    av=d.groupby(['phase','model'])[['cover','rmse','longest','jerk','jerk500','in10','gain','early','late']].mean()
    av.to_csv('means.csv');print(av.round(4).to_string(),flush=True)
    pp=[]
    ix=np.random.default_rng(68100).integers(64,size=(20000,64))
    for k,u in d.groupby('phase'):
        for z in ('cover','rmse','longest','jerk','jerk500','in10'):
            p=u.pivot(index='seed',columns='model',values=z)
            assert len(p)==64 and p.notna().all().all()
            for m in p:
                if m=='BA':continue
                t=(p.BA-p[m]).values
                a=1.25 if k=='main' and z=='cover' and m in ('FNA','EMA') else 2.5
                lo,hi=np.percentile(t[ix].mean(axis=1),[a,100-a])
                pp.append([k,m,z,t.mean(),100-2*a,lo,hi,(t>1.e-7).sum(),(t<-1.e-7).sum()])
    ci=pd.DataFrame(pp,columns=['phase','control','metric','ba_minus_control','level','lo','hi','plus','minus'])
    ci.to_csv('paired.csv',index=False);print(ci.query("metric=='cover'").round(4).to_string())
    sub=d[(d.phase=='main')&d.model.isin(['BA','EMA','FNA'])]
    z=sub.pivot(index='seed',columns='model',values=['cover','jerk','rmse'])
    pick=(((z-z.mean())/z.std())**2).sum(axis=1).idxmin()
    Path('example.txt').write_text(str(pick));print('example',pick)
def sha(s):return hashlib.sha256(Path(s).read_bytes()).hexdigest()
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='review':
        analyze(pd.read_csv('test.csv'));sys.exit(0)
    Path('runs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        x=pd.DataFrame([r for h in pool.map(dev,range(16)) for r in h])
        x.to_csv('dev.csv',index=False)
        sel=fit(x);sel.to_csv('locked.csv',index=False)
        print(sel.to_string(),flush=True)
        lock={p:sha(p) for p in ['protocol.md','trial.py','locked.csv','../bead/bench.py','../bead/arm.py','../bead/sensor.py','../engineering/common7.py','../engineering/locked_params_v2_1.json']}
        Path('manifest.json').write_text(json.dumps(lock,indent=2))
        d=pd.DataFrame([r for h in pool.map(run,range(68100,68164)) for r in h])
    assert all(sha(k)==v for k,v in lock.items())
    d.to_csv('test.csv',index=False);analyze(d)
