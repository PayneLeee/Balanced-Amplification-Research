"""Causal motion-estimator comparisons in a noncontact, fixed-flow straight bead pass."""
from pathlib import Path
import json,os,sys
from functools import lru_cache
import numpy as np
from arm import control,setup,BASE,T,SUB,F,DT
from sensor import measure
from common7 import DIR,FrozenFilter,GAIN
from filters import Filter
P=json.loads(next(p for p in [BASE/'params.json',BASE.parent/'engineering/params.json'] if p.exists()).read_text())
MODELS=['Pos','EMA','BA','IIR2']
def path(kind,seed):
    r=np.random.default_rng([int(seed),7135])
    a,b,c=r.uniform(-np.pi,np.pi,3)
    t=T
    if kind=='fixed':y=np.zeros_like(t)
    if kind=='drift':
        y=r.uniform(7,10)*np.sin(2*np.pi*r.uniform(.105,.165)*t+a)+1.4*np.sin(2*np.pi*.29*t+b)
    if kind=='weave':
        y=r.uniform(7,10)*np.sin(2*np.pi*r.uniform(.39,.57)*t+a)+1.4*np.sin(2*np.pi*.29*t+b)
    if kind=='adjust':
        # Intermittent lateral correction of a fixture on a slide, smooth start and stop.
        y=1.4*np.sin(2*np.pi*.29*t+b)+2*np.sin(2*np.pi*.13*t+c)
        sign=r.choice([-1,1])
        prev=0.
        start=-.87+r.uniform(0,.55)
        while start<6:
            dest=sign*r.uniform(2.,5.)
            dur=r.uniform(.34,.62)
            u=np.clip((t-start)/dur,0,1)
            y+=(dest-prev)*u**3*(10-15*u+6*u**2)
            prev=dest;sign=-sign;start+=dur+r.uniform(.24,.78)
    return .001*y
@lru_cache(256)
def scenario(kind,seed,jitter):
    board=path(kind,seed)
    cam=measure(board[::SUB],seed,jitter)
    U=cam['U']; scale=cam['mm_per_px']*.001
    z=U@DIR/4
    mats={k:Filter('Linear' if k=='BA' else k,*P[k]) for k in MODELS if k!='Pos'}
    pred={k:np.array([f.step(u) for u in z])[:,0]*scale for k,f in mats.items()}
    pred['Pos']=0*z[:,0]
    return board,cam,pred
@lru_cache(256)
def variant(kind,seed,jitter,model,tune):
    board,cam,pred=scenario(kind,seed,jitter)
    scale=cam['mm_per_px']*.001
    f=Filter('Linear' if model=='BA' else model,tune,P[model][1])
    return np.array([f.step(u) for u in cam['U']@DIR/4])[:,0]*scale
def check_full(U):
    f=FrozenFilter('BA');f.p=dict(f.p,tau=P['BA'][0]);v=Filter('Linear',*P['BA'])
    x=np.array([f.step(u)@DIR/(4*GAIN) for u in U])
    y=np.array([v.step(u@DIR/4) for u in U])
    return float(abs(y-x).max())
def rms(x):return np.sqrt(np.mean(np.asarray(x)**2))
def score(r,board,width=1.5):
    sl=slice(500,None)
    tip=r['tip'][sl]*1000; lat=tip[:,1]-board[sl]*1000
    # Evaluate per 0.1 mm of the nominal bead. Segment centres.
    x=tip[:,0]; assert (np.diff(x)>0).all()
    err=np.interp(400+(np.arange(1800)+.5)*.1,x,lat)
    outside=abs(err)>width
    edges=np.diff(np.r_[0,outside,0])
    longest=.1*max(np.where(edges<0)[0]-np.where(edges>0)[0],default=0)
    # Actual path in workpiece coordinates; nominal flow per unit length = Q/30 mm/s.
    vel=np.diff(np.column_stack((x,lat)),axis=0)/DT
    relspeed=np.linalg.norm(vel,axis=1)
    vel_r=rms(30/relspeed-1)*100
    jerk=rms(np.linalg.norm(np.diff(tip[::SUB,:],n=3,axis=0)*.001/F**3,axis=1))
    cmd_jerk=rms(np.diff(r['cmd'][20:],n=2)/F**2)
    turn=np.flatnonzero(np.diff(np.sign(np.diff(board))))+1
    age=T[500:]-T[np.r_[0,turn]][np.searchsorted(turn,np.arange(500,len(T)),side='right')]
    early=(age<=.5)&(T[500:]>=T[turn[0]]) if len(turn) else np.zeros_like(age,bool)
    dyn=dict(early=rms(lat[early]) if early.any() else np.nan,late=rms(lat[~early]) if (~early).any() else np.nan)
    return dict(**dyn,rmse=rms(err),bias=err.mean(),p95=np.quantile(abs(err),.95),cover=100*(1-outside.mean()),longest=longest,jerk=jerk,jerk500=rms(np.linalg.norm(np.diff(tip,n=3,axis=0)*.001/DT**3,axis=1)),cmd_jerk=cmd_jerk,
      flowdev=vel_r,length=np.sum(relspeed)*DT,maxheight=max(abs(tip[:,2]-103)),start=x[0],finish=x[-1],
      **{'in%02d'%i:100*np.mean(abs(err)<=i/10) for i in (5,10,15,20,25,30,40,50)})
def run(kind,seed,jitter,model,gain=1.,kp=.32,rate=24.,save=None,lag=0,tune=None):
    board,cam,pred=scenario(kind,seed,jitter)
    disp=pred[model] if tune is None else variant(kind,seed,jitter,model,tune)
    r=control(cam['pos'],disp,gain,kp,rate,lag=lag,ref=board)
    st=score(r,board)
    m=setup()[0]
    tau_ratio=np.max(abs(r['tau'])/m.actuator_ctrlrange[:,1])
    q=r['q']; margin=np.minimum(q-m.jnt_range[:,0],m.jnt_range[:,1]-q).min()
    if save:
        np.savez_compressed(save,**r,board_y=board,disp=disp,pos=cam['pos'],U=cam['U'],kv=gain,kp=kp,lag=lag,rate=rate)
    return dict(kind=kind,tune=tune,seed=seed,jitter=jitter,model=model,gain=gain,kp=kp,lag=lag,rate=rate,tau_ratio=tau_ratio,margin=margin,**st)
if __name__=='__main__':
 import pandas as pd
 out=[]
 for k in ['fixed','drift','weave','adjust']:
    for f in MODELS:
      out.append(run(k,0,.2,f,0 if f=='Pos' else 1,save=f'out/pilot_{k}_{f}.npz'))
 print(pd.DataFrame(out)[['kind','model','rmse','cover','jerk','longest','flowdev','tau_ratio','margin']].round(3).to_string(index=False))
