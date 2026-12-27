"""Equally delayed camera channels. All lengths in m until scoring, local vectors pixels per frame."""
import ctypes as c
import os,sys,hashlib
from pathlib import Path
import numpy as np, pandas as pd, cv2
from functools import lru_cache
from bench import control,setup,score,P,T,Filter,DIR,SUB,rms,path
import sensor
from extract_flow import extract_flow
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
LIB=c.CDLL(str(HERE/'ring.so'))
ARR=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
LIB.ring.argtypes=[c.c_int,c.c_int,c.c_double,c.c_double,ARR,ARR,ARR,ARR]
LIB.four.argtypes=[c.c_int,c.c_double,ARR,ARR]
LIB.ring.restype=LIB.four.restype=None
TAU=.072
CAP=10.
KP=.48
MODELS=('EMA','IIR2','BA4','BA16_open','BA16','BA512','BA4_clip','IIR2_clip','BA4_median')
KINDS=('normal','speed','gain4','turn','local')
TEST=range(7100,7132)
DEV=range(16)
assert P['BA'][0]==TAU
@lru_cache(None)
def D(n):
    t=np.arange(n)*2*np.pi/n
    return np.ascontiguousarray(np.stack([np.cos(t),np.sin(t)],1))
def encode(vec,n):
    a=np.concatenate(vec)
    edges=np.r_[0,np.cumsum([len(z) for z in vec])]
    v=np.maximum(np.einsum('ij,nj->in',a,D(n)),0.)
    return np.add.reduceat(v,edges[:-1],axis=0)/np.diff(edges)[:,None]
def ring(u,cap=CAP):
    f,n=u.shape
    out=np.zeros((f,2)); diag=np.zeros_like(out)
    LIB.ring(n,f,TAU,cap,D(n),np.ascontiguousarray(u),out,diag)
    return out,diag
def four(v):
    out=np.empty((len(v),2));LIB.four(len(v),TAU,np.ascontiguousarray(v),out)
    return out
def onset():
    # Direction x at 1 px/frame, solve static open 16-direction field.
    u=np.maximum(D(16)[:,0],0.)
    W=8/16*(1+.8*np.einsum('ni,ki->nk',D(16),D(16)))
    r=np.linalg.solve(np.eye(16)+.05*W,.7375*np.einsum('ij,j->i',W,u))
    return CAP/(r+u).max()
CLIP=onset()
def radial_clip(x):
    return x*np.minimum(1.,CLIP/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12))
def board(kind,s):
    if kind in ('normal','gain4','local'):return path('weave',s)
    if kind=='speed':return 2*path('weave',s)
    if kind=='turn':
        r=np.random.default_rng([int(s),7135])
        a,b,c=r.uniform(-np.pi,np.pi,3)
        return .001*(r.uniform(7,10)*np.sin(4*np.pi*r.uniform(.39,.57)*T+a)+1.4*np.sin(2*np.pi*.29*T+b))
    raise ValueError(kind)
@lru_cache(maxsize=12)
def scenario(kind,s):
    b=board(kind,s)
    cam=sensor.measure(b[::SUB],s,.2,return_frames=True)
    vec,raw=extract_flow(cam['frames'])
    assert np.array_equal(raw['U'],cam['U']) and np.array_equal(raw['pos'],cam['pos'])
    scale=4. if kind=='gain4' else 1.
    faults=np.zeros(len(vec),dtype=int)
    if kind=='local':
        # One frame per second, random within each second. A coherent wrong correspondence
        # of 30 pixels affects 1/3 of local vectors; the independently matched position is untouched.
        r=np.random.default_rng([int(s),127374])
        for start in range(0,len(vec)-1,20):
            j=start+1+int(r.integers(0,20))
            idx=r.choice(len(vec[j]),size=int(np.rint(len(vec[j])/3)),replace=False)
            theta=r.uniform(-np.pi,np.pi)
            vec[j][idx]+=30*np.array([np.cos(theta),np.sin(theta)])
            faults[j]=len(idx)
    u=encode(vec,16);v=encode(vec,512);mean=np.array([q.mean(0) for q in vec])
    if kind!='local':assert np.max(abs(u-cam['U']))<1.e-12
    for x,n in [(u,16),(v,512)]:
        assert np.max(np.abs(np.einsum('ij,jk->ik',x,D(n))*(4/n)-mean))<1.e-10
    y={};diag={}
    y['BA4']=four(mean*scale)
    med=np.stack([np.median(vv,axis=0) for vv in vec]);y['BA4_median']=four(med*scale)
    for m in ('EMA','IIR2'):
        f=Filter(m,*P[m]); y[m]=np.array([f.step(z) for z in mean*scale])
    for m,x,cap in [('BA16',u,CAP),('BA16_open',u,1.e100),('BA512',v,CAP)]:
        y[m],diag[m]=ring(x*scale,cap)
    for m in ('BA4','IIR2'):y[m+'_clip']=radial_clip(y[m])
    y['Pos']=np.zeros_like(mean)
    y={m:a/scale for m,a in y.items()}
    extra=dict(U=u,U512=v,mean=mean,med=med,scale=scale,flow_fault_counts=faults,diag16=diag['BA16'],diag512=diag['BA512'],rawU=cam['U'])
    d=diag['BA16'][20:-1]
    details=dict(case=kind,seed=s,maxflow=np.linalg.norm(mean*scale,axis=1).max(),ncap=(d[:,1]>0).sum(),cap_pct=np.mean(d[:,1]>0)*100,cap_count_pct=100*d[:,1].mean()/(16*2*20*2),cap512_pct=np.mean(diag['BA512'][20:-1,1]>0)*100,rect_pct=np.mean(d[:,0]>0)*100,open_cap_pct=np.mean(diag['BA16_open'][20:-1,1]>0)*100,
        frameerr_vs_open_xy_px=np.linalg.norm(y['BA16']-y['BA16_open'],axis=1).max(),frameerr_vs_4_xy_px=np.linalg.norm(y['BA16']-y['BA4'],axis=1).max(),open_vs_4_xy_px=np.linalg.norm(y['BA16_open']-y['BA4'],axis=1).max(),frameerr_vs_512_xy_px=np.linalg.norm(y['BA16']-y['BA512'],axis=1).max(),
        frameerr_512_x_mm=rms((y['BA16']-y['BA512'])[20:-1,0])*cam['mm_per_px'],frameerr_4_x_mm=rms((y['BA16']-y['BA4'])[20:-1,0])*cam['mm_per_px'])
    return b,cam['pos'],y,extra,details
def sim(kind,s,m,g=1.,save=None):
    b,pos,y,extra,details=scenario(kind,s)
    disp=y[m][:,0]*sensor.MM_PER_PX*.001
    r=control(pos,disp,g,KP,24.,ref=b,lag=0)
    d=score(r,b)
    model=setup()[0];q=r['q'];tau=np.max(abs(r['tau'])/model.actuator_ctrlrange[:,1]);mar=np.minimum(q-model.jnt_range[:,0],model.jnt_range[:,1]-q).min()
    assert tau<1 and mar>0 and d['start']<400.05 and d['finish']>579.95,(kind,s,m,g,tau,mar)
    if save:np.savez_compressed(save,**r,board_y=b,pos=pos,disp=disp,kv=g,kp=KP,rate=24.,lag=0,**extra)
    return dict(case=kind,seed=s,model=m,gain=g,kp=KP,lag=0,tau_ratio=tau,margin=mar,**d)
