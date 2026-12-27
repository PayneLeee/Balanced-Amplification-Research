"""Refit time parameter AND compensation on 16 dev parts, evaluate on 64 fresh parts."""
from pathlib import Path
import sys,os
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
out=Path(__file__).resolve().parent
bead=out.parents[1]
sys.path[:0]=[str(out.parent),str(bead/'sat_glue'),str(bead),str(bead.parent/'engineering')]
import sat
from network import four,full,ema,biquad,iir_map
from scipy.optimize import brentq,minimize_scalar
scenes=['normal','speed','local','turn']
models=['BA4','BA16','EMA','IIR2']
def grid(m):
    if m=='EMA':return [(b,0) for b in sorted(set(list(np.arange(1,51)/50)+[.01,.005,.29]))]
    if m=='IIR2':
        return [(b,z) for z in [.2,.45,.6,.707,.85,1.,1.1,1.25,1.5,1.8,2.2,2.8,3.5,5.,7.] for b in np.geomspace(2,110,41) if b*z<275]+[(20.,1.1)]
    return [(b,0) for b in list(np.geomspace(.012,.3,25))+[.072,.35,.4,.5,.6,.7,.8,1.]]
def methods(x,m,b,z):
    v=x['mean']
    if m=='BA4':return four(v,b)[:,0]
    if m=='BA16':return full(x['U'],b,10.)[0][:,0]
    if m=='EMA':return ema(v,b)[:,0]
    return biquad(v,iir_map(b,z))[:,0]
@lru_cache(None)
def matrices():
    L=[];x=np.zeros(141);v=x.copy()
    for j in range(3501):
        L.append(x.copy())
        if j%25==0:
            u=-.48*x;u[j//25]+=1
        v+=.002*24*(u/.05-v);x+=.002*v
    M=np.array(L)[500:]
    # Integrated score evaluated at midpoints of 1800 segments as in bench.score
    u=(np.arange(1800)+.5)*3000./1800
    i=u.astype(int);w=u-i
    H=M[i]*(1-w[:,None])+M[i+1]*w[:,None]
    J=np.diff(M,axis=0,n=3)*.001/.002**3
    return H,J,u
def train(pair):
    k,s=pair
    b,pos,ys,x,d=sat.scenario(k,s)
    M,J,z=matrices()
    rows=[]
    names=[(m,p,q) for m in models for p,q in grid(m)]
    Y=np.stack([methods(x,*t) for t in names])*sat.sensor.MM_PER_PX
    for n,par in [('BA4',.072),('BA16',.072),('EMA',.29)]:
        assert np.allclose(methods(x,n,par,0),ys[n][:,0])
    ds=[]
    for A,tar in [(M,np.interp(z,np.arange(3001),b[500:]*1000)),(J,0.)]:
        base=np.einsum('ij,j->i',A,.48*pos*1000)-tar
        H=np.einsum('ij,ik->jk',A,A)/len(A)
        c=np.einsum('ij,i->j',A,base)/len(A)
        ds+= [np.einsum('ij,ij->i',Y,np.einsum('ij,kj->ki',H,Y)),2*np.einsum('ij,j->i',Y,c),np.full(len(Y),np.mean(base*base))]
    return pd.DataFrame([[k,s,*n,*[a[j] for a in ds]] for j,n in enumerate(names)],columns=['kind','seed','name','b','z','e2','e1','e0','j2','j1','j0'])
def choose2(df):
    rows=[]
    for (k,m),u in df.groupby(['kind','name']):
        def curve(field):
            a,b,c=[u.pivot(index=['b','z'],columns='seed',values=field+str(j)).values for j in [2,1,0]]
            return lambda g:np.sqrt(np.maximum((a*g+b)*g+c,0.)).mean(1)
        e=curve('e');j=curve('j')
        budget=max(12.,j(0.)[0]*1.2)
        lo=np.zeros((len(j(0)),1));hi=np.full_like(lo,2.)
        for _ in range(38):
            h=(lo+hi)/2
            valid=j(h)[:,None]<=budget
            lo=np.where(valid,h,lo);hi=np.where(valid,hi,h)
        hi=lo;lo=np.zeros_like(hi)
        for _ in range(52):
            left=(2*lo+hi)/3;right=(lo+2*hi)/3
            t=(e(left)<e(right))[:,None]
            lo=np.where(t,lo,left);hi=np.where(t,right,hi)
        g=(lo+hi)/2;ix=e(g).argmin()
        b,z=u.pivot(index=['b','z'],columns='seed',values='e2').index[ix]
        rows.append(dict(kind=k,name=m,b=b,z=z,gain=g[ix,0],dev_e=e(g)[ix],dev_j=j(g)[ix],limit=budget))
    return pd.DataFrame(rows)
def test(arg):
    k,s,cfg=arg
    b,pos,ys,x,d=sat.scenario(k,s)
    rr=[]
    for par in cfg:
        a=methods(x,par['name'],par['b'],par['z'])
        res=sat.control(pos,a*sat.sensor.MM_PER_PX*.001,par['gain'],.48,24.,ref=b,lag=0)
        mt=sat.score(res,b)
        mdl=sat.setup()[0];q=res['q']
        assert np.max(abs(res['tau'])/mdl.actuator_ctrlrange[:,1])<1 and np.minimum(q-mdl.jnt_range[:,0],mdl.jnt_range[:,1]-q).min()>0
        assert mt['start']<400.05 and mt['finish']>579.95
        rr.append(dict(seed=s,**par,**mt))
    return rr
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        d=pd.concat(pool.map(train,[(k,s) for k in scenes for s in range(16)]))
        locked=choose2(d)
        locked.to_csv(out/'glue_params.csv',index=False)
        print(locked.round(5).to_string(index=False),flush=True)
        df=pd.DataFrame([r for block in pool.map(test,[(k,s,locked[locked.kind==k].to_dict('records')) for k in scenes for s in range(10100,10164)]) for r in block])
    assert len(df)==1024
    df.to_csv(out/'glue_test.csv',index=False)
    print(df.groupby(['kind','name'])[['rmse','jerk500','cover']].mean().round(4).to_string())
