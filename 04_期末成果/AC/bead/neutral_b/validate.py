from broad import rdk2
from quickly import smooth
import numpy as np, pandas as pd
from common7 import DIR,COS,FrozenFilter,SUB
from filters import linear_map,iir_map
from pilot import biquad
from scipy.signal import lfilter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
groups=[(.25,24,0),(.5,24,0),(.25,24,.05),(.25,12,0),(.25,48,0),(.125,24,0)]
params={'BA':np.geomspace(.012,.3,25),'BAnoc':np.geomspace(.012,.3,25),'EMA':1-np.exp(-.05/np.geomspace(.005,.5,25)),'IIR2':np.geomspace(3,120,25)}
def modal(X,m,t,z):
    if m=='IIR2':return biquad(X,iir_map(t,z))
    if m=='EMA':return lfilter([t],[1,t-1],X,axis=1)
    a=-.05/SUB/t;r=(1+a+a*a*.5)**SUB
    if m=='BAnoc':return lfilter([1-r],[1,-r],X,axis=1)
    first=np.einsum('ntj,ij->nti',np.einsum('nti,ij->ntj',X,DIR),DIR)/8
    return biquad(first,linear_map(t))+lfilter([1-r],[1,-r],X-first,axis=1)
def full(X,m,t):
    f=FrozenFilter('BA');W=f.we;H=f.wi
    if m=='BAnoc':
        W=np.full_like(W,f.p['J']/16)
        H=W*f.p['k']
    def fn(a,b):
        s=np.einsum('ij,kj->ki',W,a)-np.einsum('ij,kj->ki',H,b)
        return np.maximum(s+u,0.)-a,np.maximum(s+.25*u,0.)-b
    out=np.empty_like(X)
    a=np.zeros_like(X[:,0,:]);b=a.copy();h=.05/SUB/t
    for i,u in enumerate(np.swapaxes(X,0,1)):
        for _ in range(SUB):
            da,db=fn(a,b);da,db=fn(a+h/2*da,b+h/2*db)
            a+=h*da;b+=h*db
        out[:,i]=a
    return out
def metric(A,Y):
    err=(A.argmax(-1)-Y)%16
    err=np.minimum(err,16-err)[:,3:]
    return np.column_stack([(err<=1).mean(-1), (err==0).mean(-1), 22.5*err.mean(-1)])
def dev(s):
    data=[rdk2(range(64),*q) for q in groups[:3]]
    X=smooth(np.concatenate([x for x,y in data]),s);Y=np.concatenate([y for x,y in data])
    rows=[]
    for m,L in params.items():
        for t in L:
            for z in ([.5,.707,1.1,1.5,2.] if m=='IIR2' else [0]):
                metrics=metric(modal(X,m,t,z),Y)
                rows.append([m,t,z,s,*metrics.mean(0)])
    return rows
def lock():
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[x for part in pool.map(dev,[0,.5,1,1.5,2,3,-1.]) for x in part]
    d=pd.DataFrame(rows,columns=['model','tau','zeta','sigma','hit','exact','mae'])
    d.to_csv('dev.csv',index=False)
    locks=[]
    for k,u in [('raw',d[d.sigma==0]),('cos',d[d.sigma<0]),('blur',d[d.sigma>=0])]:
        for m,v in u.groupby('model'):
            a=v.sort_values(['hit','mae'],ascending=[False,True]).iloc[0].to_dict()
            a.update(readout=k);locks.append(a)
    Path('settings.json').write_text(json.dumps(locks,indent=2))
    return locks
def run(g):
    X,Y=rdk2(range(1000,1128),*groups[g])
    rows=[];qa=[]
    for setting in json.load(open('settings.json')):
        x=smooth(X,setting['sigma']);m=setting['model'];t=setting['tau'];z=setting['zeta'];k=setting['readout']
        u=modal(x,m,t,z)
        if m in ('BA','BAnoc'):
            v=full(x,m,t)
            qa.append([g,k,m,np.max(abs((v-v.mean(-1,keepdims=True))-(u-u.mean(-1,keepdims=True)))),np.mean(v.argmax(-1)!=u.argmax(-1))])
            u=v
        scores=metric(u,Y)
        rows +=[[g,*groups[g],k,m,s+1000,*r] for s,r in enumerate(scores)]
    return rows,qa
def calculate():
    with ProcessPoolExecutor(max_workers=4) as pool:
        q=list(pool.map(run,range(len(groups))))
    qa=pd.DataFrame([r for _,part in q for r in part],columns=['g','readout','model','channel_diff','argmax_diff'])
    qa.to_csv('qa.csv',index=False)
    d=pd.DataFrame([r for part,_ in q for r in part],columns=['g','coherence','events','bad','readout','model','seed','hit','exact','mae'])
    d.to_csv('out.csv',index=False)
    a=d.groupby(['g','readout','model'])[['hit','exact','mae']].mean().reset_index()
    a.to_csv('mean.csv',index=False)
    n=np.random.default_rng(710013).integers(0,128,size=(20000,128))
    out=[]
    for (g,r),dd in d.groupby(['g','readout']):
        x=dd.pivot(index='seed',columns='model',values='hit')*100
        for m in ['BAnoc','EMA','IIR2']:
            y=(x.BA-x[m]).values
            lo,hi=np.percentile(y[n].mean(1),[2.5,97.5])
            out.append([g,r,m,y.mean(),lo,hi])
    c=pd.DataFrame(out,columns=['g','readout','other','lead_pp','lo','hi']);c.to_csv('ci.csv',index=False)
    print(qa.max());print(a.pivot(index=['g','readout'],columns='model',values='hit').round(4).to_string())
    print(c[c.g==0].round(3).to_string(index=False))
if __name__=='__main__':
    lock()
    calculate()
