import numpy as np,pandas as pd
from scipy.signal import lfilter
from scipy.special import ndtri,ndtr
from scipy.optimize import brentq
from scipy.linalg import expm
def bank(fps,n=101):
 t=np.geomspace(0.005,.5,n);h=np.arange(fps*4)
 a=np.exp(-1/(t*fps));ema=(1-a[:,None])*a[:,None]**h
 A=np.array([[2.2,-3.36,1],[3.2,-4.36,.25],[0.,0.,0.]])
 def kern(A):
  M=expm(A/(t[:,None,None]*fps))
  inp=M[:,:2,2];a=np.empty((len(t),len(h)))
  for j in range(len(h)):
   a[:,j]=inp[:,0]
   inp=np.einsum('ijk,ik->ij',M[:,:2,:2],inp)
  return a
 ba=kern(A)/(3.52/1.16)
 damping=np.geomspace(.25,4.,25)
 lp=[kern(np.array([[0.,1.,0.],[-1.,-2*z,1.],[0.,0.,0.]])) for z in damping]
 win=np.arange(1,fps//2+1); box=(h[None,:]<win[:,None])/win[:,None]
 return dict(EMA=ema,BA=ba,LP=np.concatenate(lp,axis=0),box=box),dict(EMA=t,BA=t,LP=np.tile(t,len(damping)),box=win/fps),damping
def velocity(seed,n,fps,D=.2,kind='linear',onset=.04,duration=(.05,.15)):
 rng=np.random.default_rng(seed)
 t=np.maximum(D-(np.arange(round(fps*D))+.5)/fps-rng.uniform(0,onset,(n,1)),0)
 maxv=rng.uniform(.75,1.25,(n,1))
 dur=rng.uniform(*duration,(n,1))
 if kind=='linear':v=np.minimum(t/dur,1)
 if kind=='exp':v=1-np.exp(-t/(dur*.5))
 if kind=='step':v=(t>0)*1.
 if kind=='ramp':v=t/D
 return v*maxv
def std(h,rho=0,reset=0):
 if reset: h=h[:,:reset]
 if rho:h=lfilter([np.sqrt(1-rho**2)],[1,-rho],h,axis=-1)
 return np.sqrt((h**2).sum(-1))
def score(signal,sigma,alpha=.01):return ndtr(signal/sigma-ndtri(1-alpha)).mean(axis=0)
def fixedrecall(signal,sigma,p=.95):
 norm=signal/sigma
 return 1-ndtr(brentq(lambda m:ndtr(norm-m).mean()-p,-8,24))
rows=[]
for fps in [60,100,120,200]:
 h,t,damp=bank(fps)
 z=velocity(30175,768,fps)
 index={}
 for m,fir in h.items():
  y=np.einsum('ik,jk->ij',z,fir[:,:z.shape[1]])
  a=score(y,std(fir))
  choice=np.argmax(a)
  print(fps,m,t[m][choice],damp[choice//101] if m=='LP' else 0.,round(a[choice],4),flush=True)
  index[m]=choice
 for D in [.15,.2,.25,.3]:
  for kind in ['linear','exp','step','ramp']:
   x=velocity(962301,8192,fps,D=D,kind=kind)
   for m in h:
    fir=h[m][index[m]]
    v=np.einsum('ik,k->i',x,fir[:x.shape[1]])
    for sigma in [.75,1.,1.25,1.5]:
     for rho in [-.25,0,.25]:
      sd=sigma*std(fir,rho)
      rows.append(dict(fps=fps,D=D,kind=kind,model=m,std=sigma,rho=rho,TPR=100*score(v,sd),FPR=100*fixedrecall(v,sd)))
d=pd.DataFrame(rows);d.to_csv('weak_results.csv',index=False)
print(d.query('D==.20 and rho==0 and kind=="linear"').pivot(index=['fps','std'],columns='model',values=['TPR','FPR']).round(3))
u=d.query('kind=="linear"').pivot(index=['fps','D','rho','std'],columns='model',values=['TPR','FPR'])
print('wins',np.mean((u['TPR']['BA']>u['TPR']['EMA'])&(u['TPR']['BA']>u['TPR']['LP'])))
