import numpy as np
from scipy.special import ndtr,ndtri
from scipy.linalg import expm
def bank(fps):
 t=np.geomspace(.008,.5,61);h=np.arange(fps*3)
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
 lp=[kern(np.array([[0.,1.,0.],[-1.,-2*z,1.],[0.,0.,0.]])) for z in np.geomspace(.3,3,14)]
 return dict(EMA=ema,BA=ba,LP=np.concatenate(lp,axis=0))
def test(fps=200,deadline=.2,w=.5,profile='acc',scale=1,mode='fix',q=.95):
 rng=np.random.default_rng(372)
 deadline=round(deadline*fps)
 b=bank(fps)
 onset=rng.uniform(0,w,160)
 scale1=rng.uniform(.75,1.25,160)
 u=np.maximum(1-(np.arange(deadline)+.5)/deadline-onset[:,None],0)
 if profile=='acc':v=np.minimum(u/.65,1)
 if profile=='const':v=(u>0)*1.
 if profile=='exp':v=1-np.exp(-u/.33)
 if profile=='ramp':v=u
 v*=scale1[:,None]*scale
 out=[]
 for k,kern in b.items():
  ker=kern/np.linalg.norm(kern,axis=1)[:,None]
  y=np.einsum('tn,mn->tm',v,ker[:,:deadline])
  if mode=='fix':best=ndtr(y-ndtri(.999)).mean(axis=0).max()
  if mode=='recall':
   lo,hi=np.zeros(y.shape[1])-5,np.zeros(y.shape[1])+15
   for j in range(20):
    m=(lo+hi)/2; ok=ndtr(y-m).mean(axis=0)>=q
    lo[ok]=m[ok];hi[~ok]=m[~ok]
   best=ndtr(-lo).min()
  out.append(round(100*best,3))
 return out
if __name__=='__main__':
 for fps in [100,200]:
  for onset in [0.,.2,.5]:
   for profile in ['acc','exp','ramp','const']:
    print(fps,onset,profile,test(fps=fps,w=onset,profile=profile,scale=1.0))
