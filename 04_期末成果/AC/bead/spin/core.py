import ctypes as ct, numpy as np, pandas as pd
from pathlib import Path
from functools import lru_cache
from scipy.signal import lfilter
from filters import linear_map,iir_map
from common7 import GAIN
P=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib=ct.CDLL(str(Path(__file__).with_name("ring.so").resolve()))
lib.ring.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_double,P,P,P,P]
lib.four.argtypes=[ct.c_int,ct.c_double,P,P]
lib.ring.restype=lib.four.restype=None
@lru_cache(None)
def directions(n):
 a=np.arange(n)*2*np.pi/n
 return np.stack((np.cos(a),np.sin(a)),axis=1)
def encode(v,n):
 return np.maximum(0,np.einsum('tpi,ni->tpn',v,directions(n))).mean(axis=1)
def full(u,tau=.072,cap=10.):
 n=len(u[0]);x=np.empty((len(u),2));d=np.zeros_like(x)
 lib.ring(n,len(u),tau,cap,directions(n),np.ascontiguousarray(u),x,d)
 return x,d
def four(v,tau=.072):
 a=np.empty(v.shape)
 lib.four(len(v),tau,np.ascontiguousarray(v),a)
 return a
def biquad(v,A):
 a=A[:2,:2];b=A[:2,2]
 return lfilter([b[0],a[0,1]*b[1]-a[1,1]*b[0]],[1.,-np.trace(a),np.linalg.det(a)],v,axis=0)
def ema(v,alpha):
 return lfilter([alpha],[1.,alpha-1],v,axis=0)
F=.05; dt=.002; nsub=25; t=(np.arange(3501)-500)*.002
def rms(x):return np.sqrt(np.mean(np.sum(x*x,axis=-1)))
def rot(th):
 return np.stack((np.cos(th),np.sin(th)),axis=-1)
@lru_cache(120)
def scene(seed,kind='normal',n=16,noise=.1):
 r=np.random.default_rng([seed,4506])
 phase=r.uniform(-np.pi,np.pi,7)
 f=r.uniform(.29,.46)
 # independent base motion of a powered linear XY table
 amp=r.uniform(10,15)
 if kind=='fast':amp*=2
 if kind=='turn':f*=2
 center=amp*rot(2*np.pi*f*t+phase[0])+2.5*rot(-2*np.pi*.71*t+phase[1])
 # intermittent indexing stage, 1 s pause + 1 s half-cosine spin (one or two revolutions)
 speed=r.uniform(1.,2.)*2*np.pi
 if kind in ['normal','turn','fast','strong']:speed=0.
 if kind=='spinlow':speed*=.5
 if kind=='spinhigh':speed*=1.5
 if kind=='const':omega=np.full_like(t,speed)
 else:
    u=(t+phase[3])%2.
    omega=speed*np.clip(np.minimum(u,1-u)/.1,0.,1.)
 if kind.startswith('index'):
    # Single indexing stroke of a rotating fixture on the moving table. Half-cosine acceleration and deceleration.
    deg=int(kind[5:]) if kind[5:] else None
    angle=np.full_like(t,phase[2])
    a=np.random.default_rng([seed,11028])
    start=-1+a.uniform(0.,1.)
    while start<6.:
        ang=a.choice([90,180,360]) if deg is None else deg
        dur=a.uniform(.3,.6)
        frac=np.clip((t-start)/dur,0.,1.)
        angle+=np.deg2rad(ang)*a.choice([-1,1])*.5*(1-np.cos(np.pi*frac))
        start+=dur+a.uniform(1.,2.)
 else:angle=np.cumsum(omega)*dt+phase[2]
 pts=[]
 while len(pts)<n:
    p=rot(r.uniform(-np.pi,np.pi))*np.sqrt(r.uniform(8**2,36**2))
    if all(np.linalg.norm(p-j)>4. for j in pts):pts.append(p)
 local=np.stack(pts,axis=0)
 if kind=='balanced':local=np.r_[local[:n//2],-local[:n//2]]
 tt=angle[::25,None];xy=center[::25]
 points=xy[:,None,:]+np.cos(tt)[:,:,None]*local+np.sin(tt)[:,:,None]*np.stack([-local[:,1],local[:,0]],axis=-1)
 noisy=points+r.normal(0,noise,points.shape)
 pos=xy+r.normal(0,noise,xy.shape)
 v=np.diff(noisy,axis=0,prepend=noisy[:1])
 return center,angle,local,noisy,pos,v
def dynamic(inp,rate=24,kp=.48):
 # Exact 2-axis prismatic mass, acceleration servo. y[n+1]=y[n]+h*v[n]+(F-h)*cmd[n]
 u=1.-dt*rate;a=u**nsub;h=dt*u*(1-a)/(1-u)
 b0=(F-h)/F; b1=(h-a*F)/F
 return lfilter([0,b0,b1],[1.,-(1+a)+kp*b0,a+kp*b1],inp,axis=-2)
def radial(v,limit):
 return v/np.maximum(1.,np.linalg.norm(v,axis=-1,keepdims=True)/limit)
def rigid(pts):
 a=pts[:-1];b=pts[1:];ma=a.mean(axis=1);mb=b.mean(axis=1)
 aa=a-ma[:,None,:];bb=b-mb[:,None,:]
 phase=np.arctan2((aa[:,:,0]*bb[:,:,1]-aa[:,:,1]*bb[:,:,0]).sum(1),(aa*bb).sum((1,2)))
 return ma,mb,phase
