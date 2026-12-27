import ctypes as ct, numpy as np, pandas as pd
from pathlib import Path
from functools import lru_cache
from scipy.signal import lfilter
GAIN=3.0344818955335735
DT=.05;SUB=20
def iir_map(omega,z):
    A=np.array([[0.,1.,0.],[-omega**2,-2*omega*z,omega**2],[0.,0.,0.]])*(DT/SUB)
    return np.linalg.matrix_power(np.eye(3)+A+A@A/2,SUB)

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
F=.05; dt=.002; nsub=25;
def rms(x):return np.sqrt(np.mean(np.sum(x*x,axis=-1)))
def rot(th):
 return np.stack((np.cos(th),np.sin(th)),axis=-1)
