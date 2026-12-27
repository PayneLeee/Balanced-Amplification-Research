import numpy as np,pandas as pd,ctypes as c
from pathlib import Path
L=c.CDLL(str(Path('ring.dylib').resolve()))
P=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
L.ring.argtypes=[c.c_int,c.c_int,c.c_double,c.c_double,P,P,P,P];L.four.argtypes=[c.c_int,c.c_double,P,P]
L.ring.restype=L.four.restype=None
D=np.stack([np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)],1)
def encode(v):
    return np.maximum(np.einsum('tpi,ki->tpk',v,D),0).mean(axis=1)
def full(u,tau=.072,cap=10.):
    u=np.ascontiguousarray(u,dtype=float)
    z=np.zeros((len(u),2));d=np.zeros_like(z)
    L.ring(16,len(u),tau,cap,D,u,z,d)
    return z,d[:,1]/(2*16*20*2)
def red(v,tau=.072):
    v=np.ascontiguousarray(v,dtype=float);out=np.empty_like(v)
    L.four(len(v),tau,v,out)
    return out
def clouds(mu,spread=0.,kind='clean',n=40):
    p=np.tile([float(mu),0.],(n,1))
    s=np.where(np.arange(n)<n//2,1.,-1.)
    if kind=='cross':p[:,1]=s*spread
    if kind=='oppose':p[:,0]+=s*spread
    if kind=='outlier':
        p[:-1,0]+=spread/np.sqrt(n-1);p[-1,0]-=spread*np.sqrt(n-1)
    if kind=='rightout':
        p[:-1,0]-=spread/np.sqrt(n-1);p[-1,0]+=spread*np.sqrt(n-1)
    if kind=='scatter':
        ang=np.arange(n)*2*np.pi/n
        p+=spread*np.stack([np.cos(ang),np.sin(ang)],1)
    return p
def demo():
 rows=[]
 for mu in [1.,2.,3.,4.]:
  for k in ('clean','cross','oppose','scatter','outlier','rightout'):
   for q in ([0] if k=='clean' else [.5,1.,2.,3.,4.,5.,6.,8.,12.]):
    a=clouds(mu,q,k)
    assert np.allclose(a.mean(0),[mu,0])
    U=encode(np.concatenate([np.tile(clouds(mu),(24,1,1)),np.tile(a,(24,1,1))],0))
    z,b=full(U);y,d=full(U,cap=1e5)
    assert np.allclose(y[-1],[mu,0],atol=1.e-6)
    rows.append([mu,k,q,U[-1].mean(),np.mean(np.linalg.norm(a,axis=1)),z[23,0],z[24,0],z[25,0],z[28,0],z[-1,0],b[-1],y[-1,0],np.linalg.norm(U[-1]-U[0])])
 d=pd.DataFrame(rows,columns=['mean','kind','spread','DC','mean_speed','start','first','second','fifth','end','sat','off','diff'])
 print(d.query('mean==1').pivot(index='spread',columns='kind',values='end').round(3))
 print(d.query('mean==2').pivot(index='spread',columns='kind',values='end').round(3))
 print(d.query('mean==3').pivot(index='spread',columns='kind',values='end').round(3))
 d.to_csv('demo.csv',index=False)
if __name__=='__main__':demo()
