"""Online Python/NumPy time per direction frame. Normalize replicated models before timing."""
import numpy as np, pandas as pd, json, time,gc,os,platform,sys
from filters import *
from pathlib import Path
config=json.load(open('params.json'))
class RateNetwork:
    def __init__(self,n,mode,D):
        self.a=np.zeros(n);self.b=np.zeros(n)
        self.mode=mode;self.d=D
        self.w=(8/n)*(1+.8*D@D.T);self.wi=1.05*self.w
        self.h=.05/20/.072
    def f(self,a,b,u):
        if self.mode=='dense':
            r=self.w@a-self.wi@b
        else:
            v=a-1.05*b
            r=(8/len(a))*(v.sum()+.8*(self.d@(self.d.T@v)))
        return (np.maximum(r+u,0)-a,np.maximum(r+.25*u,0)-b)
    def step(self,u):
        a,b=self.a,self.b;h=self.h
        for _ in range(20):
            da,db=self.f(a,b,u)
            da,db=self.f(a+h*.5*da,b+h*.5*db,u)
            a+=h*da;b+=h*db
        return a
def prepare(n,m):
    theta=np.arange(n)*2*np.pi/n
    D=np.stack([np.cos(theta),np.sin(theta)],axis=1)
    w=np.array([np.sin(np.arange(200)*.31),np.cos(np.arange(200)*.07)]).T
    U=np.maximum(0,w@D.T)
    if m in ('dense','factor'):
        f=RateNetwork(n,m,D)
        def step(x):return (f.step(x)@D)*(4/n/GAIN)
    else:
        f=Filter(m,*config[m])
        if m.endswith('pos'):
            U=np.cumsum(w,axis=0)
            def step(x):return f.step(x)
        else:
            def step(x):return f.step((x@D)*(4/n))
    return step,U
def main():
    rng=np.random.default_rng(188)
    methods=['dense','factor','Linear','AB','KF','Euro','IIR2','EMA','KFpos','ABpos']
    # active persistent scalar state, fitted or selected dynamic parameters, configured structural constants separate.
    fitted=[1,1,1,2,1,2,2,1,1,2]
    counts=[8,8,8,2,1,3,2,1,1,2]
    samples=[]
    for n in [8,16,32,64,128]:
        state=[2*n,2*n,4,4,7,6,4,2,7,4]
        d,x=prepare(n,'dense');e,_=prepare(n,'factor')
        err=max(abs(d(a)-e(a)).max()for a in x)
        assert err<1e-10
        work={m:prepare(n,m) for m in methods if n==16 or not m.endswith('pos')}
        for f,u in work.values():
            for a in u[:40]:f(a)
        for rep in range(9):
            for m in rng.permutation(list(work)):
                f,u=work[m];idx=methods.index(m)
                gc.disable()
                start=time.perf_counter_ns()
                for a in u:f(a)
                elapsed=(time.perf_counter_ns()-start)/2e5
                gc.enable()
                samples.append([n,m,rep,state[idx],fitted[idx],counts[idx],elapsed])
    df=pd.DataFrame(samples,columns=['N','model','rep','state','tuned','explicit','us'])
    df.to_csv('runtime_samples.csv',index=False)
    s=df.groupby(['N','model','state','tuned','explicit']).us.quantile([.25,.5,.75]).unstack().reset_index()
    s.columns=['N','model','state','tuned','explicit','p25','median','p75']
    s.to_csv('runtime.csv',index=False)
    print(s.pivot(index='model',columns='N',values='median').round(2))
    print(platform.system(),platform.release(),platform.machine(),sys.version,np.__version__)
if __name__=='__main__':main()
