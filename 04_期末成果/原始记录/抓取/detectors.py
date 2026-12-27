"""Streaming versions of the frozen offline dynamics, 20 RK2 substeps."""
import json
from pathlib import Path
import numpy as np
ANGLES=np.arange(16)*np.pi/8
DIR=np.stack([np.cos(ANGLES),np.sin(ANGLES)],1)
COS=np.cos(ANGLES[:,None]-ANGLES[None,:])
class StreamingDetector:
    def __init__(self,name,lock=None,target=.5,cooldown=4):
        self.name=name;self.cooldown=cooldown;self.params={} if lock is None else lock['params'];point=None if lock is None else lock['points'][str(float(target))]
        self.h=0. if point is None else point['threshold'];self.dev_valid=True if point is None else point['target_attained'];self.reset()
        p=self.params
        if name=='BA':
            self.we=p['J']/16*(1+p['kappa_E']*COS);self.wi=p['k']*p['J']/16*(1+p['kappa_I']*COS)
    def reset(self):
        self.a=np.zeros(16);self.b=np.zeros(16);self.direction=None;self.last=-10000;self.V=np.zeros(2)
    def step(self,t,u):
        u=np.asarray(u,float);p=self.params;n=self.name
        if n=='Raw':y=u
        elif n=='EMA':self.a=(1-p['alpha'])*self.a+p['alpha']*u;y=self.a.copy()
        else:
            h=.05/20
            for _ in range(20):
                if n=='BA':
                    def f(a,b):
                        recur=self.we@a-self.wi@b
                        return (-a+np.maximum(recur+p['g_E']*u,0))/p['tau'],(-b+np.maximum(recur+p['g_I']*u,0))/p['tau']
                elif n=='IIR2':
                    def f(a,b):return b,-p['omega']**2*a-2*p['zeta']*p['omega']*b+p['omega']**2*u
                else:
                    def f(a,b):
                        recur=(1-1/p['gain'])*(2/16*COS@a) if n=='SNA' else np.zeros(16)
                        return (-a+recur+(u if n=='SNA' else p['gain']*u))/p['tau'],np.zeros(16)
                da,db=f(self.a,self.b);ma=self.a+.5*h*da;mb=self.b+.5*h*db;da,db=f(ma,mb);self.a+=h*da;self.b+=h*db
            y=self.a.copy()
        self.V=y@DIR;norm=np.linalg.norm(self.V);event=False
        if self.direction is None:
            if norm>self.h:self.direction=self.V/norm
        elif t>=15 and t-self.last>=self.cooldown and -self.V@self.direction>self.h:
            event=True;self.direction=self.V/norm;self.last=t
        return bool(event)

def load_locks(path='locked_params_v2_1.json'):
    value=json.loads(Path(path).read_text());return value['cross_regime']['models']
