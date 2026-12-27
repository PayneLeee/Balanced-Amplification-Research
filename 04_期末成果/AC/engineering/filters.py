import numpy as np,math
from common7 import DIR,GAIN,DT,SUB,FrozenFilter
def linear_map(tau):
    # Holds one frame constant and takes the same midpoint steps as the BA network.
    A=np.array([[2.2,-3.36,1.],[3.2,-4.36,.25],[0.,0.,0.]])*(DT/SUB/tau)
    return np.linalg.matrix_power(np.eye(3)+A+A@A/2,SUB)
def iir_map(omega,z):
    A=np.array([[0.,1.,0.],[-omega**2,-2*omega*z,omega**2],[0.,0.,0.]])*(DT/SUB)
    return np.linalg.matrix_power(np.eye(3)+A+A@A/2,SUB)
def update_cov(P,q):
    # Constant slope, white discrete change of slope, R=1, time measured in frames.
    a,b,c=P
    f=a+2*b+c+.25*q;g=b+c+.5*q;h=c+q
    u=f/(1+f);v=g/(1+f)
    return (u,v,h-g*v),u,v
class Filter:
    def __init__(self,m,p,z=0):
        self.m=m;self.p=float(p);self.z=float(z)
        self.a=self.b=self.last=None
        if m=='Linear':self.M=linear_map(p)
        if m=='IIR2':self.M=iir_map(p,z)
        self.P=(1.,0.,1.)
    def step(self,x,valid=True):
        m=self.m
        if self.a is None:
            self.a=x.copy() if m.endswith('pos') else np.zeros_like(x)
            self.b=np.zeros_like(x);self.last=x.copy()
        a,b=self.a,self.b
        if m=='EMA':
            self.a=a+self.p*(x-a)
        elif m in ('Linear','IIR2'):
            R=self.M
            self.a=R[0,0]*a+R[0,1]*b+R[0,2]*x
            self.b=R[1,0]*a+R[1,1]*b+R[1,2]*x
            if m=='Linear':return self.a/GAIN
        elif m=='Euro':
            # Two-axis One Euro: derivative cutoff 1 Hz, one common adaptive cutoff.
            r=1/(1+1/(2*math.pi*DT))
            self.b=b+r*((x-self.last)/DT-b);self.last=x.copy()
            speed=np.sqrt(np.sum(self.b*self.b,axis=-1,keepdims=True))
            alpha=1/(1+1/(2*math.pi*DT*(self.p+self.z*speed)))
            self.a=a+alpha*(x-a)
        elif m in ('AB','KF','ABpos','KFpos'):
            if m.startswith('KF'):
                if valid:self.P,alpha,beta=update_cov(self.P,self.p)
                else:
                    d,e,f=self.P
                    self.P=(d+2*e+f+.25*self.p,e+f+.5*self.p,f+self.p)
            else:alpha,beta=self.p,self.z
            pred=a+b
            if valid:
                err=x-pred;self.a=pred+alpha*err;self.b=b+beta*err
            else:self.a=pred
            if m.endswith('pos'):return self.b
        else:raise ValueError(m)
        return self.a
def configs(m):
    if m in ['BA','Linear']:return [(v/1000,0)for v in range(10,207,2)]
    if m=='EMA':return [(v/100,0) for v in range(1,100)]
    if m=='KF' or m=='KFpos':return [(q,0) for q in np.logspace(-7,2,99)]
    if m=='IIR2':return [(v/2,z) for v in range(6,105) for z in (.6,.85,1.1,1.4)]
    if m=='AB' or m=='ABpos':return [(a,b) for a in [.1,.15,.2,.25,.27,.29,.32,.35,.4,.45,.5,.6,.7,.8,.9,1.] for b in [.0001,.001,.005,.01,.025,.05,.1,.2,.35,.5,.7,.9,1.1] if b<2*(2-a)]
    if m=='Euro':return [(f,b) for f in [.05,.1,.2,.3,.5,.7,1.,1.25,1.5,2.,2.5,3.,4.,7.,10.] for b in [0.,.01,.03,.05,.1,.2,.3,.5,.75,1,1.5,2.5,4.,8.]]
    raise ValueError(m)
