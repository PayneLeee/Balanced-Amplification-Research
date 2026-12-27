"""Parameter scan on common historical motion evidence. Run in this directory."""
from common7 import *
import pandas as pd
from itertools import product
tau=[.01,.015,.02,.03,.04,.05,.06,.075,.09,.12,.16,.22,.30]
omega=[4,5,6,8,10,12,14,16,20,25,30,45,65]
alphas=[.10,.15,.20,.25,.30,.35,.4,.5,.6,.7,.8,.9,.99]
beta=json.load(open('reference.json'))['spec']['hardware']['beta_servo']
def series(U,m,p,z):
    # Midpoint update matrix for each linear 1st/2nd-order model. BA keeps rectification.
    y=np.empty_like(U);a=np.zeros_like(U[:,0]);h=DT/SUB
    if m=='BA':
        b=a.copy();f=FrozenFilter('BA');we=f.we.T.copy();wi=f.wi.T.copy();q=h/p
        for i,u in enumerate(U.transpose(1,0,2)):
            for _ in range(SUB):
                r=a@we-b@wi
                ma=a+.5*q*(np.maximum(r+u,0)-a);mb=b+.5*q*(np.maximum(r+.25*u,0)-b)
                r=ma@we-mb@wi
                a+=q*(np.maximum(r+u,0)-ma);b+=q*(np.maximum(r+.25*u,0)-mb)
            y[:,i]=a
    elif m=='IIR2':
        A=np.array([[0.,1,0],[-p*p,-2*z*p,p*p],[0,0,0]])
        R=np.linalg.matrix_power(np.eye(3)+h*A+.5*h*h*A@A,SUB);b=a.copy()
        for i,u in enumerate(U.transpose(1,0,2)):
            a,b=R[0,0]*a+R[0,1]*b+R[0,2]*u,R[1,0]*a+R[1,1]*b+R[1,2]*u
            y[:,i]=a*GAIN
    else:
        if m=='EMA':r=1-p
        else:r=(1-h/p+.5*(h/p)**2)**SUB
        if m=='SNA':
            q=h/(p*GAIN);s=(1-q+.5*q*q)**SUB
            P=2/16*COS;R=r*np.eye(16)+(s-r)*P;V=(1-r)*np.eye(16)+(GAIN*(1-s)-(1-r))*P
        for i,u in enumerate(U.transpose(1,0,2)):
            a=a@R+u@V if m=='SNA' else r*a+(1-r)*u*GAIN
            y[:,i]=a
    if (m,p,z) in [('BA',.06,0),('FNA',.06,0),('SNA',.06,0),('EMA',.35,0),('IIR2',14,.85)]:
        f=FrozenFilter(m if m!='IIR2' else 'IIR2_scaled')
        yy=np.array([f.step(u) for u in U[0]])
        np.testing.assert_allclose(y[0],yy*(GAIN if m=='EMA' else 1),atol=1e-10)
    return y
def load(split):
    data=[]
    for file in sorted(Path('input').glob(split+'_*.npz')):
        s,reg,i,speed=file.stem.split('_')
        with np.load(file) as d:
            u=d['U'];v=np.diff(d['xy'],axis=0,prepend=d['xy'][0:1])
            events=d['events'];assert len(events)==3
            mask=np.arange(len(u))>=15
            for e in events:mask[e-2:e+10]=False
            data.append((reg,int(i),int(speed),u,v,d['axis'],d['sign'],events,mask))
    assert len(data)==(32 if split=='Dev' else 96)
    n=max(len(r[3]) for r in data)
    def padrows(i):
        return np.stack([np.pad(r[i],((0,n-len(r[i])),)+((0,0),)*(r[i].ndim-1)) for r in data])
    return [r[:3] for r in data],padrows(3),padrows(4),np.stack([r[5] for r in data]),padrows(6),np.stack([r[7] for r in data]),padrows(8)
def scan(split):
    rows,U,truth,axis,sign,ev,mask=load(split)
    rng=np.random.default_rng(121616 if split=='Dev' else 121617)
    # A shared finite-bin Bernoulli draw for every model, 2 neurons x 20 bins.
    # Invert binomial CDF using shared uniforms per channel. Marginal law = 40 Bernoulli trials.
    noise=rng.random((4,*U.shape))
    def spiking(y):
        p=np.clip(10+beta*np.maximum(y,0),0,100)*.0025
        prob=(1-p)**40;cdf=prob.copy();odds=p/(1-p)
        counts=np.zeros(noise.shape,np.int16)
        for k in range(1,41):
            hit=noise>cdf
            if not hit.any():break
            counts+=hit;prob*=odds*((41-k)/k);cdf+=prob
        return (counts/(2*DT)-10)/beta
    stats=[]
    def calc(y,m,p,z,read):
        vec=(y@DIR)/(4*GAIN)
        proj=np.einsum('rnij,nj->rni',vec,axis)
        right=proj*sign>0
        success=right[:,:,1:]&right[:,:,:-1]
        check=success[:,np.arange(len(U))[:,None,None],ev[:,:,None]+np.arange(9)]
        missed=~check.any(axis=3)
        lag=np.where(missed,10,1+check.argmax(axis=3))*50
        err=np.sqrt(((vec-truth)**2).sum(-1).__mul__(mask).sum(-1)/mask.sum(1))
        wrong=((~right)&mask).sum(-1)/mask.sum(1)
        false=np.zeros_like(wrong);state=np.zeros_like(false,dtype=bool)
        for i in range(1,U.shape[1]):
            valid=mask[:,i-1]&mask[:,i]
            fail=(~right[:,:,i-1])&(~right[:,:,i])&valid
            false+=fail&(~state);state=(state&valid&(~success[:,:,i-1]))|fail
        false*=60/(DT*mask.sum(1))
        for r,values in zip(rows,zip(lag.mean((0,2)),err.mean(0),wrong.mean(0),false.mean(0),missed.mean((0,2)))):
            stats.append([split,*r,m,p,z,read,*values])
    for m in ['FNA','SNA','EMA','IIR2','BA']:
        for z in ([.85,.60,1.10,1.40] if m=='IIR2' else [0]):
            for p in (omega if m=='IIR2' else alphas if m=='EMA' else tau):
                y=series(U,m,p,z)
                calc(y[None],m,p,z,'float')
                calc(spiking(y),m,p,z,'spike')
            print(split,m,z,flush=True)
    pd.DataFrame(stats,columns='split regime seed speed model param damping read lag err wrong false missed'.split()).to_csv('A_'+split+'.csv',index=False)
if __name__=='__main__':
    scan(sys.argv[1])
