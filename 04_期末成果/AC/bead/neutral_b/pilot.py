import numpy as np,pandas as pd,time
from common7 import DIR,GAIN
from filters import linear_map,iir_map
from scipy.signal import lfilter
phi=np.arange(16)*np.pi/8
# motion of dots supplied as sparse direction bins, unpooled.
def rdk(seeds,coherence=.25,events=24,bad=.0,n=120):
    Y=[];X=[]
    for s in seeds:
        rng=np.random.default_rng(s)
        dirs=[int(rng.integers(16))]
        while len(dirs)<n:
            count=int(rng.integers(8,25))
            dirs.extend([(dirs[-1]+int(rng.choice([4,6,8,10,12])))%16]*count)
        y=np.array(dirs[:n])
        theta=phi[y]
        is_bad=rng.random(n)<bad
        # Each image patch returns a local direction. 15 degrees RMS uncertainty under good observations.
        angles=rng.uniform(-np.pi,np.pi,(n,events))
        z=rng.random((n,events))<coherence
        angles=np.where(z,theta[:,None]+rng.normal(0,np.pi/12,(n,events)),angles)
        angles=np.where(is_bad[:,None],theta[:,None]+np.pi,angles)
        inds=np.rint(angles*8/np.pi).astype(int)%16
        x=np.bincount((inds+16*np.arange(n)[:,None]).ravel(),minlength=16*n).reshape(n,16)
        Y.append(y);X.append(x)
    return np.stack(X).astype(float)/events,np.stack(Y)
def biquad(x,R):
    A=R[:2,:2]; B=R[:2,2]
    return lfilter([B[0],A[0,1]*B[1]-A[1,1]*B[0]],[1,-np.trace(A),np.linalg.det(A)],x,axis=1)
def outputs(X):
    dc=X.mean(-1,keepdims=True); uv=np.einsum("nti,ij->ntj",X,DIR); u1=np.einsum("ntj,ij->nti",uv,DIR)/8.
    for t in np.geomspace(.012,.3,13):
        # Full network formula for equal numbers of events per frame (checked against exact implementation).
        Z=biquad(u1,linear_map(t))
        a=-.05/20/t
        r=(1+a+a*a*.5)**20
        residual=lfilter([1-r],[1,-r],X-u1-dc,axis=1)
        yield ('BA',t,0),Z+residual
    for a in 1-np.exp(-.05/np.geomspace(.005,.5,19)):
        yield ('EMA',a,0),lfilter([a],[1,a-1],X,axis=1)
    for o in np.geomspace(3,120,19):
        for z in [.707,1.1,1.5]:
            yield ('IIR2',o,z),biquad(X,iir_map(o,z))
def score(Y,X,seed):
    # Evaluate each frame after first 3, average within trial, paired across methods.
    def correct(P):
        z=np.minimum((P-Y)%16,(Y-P)%16)
        return (z[:,3:]<=1).mean(1)
    src=np.einsum("ntj,ij->nti",np.einsum("nti,ij->ntj",X,DIR),DIR)/8
    # Same winner readout with no pooling, common instantaneous cosine pooling, and fixed residual added.
    return np.stack([correct(A.argmax(-1)) for A in (X,src,src+(X-src)/GAIN)])
def pilot(X,Y):
    rows=[]
    for (model,t,z),a in outputs(X):
        s=score(Y,a,None)
        for label,x in zip(('max','vector','spatial+max'),s):
            rows.append(dict(model=model,t=t,z=z,label=label,score=x.mean()))
    d=pd.DataFrame(rows)
    return d.loc[d.groupby(['model','label']).score.idxmax()]
if __name__=='__main__':
    for j,(c,ev,b) in enumerate([(.25,24,0),(.125,24,0),(.25,24,.05),(.5,24,.05)]):
        Z,Y=rdk(range(64),c,ev,b)
        data=pilot(Z,Y)
        print(c,ev,b,data.pivot(index='label',columns='model',values='score').round(4).to_string(),flush=True)
        data.to_csv(f'dev{j}.csv',index=False)
