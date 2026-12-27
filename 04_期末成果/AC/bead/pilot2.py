"""Fast dev screen. Unit mm. Uses only seeds 0-15 for selecting additional scenarios."""
from bench import *
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from scipy.signal import lfilter
def dynamics(pos,dx,kp=.48,lag=0,rate=24):
    # Analytical isolated-axis response, ignoring other joints and their velocity coupling.
    # y(n+1)=y(n)+h*v(n)+(F-h)*u(n)  ; v(n+1)=a*v(n)+(1-a)*u(n)
    a=(1-DT*rate)**SUB; h=DT*(1-DT*rate)*(1-a)/(DT*rate)
    b0=(F-h)/F; b1=(h-a*F)/F
    args=np.stack([kp*np.roll(pos,lag,axis=-1),*dx])
    return lfilter([0,b0,b1],[1.,-(1+a)+kp*b0,a+kp*b1],args,axis=-1)
def fixture(freq,seed,amp,shape):
    r=np.random.default_rng([seed,612])
    a,b=r.uniform(-np.pi,np.pi,2)
    w=freq*r.uniform(.85,1.15)*2*np.pi
    if shape=='sine':return (amp*r.uniform(.85,1.15)*np.sin(w*T+a)+.5*np.sin(2*np.pi*.29*T+b))*.001
    if shape=='step':return path('adjust',seed)
    if shape=='tri':return (amp*r.uniform(.85,1.15)*np.arcsin(.97*np.sin(w*T+a))/1.325+.5*np.sin(2*np.pi*.29*T+b))*.001
    return path('weave',seed)
def opt(q):
    p,y,pred,kp,lag,rate=q
    z=dynamics(p,pred,kp,lag,rate)[...,20:];az=z[0];delta=z[1:]
    G=np.linspace(0.,2.,101)[:,None]
    def rmslist(base,d):
        a=(d**2).mean(axis=(1,2))
        b=2*(base*d).mean(axis=(1,2));c=(base**2).mean()
        return np.sqrt(G*G*a+G*b+c)
    e=rmslist(az-y[:,20:],delta)
    j=rmslist(np.diff(az,n=3,axis=-1),np.diff(delta,n=3,axis=-1))*.001/F**3
    # Compare minimum RMS given the same upper bound on jerk, no lower bound; reject benefits from overdriving.
    return [(b,*np.min(np.where(j<=b,e,1.e5),axis=0)) for b in np.linspace(j[0,0],j.max(),41)]
def sample(arg):
    f,amp,shape,jit=arg
    obs=[]
    for seed in range(8):
        ys=fixture(f,seed,amp,shape)[::SUB];cam=measure(ys,seed,jit)
        z=cam['U']@DIR/4
        dx=[]
        for m in MODELS[1:]:
            filt=Filter('Linear' if m=='BA' else m,*P[m])
            dx.append(np.array([filt.step(u)[0] for u in z])*cam['mm_per_px'])
        obs.append([ys*1000,cam['pos']*1000,*dx])
    y,p,*pred=np.stack(obs,axis=1)
    wr=[]
    for kp in [.24,.48,.72]:
      for lag in [0,1]:
        for rate in [12,24,44]:
            a=opt((p,y,pred,kp,lag,rate))
            for b,e1,e2,e3 in a:
                wr.append([f,amp,shape,jit,kp,lag,rate,b,e1,e2,e3])
    return wr
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        combos=[(f,min(9,5/f),sh,j) for f in (.25,.5,.75,1,1.25,1.5,2,2.5,3) for sh in ('tri','sine') for j in [0.,.025,.05,.10,.20,.4]]+[(0,0,sh,j) for sh in ('step','weave') for j in [0.,.025,.05,.10,.2,.4]]
        d=pd.DataFrame([r for piece in pool.map(sample,combos) for r in piece],columns=['freq','amp','shape','noise','kp','lag','rate','budget','EMA','BA','IIR2'])
    d=d[d.BA<100]
    d['lead']=100*(1-d.BA/d[['EMA','IIR2']].min(axis=1));d.to_csv('logs/screen2.csv',index=False)
    for q in [d,d.query('kp==.48 and rate==24 and lag==0')]:
        z=q.loc[q.groupby('shape').lead.idxmax()]
        print(z.round(4).to_string(index=False))
        print(q.groupby('freq').lead.max().round(3).to_string())
