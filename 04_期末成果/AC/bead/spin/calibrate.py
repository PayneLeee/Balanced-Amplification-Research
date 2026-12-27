from banks import *
from concurrent.futures import ProcessPoolExecutor
import json
DEV=range(16)
models=['BA4','BA16','EMA','IIR2','Clip','After','RingMean','Energy','VarGate','Rigid','Dpos']
scenes=['normal','fast','turn','strong','index']
def trials(m):
    ts=np.geomspace(.012,.30,25)
    if m=='EMA':return [(a,0.,10.) for a in np.linspace(.02,1,50)]
    if m=='IIR2':return [(o,z,10.) for o in np.geomspace(2,110,41) for z in [.45,.6,.707,.85,1.,1.1,1.25,1.5,1.8,2.2,2.8,3.5] if o*z<275]
    if m in ['Clip','After','VarGate']:return [(tt,z,10.) for tt in ts for z in (.5,1.,1.5,2.,2.5,3.,4.,5.,6.,8.,10.,16.,32.)]
    return [(tt,0.,10.) for tt in ts]
def coeff(y0,y1):
    v=y0.reshape(-1)
    return np.array([np.einsum('ij,ij->i',y1,y1),np.einsum('ij,j->i',y1,v)*2.,np.ones(len(y1))*np.dot(v,v)])/(len(v)//2)
def grams():
    B=matrices()
    return [x.T@x/(len(x)) for x in (B[500:-1],np.diff(B[500:],axis=0,n=3)*.001/dt**3)]
def per(seed):
    G=grams();result=[]
    for kind in scenes:
        c,a,l,pts,p,v,sc=get_scene(seed,kind)
        z=prep((c,a,l,pts,p,v,sc))
        init=p[0];x0=basis(.48*p,p[0])
        targets=[x0[500:-1]-c[500:-1],jerk(x0)]
        L=[matrices()[500:-1],np.diff(matrices()[500:],n=3,axis=0)*.001/dt**3]
        for m in models:
            par=trials(m) if kind=='index' else [common(m)]
            ys=np.stack([est(z,m,*v)[0] for v in par])
            arr=[]
            for H,Y,A in zip(G,targets,L):
                linear=2.*(A.T@Y)/len(Y)
                q=np.einsum('mij,mij->m',ys,np.einsum('ij,mjk->mik',H,ys,optimize=True))
                arr.extend([q,np.einsum('mij,ij->m',ys,linear),np.full(len(ys),rms(Y)**2)])
            for j,pr in enumerate(par):
                result.append([seed,kind,m,*pr,*[x[j] for x in arr]])
    return result
def select(d):
    x=d.groupby(['kind','model','b','z','cap']).mean(numeric_only=True).reset_index()
    x=x.rename(columns={'cap':'ceiling'})
    out=[]
    for (k,m),u in x.groupby(['kind','model']):
        for name in ['matched','tuned','loose','tight','unrestricted']:
            # Canonical comparison uses locked time parameters. Tune timing only on the new spinning task.
            if name=='matched' and k=='index':continue
            if k!='index' and name!='matched':continue
            mul=dict(tight=1.1,matched=1.2,tuned=1.2,loose=1.5,unrestricted=100.)[name]
            goal=mul*np.sqrt(u.j0.iloc[0])
            g=np.clip(-u.e1/(2*u.e2),0,2)
            ub=(-u.j1+np.sqrt(u.j1**2+4*u.j2*(goal**2-u.j0)))/(2*u.j2)
            g=np.minimum(g,ub)
            loss=np.sqrt(u.e0+g*(u.e1+g*u.e2))
            j=loss.idxmin();r=u.loc[j]
            out.append(dict(kind=k,model=m,rule=name,b=r.b,z=r.z,ceiling=r.ceiling,gain=g.loc[j],dev_rms=loss.loc[j],dev_j=np.sqrt(r.j0+g.loc[j]*(r.j1+g.loc[j]*r.j2)),budget=goal))
    return pd.DataFrame(out)
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=4) as pool:
    d=pd.DataFrame([r for block in pool.map(per,DEV) for r in block],columns=['seed','kind','model','b','z','cap','e2','e1','e0','j2','j1','j0'])
 assert np.isfinite(d.iloc[:,3:]).all().all()
 d.to_csv('data/cal.csv',index=False)
 a=select(d)
 a.to_csv('data/lock.csv',index=False);print(a.query('rule=="tuned"').round(4).to_string(index=False))
 print(a.query('kind=="index"').pivot(index='model',columns='rule',values='dev_rms').round(3).to_string())
