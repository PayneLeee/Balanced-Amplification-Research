from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import sys,hashlib,json
WORK=Path(__file__).resolve().parent
SPIN=WORK.parents[2]/'spin'
sys.path.insert(0,str(SPIN))
import calibrate as ca
from calibrate import prep,est,common,trials,simulate,score,basis,get_scene,np,pd
KINDS=['normal','fast','turn','index','const']
MODELS=['EMA','BA4','BA16','IIR2']
TEST=range(10100,10164)
def space(m):
    base=trials(m)+[common(m)]
    if m in ('BA4','BA16'):base+=[(b,0.,10.) for b in [.35,.40,.50,.6,.7,.8,1.,1.2,1.5,2.,3.,4.]]
    if m=='EMA':base+=[(b,0.,10.) for b in [.002,.005,.01,.015,.025,.035,.045,.055,.065]]
    if m=='IIR2':base+=[(b,z,10.) for b in np.geomspace(.5,60,20) for z in [.18,.30,4.,6.,8.,10.,16.] if b*z<275.]
    return list(dict.fromkeys(base))
def per(seed):
    # Same formula as calibrate.per, using einsum instead of accelerated matrix products.
    out=[]
    B=ca.matrices();L=[B[500:-1],np.diff(B[500:],n=3,axis=0)*.001/ca.dt**3]
    G=[np.einsum('ti,tj->ij',A,A)/len(A) for A in L]
    for kind in KINDS:
        d=get_scene(seed,kind)
        z=prep(d);c=d[0];p=d[4]
        x0=basis(.48*p,p[0])
        targets=[x0[500:-1]-c[500:-1],ca.jerk(x0)]
        for m in MODELS:
            par=space(m)
            ys=np.stack([est(z,m,*v)[0] for v in par])
            arr=[]
            for H,Y,A in zip(G,targets,L):
                linear=2.*np.einsum('ti,tj->ij',A,Y)/len(Y)
                flat=ys.transpose(0,2,1).copy()
                q=np.einsum('mki,mki->m',flat,np.einsum('ij,mkj->mki',H,flat))
                arr.extend([q,np.einsum('mij,ij->m',ys,linear),np.full(len(ys),ca.rms(Y)**2)])
            for j,pr in enumerate(par):
                out.append([seed,kind,m,*pr,*[x[j] for x in arr]])
    return out
def test(seed,config):
    rows=[]
    for k in KINDS:
        d=get_scene(seed,k);c,a,l,o,p,v,sc=d;z=prep(d)
        for m in MODELS:
            b,w,lim,gain=config[k,m]
            y,diag=est(z,m,b,w,lim)
            tip,force=simulate(c,a,p,y,gain)
            assert np.max(np.abs(tip-basis(.48*p+y*gain,p[0]))) < 1e-7
            rows.append(dict(kind=k,seed=seed,name=m,**score(c,tip),b=b,z=w,cap=lim,gain=gain,sat=np.mean(diag[20:-1,1]>0)*100,max_force=np.max(np.abs(force))))
    return rows
if __name__=='__main__':
    t0=monotonic()
    with ProcessPoolExecutor(5) as pool:
        cal=pd.DataFrame([r for group in pool.map(per,ca.DEV) for r in group],columns=['seed','kind','model','b','z','cap','e2','e1','e0','j2','j1','j0'])
        assert np.isfinite(cal.iloc[:,3:]).all().all()
        f=cal.groupby(['kind','model','b','z','cap'],as_index=False).mean(numeric_only=True)
        f.to_csv(WORK/'grid.csv',index=False)
        ans=[]
        for k in KINDS:
            g=cal[cal.kind==k].copy()
            g.kind='index'
            row=ca.select(g).query("rule=='tuned'").rename(columns={'model':'name'}).copy()
            row.kind=k;ans.append(row)
        pars=pd.concat(ans)
        pars.to_csv(WORK/'params.csv',index=False)
        print('lock',monotonic()-t0,pars.round(4).to_string(index=False),flush=True)
        (WORK/'lock.json').write_text(json.dumps({str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),WORK/'params.csv']+[SPIN/p for p in ['calibrate.py','core.py','engine.py','banks.py','ringstat.c']]},indent=2))
        config={(u.kind,u.name):(u.b,u.z,u.ceiling,u.gain) for u in pars.itertuples()}
        data=pd.DataFrame([r for g in pool.map(test,TEST,[config]*64) for r in g])
    assert len(data)==1280 and not data.duplicated(['kind','name','seed']).any()
    data.to_csv(WORK/'test.csv',index=False)
    avg=data.groupby(['kind','name'])[['rmse','jerk500','in2','sat']].mean()
    avg.to_csv(WORK/'means.csv')
    rows=[]
    for k,q in data.groupby('kind'):
        mat=q.pivot(index='seed',columns='name',values='rmse')
        ix=np.random.default_rng(888131).integers(0,len(mat),size=(20000,len(mat)))
        for m in MODELS:
            if m=='BA16':continue
            z=(mat.BA16-mat[m]).values
            lo,hi=np.quantile(z[ix].mean(axis=1),[.025,.975])
            rows.append(dict(kind=k,baseline=m,diff=z.mean(),lo95=lo,hi95=hi,wins=(z< -1e-9).sum(),ties=(abs(z)<=1e-9).sum(),losses=(z>1e-9).sum()))
    pd.DataFrame(rows).to_csv(WORK/'paired.csv',index=False)
    print('results',monotonic()-t0,avg.round(4).to_string(),flush=True)
