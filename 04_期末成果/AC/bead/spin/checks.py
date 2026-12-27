"""Recheck development selection without BLAS matrix products, then replay winners physically."""
from run import *
from stats import check
import extra
def verify():
 check()
 cfg=json.load(open('data/verify_lock.json'))['models']; prior=pd.read_csv('data/lock.csv').query('rule=="tuned"').set_index('model')
 grid=[(x,z,10.) for x in np.geomspace(2,110,81) for z in [.04,.08,.12,.16,.2,.25,.3,.35,.4,.425,.45,.475,.5,.55,.6,.7,.85,1.,1.25,1.5,2.,2.8,3.5] if x*z<275]
 mix=dict(IIRwide=grid,**{k:trials(k) for k in ['IIR2','BA4','BA16','EMA']})
 def calc(s):
    d=get_scene(s,'index');c,a,l,o,p,v,sc=d;x=prep(d)
    x0=basis(.48*p,p[0])
    y0=[x0[500:-1]-c[500:-1],jerk(x0)]
    frames=[]
    for name,params in mix.items():
        ys=np.stack([est(x,'IIR2' if name=='IIRwide' else name,*params1)[0] for params1 in params])
        f=pd.DataFrame(params,columns=['b','z','cap']);f['model']=name;f['seed']=s;f['kind']='index'
        for (G,M),Y,prefix in zip(extra.gram_and_map(),y0,['e','j']):
            linear=2.*np.einsum("tf,td->fd",M,Y,optimize=False)/len(Y)
            hy=np.einsum('ij,mjk->mik',G,ys,optimize=False)
            f[prefix+'2']=np.einsum('mij,mij->m',ys,hy,optimize=False)
            f[prefix+'1']=np.einsum('mij,ij->m',ys,linear,optimize=False)
            f[prefix+'0']=rms(Y)**2
        frames.append(f)
    return pd.concat(frames)
 data=pd.concat([calc(s) for s in DEV]);assert np.isfinite(data.select_dtypes('number')).all().all()
 a=select(data).query('rule=="tuned"')
 td=[]
 for q in a.itertuples():
    assert np.allclose([q.b,q.z,q.ceiling,q.gain],cfg[q.model],rtol=1e-8)
    for s in DEV:
        d=get_scene(s,'index');c,an,l,o,p,v,sc=d;x=prep(d)
        y=est(x,'IIR2' if q.model=='IIRwide' else q.model,q.b,q.z,q.ceiling)[0]
        tip,force=simulate(c,an,p,y,q.gain)
        td.append(dict(model=q.model,seed=s,**score(c,tip)))
 tmp=pd.DataFrame(td)
 res=(tmp[['rmse','jerk500']]**2).groupby(tmp.model).mean()**.5
 assert np.allclose(res,a.set_index('model').sort_index()[['dev_rms','dev_j']],rtol=1e-8)
 raw=np.concatenate([est(prep(get_scene(s,'normal')),'Open')[1][20:-1,0] for s in DEV])
 r={'open_normal_p99':np.percentile(raw,99),'wide_candidates':len(grid),'main_candidates':len(mix['IIR2']),'direct_physics_gaps':(res-a.set_index('model').sort_index()[['dev_rms','dev_j']].to_numpy()).abs().max().to_dict()}
 print(r)
 for f in Path('data').glob('*.csv'):
    if f.name.startswith('verify') or f.name.startswith('part'):assert np.isfinite(pd.read_csv(f).rmse).all() if 'rmse' in pd.read_csv(f).columns else True
 Path('data/checks.json').write_text(json.dumps(r,indent=2));a.to_csv('data/audit_lock.csv',index=False)
if __name__=='__main__':verify()
