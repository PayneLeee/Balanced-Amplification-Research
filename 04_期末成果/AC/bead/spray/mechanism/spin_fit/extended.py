"""Sensitivity after seeing original grid boundaries. Same 16 dev and 64 test cases."""
from fit import *
import fit
def extra(m):
    if m in ('BA4','BA16'):return [(t,0.,10.) for t in (.004,.005,.006,.007,.008,.009,.01,.011)]
    if m=='EMA':return [common(m)]
    # Stable small-damping points and a finer frequency grid
    return [(b,z,10.) for b in np.geomspace(2.,95.,51) for z in [.06,.1,.14,.18,.22,.26,.3,.35]]
def one(s):
    fit.space=extra
    return per(s)
def run():
    with ProcessPoolExecutor(4) as pool:
        vals=pd.DataFrame([r for g in pool.map(one,range(16)) for r in g],columns=['seed','kind','model','b','z','cap','e2','e1','e0','j2','j1','j0'])
        q=vals.groupby(['kind','model','b','z','cap'],as_index=False).mean(numeric_only=True)
        d=pd.concat([pd.read_csv(WORK/'grid.csv'),q],ignore_index=True)
        assert np.isfinite(d.iloc[:,3:]).all().all()
        ub=(-d.j1+np.sqrt(d.j1**2+4*d.j2*(1.2**2-1)*d.j0))/(2*d.j2)
        d['gain']=np.minimum(np.clip(-d.e1/(2*d.e2),0.,10.),ub)
        d['loss']=np.sqrt(d.e0+d.gain*(d.e1+d.gain*d.e2))
        k=d.sort_values('loss').drop_duplicates(['kind','model'])
        k.to_csv(WORK/'expanded_lock.csv',index=False)
        cfg={(r.kind,r.model):(r.b,r.z,r.cap,r.gain) for r in k.itertuples()}
        t=pd.DataFrame([r for g in pool.map(test,TEST,[cfg]*64) for r in g])
        assert len(t)==1280
        t.to_csv(WORK/'expanded_test.csv',index=False)
        print(t.groupby(['kind','name'])[['rmse','jerk500','b','z','gain']].mean().round(5).to_string())
if __name__=='__main__':run()
