from sat import *
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import minimize_scalar,brentq
from time import perf_counter
from itertools import product
def dev(pair):
    k,s=pair
    base=sim(k,s,'Pos',0.)
    rows=[]
    for m in MODELS:
        rows.extend([dict(base,model=m),sim(k,s,m,1.),sim(k,s,m,2.)])
    return rows
def fit(df):
    result=[]
    for (k,m),d in df.groupby(['case','model']):
        def f(v):
            a,b,c=np.polyfit([0.,1.,2.],d.pivot(index='gain',columns='seed',values=v).values**2,2)
            return lambda x:np.mean(np.sqrt(np.maximum(0.,(a*x+b)*x+c)))
        e=f('rmse');j=f('jerk500')
        target=max(12.,1.2*j(0))
        best=minimize_scalar(e,bounds=(0.,2.),method='bounded').x
        is_feasible=j(2)>=target
        g0=brentq(lambda g:j(g)-target,0.,2.) if is_feasible else 2.
        kv=min(best,g0)
        result.append(dict(case=k,model=m,cap=target,baseline=j(0),kv=kv,rmse=e(kv),jerk500=j(kv),kv_equal=g0,targetable=is_feasible,eq_jerk=j(g0)))
    return pd.DataFrame(result)
if __name__=='__main__':
    tic=perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        a=pd.DataFrame([z for r in pool.map(dev,product(KINDS,DEV)) for z in r])
    a.to_csv('results/dev.csv',index=False)
    d=fit(a);d.to_csv('results/lock.csv',index=False)
    print(d.round(4).to_string(index=False));print('elapsed',perf_counter()-tic)
