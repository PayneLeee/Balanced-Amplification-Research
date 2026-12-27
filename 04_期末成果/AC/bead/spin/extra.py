"""Exploratory controls for index only. From spin: python -B extra.py
Uses the original runtime, ring.so, data/lock.csv, data/part0.csv and
data/manifest.json. Writes data/extra*.csv, never the primary study files.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from banks import get_scene, prep, est, ema, biquad, iir_map, four, GAIN
from engine import matrices, basis, simulate, score, rms, jerk, dt
from calibrate import DEV, trials
from run import TEST
from stats import check

CAPS = (2.5, 5., 7.5, 10., 15., 20., 30.)
GATES = tuple(sorted(set(z for b,z,c in trials('VarGate'))))
REF = ('BA16','VarGate')
NEW = ('VarEMA','VarIIR2','Axis10','AxisTune')
OUT = Path('data')
MET = ['rmse','in2','jerk500','jerk20','p95','in1','in3','in4','in5']
BUDGET = 1.2

def discounted(x, gate):
    w = x['mean']
    spread = np.sqrt(((x['flow'] - w[:,None])**2).sum(-1).mean(1))
    return w/(1+(spread[:,None]/gate)**2)

@lru_cache(None)
def mapping(omega,z):
    return iir_map(omega,z)

def axis_bank(w, params):
    """w[time,xy]. Independent signed E/I projected drives. Midpoint RK2."""
    taux, caps = np.array(params).T
    caps = caps[:,None]
    h = (.05/20/taux)[:,None]
    out = np.empty((len(taux),len(w),2))
    e = np.zeros((len(taux),2))
    i = np.zeros_like(e)
    for t,u in enumerate(w):
        for _ in range(20):
            r = 3.2*e-3.36*i
            me = e+.5*h*(np.clip(r+u,-caps,caps)-e)
            mi = i+.5*h*(np.clip(r+.25*u,-caps,caps)-i)
            r = 3.2*me-3.36*mi
            e += h*(np.clip(r+u,-caps,caps)-me)
            i += h*(np.clip(r+.25*u,-caps,caps)-mi)
        out[:,t,:] = e/GAIN
    return out

def candidates(x):
    # Shape [candidate, frame, xy]; reuse solver and grids of the full study.
    for name in NEW[:2]:
        grid = trials(name[3:])
        gates = np.stack([discounted(x,g) for g in GATES],axis=1)
        def filtered(b,z):
            if name=='VarEMA': return ema(gates,b)
            return biquad(gates,mapping(b,z))
        arr = np.stack([filtered(b,z).transpose(1,0,2) for b,z,_ in grid])
        params = [(b,z,g,0.) for b,z,_ in grid for g in GATES]
        yield name, params, arr.reshape(len(params),len(gates),2)/x['sc']
    params = [(b,0.,0.,c) for b,z,_ in trials('BA4') for c in CAPS]
    arr = axis_bank(x['mean'],[(b,c) for b,z,g,c in params])/x['sc']
    yield 'AxisTune', params, arr
    mask = [i for i,p in enumerate(params) if p[-1]==10.]
    yield 'Axis10', [params[i] for i in mask], arr[mask]

@lru_cache(None)
def gram_and_map():
    L = [matrices()[500:-1],np.diff(matrices()[500:],n=3,axis=0)*.001/dt**3]
    # Match calibrate.grams via direct contraction, avoiding platform BLAS warnings.
    return [(np.einsum("tf,tg->fg",a,a,optimize=False)/len(a),a) for a in L]

def dev(seed):
    d = get_scene(seed,'index')
    c,_,_,_,p,_,sc = d
    assert sc==1.
    x = prep(d)
    y0 = basis(.48*p,p[0])
    targets = [y0[500:-1]-c[500:-1], jerk(y0)]
    frames = []
    for name,params,ys in candidates(x):
        a = pd.DataFrame(params,columns=['b','damping','gate','cap'])
        a['model'] = name
        for (H,A),Y,prefix in zip(gram_and_map(),targets,['e','j']):
            linear = 2.*np.einsum("tf,td->fd",A,Y,optimize=False)/len(Y)
            hv = np.einsum('ij,mjk->mik',H,ys,optimize=True)
            a[prefix+'2'] = np.einsum('mij,mij->m',ys,hv)
            a[prefix+'1'] = np.einsum('mij,ij->m',ys,linear)
            a[prefix+'0'] = rms(Y)**2
        frames.append(a)
    return pd.concat(frames,ignore_index=True)

def select(grid):
    # Same closed-form bounded least-squares gain as calibrate.select.
    a = grid.copy()
    goal = BUDGET*np.sqrt(a.j0.iloc[0])
    assert np.allclose(a.j0,a.j0.iloc[0]) and (a.j2>0).all() and (a.e2>0).all()
    a['budget'] = goal
    a['free_gain'] = -a.e1/(2*a.e2)
    a['jerk_gain'] = (-a.j1+np.sqrt(a.j1**2+4*a.j2*(goal**2-a.j0)))/(2*a.j2)
    a['gain'] = np.minimum(a.free_gain.clip(0.,2.),a.jerk_gain)
    a['dev_rms'] = np.sqrt(a.e0+a.gain*(a.e1+a.gain*a.e2))
    a['dev_j'] = np.sqrt(a.j0+a.gain*(a.j1+a.gain*a.j2))
    assert np.isfinite(a.select_dtypes('number')).all().all()
    assert (a.dev_j<=goal+1.e-7).all()
    new = a.loc[a.groupby('model').dev_rms.idxmin()].copy()
    old = pd.read_csv(OUT/'lock.csv').query('kind=="index" and rule=="tuned"')
    old = old.loc[old.model.isin(REF)].copy()
    assert np.allclose(old.budget,goal)
    old['gate'] = old.z
    old['damping'] = 0.
    old['cap'] = np.where(old.model=='BA16',old.ceiling,0.)
    cols = ['model','b','damping','gate','cap','gain','dev_rms','dev_j','budget']
    lock = pd.concat([old[cols],new[cols]],ignore_index=True)
    assert set(lock.model)==set(NEW+REF)
    a.to_csv(OUT/'extra_grid.csv',index=False)
    lock.to_csv(OUT/'extra_lock.csv',index=False)
    print(lock.round(6).to_string(index=False),flush=True)
    return lock

def coupled(seed, lock):
    d = get_scene(seed,'index')
    c,a,_,_,p,_,sc = d
    x = prep(d)
    assert sc==1.
    chosen = [r for r in lock.itertuples() if r.model.startswith('Axis')]
    params = [(r.b,r.cap) for r in chosen]
    # An infinite ceiling should give the original projected four-state solver.
    y = axis_bank(x['mean'],params+[(params[0][0],np.inf)])
    assert np.max(abs(y[-1]-four(x['mean'],params[0][0]))) < 1e-10
    ests = {r.model:v/sc for r,v in zip(chosen,y)}
    for r in lock.itertuples():
        if r.model=='VarEMA':
            ests[r.model] = ema(discounted(x,r.gate),r.b)/sc
        elif r.model=='VarIIR2':
            ests[r.model] = biquad(discounted(x,r.gate),mapping(r.b,r.damping))/sc
            assert np.allclose(ests[r.model],est(x,'EnergyLP',r.b,r.damping,r.gate)[0])
        elif r.model=='VarGate':
            ests[r.model] = est(x,'VarGate',r.b,r.gate)[0]
            assert np.allclose(ests[r.model],four(discounted(x,r.gate),r.b)/sc)
        elif r.model=='BA16':
            ests[r.model] = est(x,'BA16',r.b,0.,r.cap)[0]
    records = []
    for r in lock.itertuples():
        u = ests[r.model]
        tip,force = simulate(c,a,p,u,r.gain)
        diff = np.max(abs(tip-basis(.48*p+r.gain*u,p[0])))
        assert diff < 1.e-7
        records.append(dict(seed=seed,model=r.model,gain=r.gain,maxforce=np.max(abs(force)),
                            analytic_gap=diff,**score(c,tip)))
    return records

def paired(data):
    idx = np.random.default_rng(477106).integers(0,64,(20000,64))
    weights = np.stack([np.bincount(ii,minlength=64) for ii in idx])/64.
    values = {name:g.set_index('seed').sort_index()[MET] for name,g in data.groupby('model')}
    out = []
    for ref in REF:
        for model in NEW:
            dif = (values[model]-values[ref]).values
            val = np.einsum('ij,jk->ik',weights,dif,optimize=False)
            for j,m in enumerate(MET):
                lo,hi = np.percentile(val[:,j],[2.5,97.5])
                l8,h8 = np.percentile(val[:,j],[2.5/8,100-2.5/8])
                r = dif[:,j]
                out.append(dict(model=model,reference=ref,metric=m,diff=np.mean(r),
                                lo95=lo,hi95=hi,lo_bonf8=l8,hi_bonf8=h8,
                                nneg=np.sum(r < -1e-7),npos=np.sum(r > 1e-7)))
    return pd.DataFrame(out)

def main():
    check()
    assert list(DEV)==list(range(16)) and TEST==list(range(8600,8664))
    assert len(GATES)==13 and len(set(z for b,z,c in trials('IIR2')))==12
    with ProcessPoolExecutor(max_workers=3) as pool:
        grid = pd.concat(pool.map(dev,DEV),ignore_index=True)
        names = ['model','b','damping','gate','cap']
        assert (grid.groupby(names).size()==len(DEV)).all()
        lock = select(grid.groupby(names,as_index=False).mean(numeric_only=True))
        # Re-evaluate lock on dev seeds to catch a shape, gain or solver mismatch.
        tasks = [pool.submit(coupled,s,lock) for s in DEV]
        dc = pd.DataFrame([row for job in tasks for row in job.result()])
        dc.to_csv(OUT/'extra_dev_replay.csv',index=False)
        means = (dc[['rmse','jerk500']]**2).groupby(dc.model).mean()**.5
        assert np.allclose(means,lock.set_index('model').sort_index()[['dev_rms','dev_j']],rtol=1e-7)
        tasks = [pool.submit(coupled,s,lock) for s in TEST]
        test = pd.DataFrame([row for job in tasks for row in job.result()])
    old = pd.read_csv(OUT/'part0.csv').rename(columns={'name':'model'})
    for df in [test,old]:
        assert not df.duplicated(['model','seed']).any()
    assert (test.groupby('model').size()==len(TEST)).all()
    assert np.isfinite(test[MET]).all().all()
    def ref(df): return df[df.model.isin(REF)].set_index(['seed','model']).sort_index()[MET]
    assert np.allclose(ref(test),ref(old),rtol=1e-9,atol=1e-9)
    summary = test.groupby('model')[MET].mean()
    ci = paired(test)
    test.to_csv(OUT/'extra_test.csv',index=False)
    summary.to_csv(OUT/'extra_summary.csv')
    ci.to_csv(OUT/'extra_paired.csv',index=False)
    print(summary.round(5).to_string())
    print(ci.query('metric=="rmse"').round(6).to_string(index=False))
    print('Worst tip gap [mm]',test.analytic_gap.max(),'Peak force [N]',test.maxforce.max())
    print('Linear BA dc scale vs 1',3.52/1.16/GAIN,'IIR choices',len(trials('IIR2')))
    check()

if __name__=='__main__': main()
