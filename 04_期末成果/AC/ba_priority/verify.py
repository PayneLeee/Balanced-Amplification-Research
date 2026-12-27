"""Read-only check of packet, stored results, paired uncertainty, and robot replay."""
from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
from trial import sim, b
from sweep import choose
from budget import best_dev

def read(name): return pd.read_csv(name+'.csv', float_precision='round_trip')
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def same(a,b): np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-9,equal_nan=True)

if not __debug__: raise RuntimeError('Enable Python assertions')
assert Path.cwd().resolve()==Path(__file__).resolve().parent
if '--recomputed' not in sys.argv:
    root=Path('../..')
    for p,h in json.loads((root/'checksums.json').read_text()).items(): assert digest(root/p)==h,p
for p,h in json.load(open('manifest.json')).items(): assert digest(p)==h,p
print('OK  Original trial manifest and required input files')
x=read('test');d=read('dev');p=read('paired')
assert sorted(d.seed.unique())==list(range(16))
for tab,summary,lock in [('test','means','locked'),('sweep','sweep_means','sensitive_lock'),('cap_eval','cap_means','cap_lock')]:
    z=read(tab);keys=['phase','model']+([] if tab=='test' else ['cap'])
    assert not z.duplicated(keys+['seed']).any()
    assert z.groupby(keys).size().eq(64).all() and sorted(z.seed.unique())==list(range(68100,68164))
    one=read(summary).set_index(keys).sort_index()
    actual=z.groupby(keys)[one.columns.tolist()].mean().sort_index()
    assert actual.index.equals(one.index)
    same(one.to_numpy(),actual.to_numpy())
    locked=read(lock).set_index(keys).sort_index()
    assert locked.index.equals(one.index)
    same(z.groupby(keys)[['setting','gain']].mean().sort_index().to_numpy(),locked[['setting','gain']].to_numpy())
    if tab!='test':
        base=x[x.phase.isin(['main','tuned'])].set_index(['phase','model','seed']).sort_index()
        if tab=='sweep':
            ref=z[(z.cap==1.) & (z.phase!='cross')].set_index(['phase','model','seed']).sort_index()
            for c in ['cover','rmse','jerk']: same(ref[c],base[c])
        alt=(choose if tab=='sweep' else best_dev)(d).set_index(keys).sort_index()
        np.testing.assert_allclose(alt[['setting','gain']],locked[['setting','gain']],atol=2e-5,rtol=1e-5)
    print('OK ',tab,len(z),'paired trials;',len(one),'configurations')
r=x[x.phase=='main']
g=r.pivot(index='seed',columns='model',values='cover')
idx=np.random.default_rng(68100).integers(64,size=(20000,64))
for m in ['EMA','FNA']:
    s=p[(p.phase=='main')&(p.metric=='cover')&(p.control==m)].iloc[0]
    diff=(g.BA-g[m]).to_numpy()
    lo,hi=np.percentile(diff[idx].mean(1),[1.25,98.75])
    same([diff.mean(),lo,hi,float((diff>1.e-7).sum())],[s.ba_minus_control,s.lo,s.hi,s.plus])
    print(f'OK  BA minus {m}: {diff.mean():.3f} pp [{lo:.3f}, {hi:.3f}], 97.5%')
z=r[r.model.isin(['BA','EMA','FNA'])].pivot(index='seed',columns='model',values=['cover','jerk','rmse'])
seed=int(Path('example.txt').read_text())
assert seed==(((z-z.mean())/z.std())**2).sum(axis=1).idxmin()
for v in r[r.seed==seed].itertuples():
    with np.load(f'runs/{seed}_{v.model}.npz',allow_pickle=False) as f:
        a=b.score(f,f['board_y'])
        for k in ['rmse','jerk','jerk500','cover','longest']:same(a[k],getattr(v,k))
    t=sim(seed,'weave',v.model,v.setting,v.gain)
    for k,eps in [('cover',.15),('rmse',.002),('jerk',.002),('jerk500',.02)]:
        assert abs(t[k]-getattr(v,k)) < eps,(v.model,k,t[k],getattr(v,k))
    print(f'OK  MuJoCo {seed} {v.model:4s}  {t["cover"]:.3f}%  {t["rmse"]:.4f} mm')
print('PASS')
