from pathlib import Path
import numpy as np, pandas as pd, json, os
os.chdir(Path(__file__).resolve().parent)
d=pd.read_csv("episodes.csv")
p=d.query('stage=="test" and gap==0 and T==100 and model in ["BA","EMA","IIR2","AB","KF"]')
assert p.strict.sum()==p.success.sum()
assert p.groupby('model').success.sum().to_dict()==dict(BA=111,IIR2=111,EMA=110,AB=111,KF=111)
assert d.query('stage=="slow"').success.min()==1
for seed in range(12,50):
 f=Path(f'second/{seed}_4_0.09_0.25/source.npz')
 with np.load(f)as k:
  inputs=[k['U']]
  for rep in [5,6,7]:
   with np.load(f'repeat/{seed}_{rep}_0.09_0.25/source.npz')as a:
    np.testing.assert_allclose(k['ref'],a['ref'],atol=1e-8)
    inputs.append(a['U'])
  assert len(set(x.tobytes()for x in inputs))==4
for stage in ['live','live2']:
 r=d[d.stage==stage]
 assert all(r.groupby('seed').model.nunique()==5)
 assert r['lead'].nunique()==1
print('All checkpoint, variation and pair checks passed.')
