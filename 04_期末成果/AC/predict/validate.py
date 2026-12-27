"""Independently check timing, eligibility, model inputs, locked selection and scores."""
from pathlib import Path
import os,hashlib,json,pandas as pd,numpy as np
from collections import defaultdict
from pick_grid import choose
from choose_extra import extra
os.chdir(Path(__file__).resolve().parent)
for name in ['dev','fixed','selected','secondary','repeat-fixed']:
 for line in Path(name+'.lock').read_text().splitlines():
  h,f=line.split()
  assert h==hashlib.sha256(Path(f).read_bytes()).hexdigest(),f
assert choose()==json.load(open('selected.json'))
assert extra()==json.load(open('secondary.json'))
df=pd.read_csv('episodes.csv')
keys=['stage','seed','rep','speed','T','gap','lead','model']
df=df.set_index(keys)
assert df.index.is_unique
seen=set()
audit=defaultdict(list)
for stage in ['dev','extra','test','second','live','slow','repeat','live2']:
 for folder in sorted(Path(stage).glob('*_*')):
  seed,rep,v,noise=folder.name.split('_')
  with np.load(folder/'source.npz') as src:
   r=int(src['rev']);ref=src['ref']
   axis=ref[r-1,:2]-ref[r-3,:2]
   assert np.dot(axis,ref[r,:2]-ref[r-1,:2])<0
   if stage not in ('live','live2'):
    for model in ['IIR2old','EMAold','AB','KF','BA','IIR2','EMA']:
     np.testing.assert_allclose(src['BA60'][:,:2],src[model][:,:2])
    assert np.isfinite(src['U']).all()
   shared=None
   for file in folder.glob('*_*.npz'):
    m,delta,name,*args=file.stem.split('_');k=r+int(delta);h=int(m)*50
    tag={'BA60':'BA','BA':'BA72','IIR2':'IIR2matched','IIR2old':'IIR2','EMA':'EMAmatched','EMAold':'EMA'}.get(name,name) if h else 'none'
    lead=int(args[2])*50 if args else 400
    key=(stage,int(seed),int(rep),float(v),h,int(delta)*50,lead,tag)
    assert key not in seen
    seen.add(key)
    rec=df.loc[key]
    with np.load(file) as d:
     tr=d['tr']
     if stage in ('live','live2'):assert np.isfinite(d['signal']).all()
    if shared is None:shared=tr[0].copy()
    np.testing.assert_allclose(tr[0],shared,atol=1e-9)
    assert (tr[:,9]<=tr[:,7]).all()
    assert tr[0,0]==35 and tr[-1,0]==k+22
    tail=tr[tr[:,0]>=k+18]
    assert len(tail)==5 and rec.success==int(tail[:,7].min()>0 and tail[:,6].min()-ref[0,2]>.04)
    assert rec.strict==int(rec.success and tail[:,9].min()>0)
    start=tr[tr[:,0]==k][0];np.testing.assert_allclose(np.linalg.norm(start[1:3]-start[4:6])*1e3,rec.close_mm,rtol=1.e-6)
    free=tr[:,0]<min([t for t,c in tr[:,[0,7]] if c]+[k+23])-1
    free &= tr[:,0]<len(ref)
    audit[stage].append(np.max(np.linalg.norm(tr[free,4:7]-ref[tr[free,0].astype(int)],axis=1))*1000)
assert len(seen)==len(df)
print('Verified',len(seen),'trials. Pre-contact deviation from free trajectory (excluding last pre-contact frame, mm):')
for s,x in audit.items():print(s,len(x),np.percentile(x,[50,95,100]).tolist())
for f in Path('replay').glob('*.json'): assert json.loads(f.read_text())['diff']<1.e-7
print('Video replay validated.')
