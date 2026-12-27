from stats import *
from pathlib import Path
import os,hashlib
os.chdir(Path(__file__).resolve().parent)
for line in Path('split.lock').read_text().splitlines():
 digest,name=line.split()
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
rows=[]
for seed in range(12,50):
 base=Path(f'test/{seed}_0_0.14_0.25')
 src=np.load(base/'source.npz');k=int(src['rev'])
 z=src['ref'][0,2]
 data={key:np.load(f'split/{seed}/{key}.npz')['tr'] for key in ('before','after','live0')}
 data['all']=np.load(base/'2_0_BA60.npz')['tr']
 data['none']=np.load(base/'0_0_BA60.npz')['tr']
 data['live']=np.load(f'live/{seed}_3_0.14_0.25/2_0_BA60.npz')['tr']
 for a,b,t in [('all','before',k-34),('after','none',k-34),('live','live0',1)]:
  np.testing.assert_allclose(data[a][:t],data[b][:t],rtol=1e-9,atol=1e-8)
 for group,v in data.items():
  assert np.isfinite(v).all() and (v[:,9]<=v[:,7]).all() and v[-1,0]==k+22
  tail=v[-5:]
  ok=int(tail[:,6].min()>z+.04 and tail[:,7].min()>0)
  at=v[k-35]
  rows.append(dict(seed=seed,mode=group,success=ok,strict=int(ok and tail[:,9].min()>0),gap_mm=1000*np.linalg.norm(at[1:3]-at[4:6]),grip_z_mm=1000*at[3],obj_z_mm=1000*(v[-1,6]-z)))
d=pd.DataFrame(rows);d.to_csv('ablation_trials.csv',index=False)
g=d.groupby('mode').agg(n=('success','count'),wins=('success','sum'),both=('strict','sum'),gap=('gap_mm','mean'),height=('grip_z_mm','mean'),lift=('obj_z_mm','mean'))
print(g.round(3));g.to_csv('ablation_rates.csv')
w=d.pivot(index='seed',columns='mode',values='success')
res=[]
for a,b in [('all','none'),('before','none'),('after','none'),('all','before'),('all','after'),('live','live0')]:
 x=w[[a,b]].rename(columns={a:'BA'})
 res.append(dict(first=a,**paired(x,b)))
y=pd.DataFrame(res);y['holm6']=holm(y.p)
y.to_csv('ablation_diff.csv',index=False)
print(y.round(5).to_string(index=False))
