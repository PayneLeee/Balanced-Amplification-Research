"""Run both original visual controllers on identical observation histories."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys
base=Path(__file__).resolve().parent
ff=base.parents[1]/'原始记录/抓取'
sys.path.insert(0,str(ff))
from run_episode import VisualVelocityProvider,load_locks,CameraPlaneMapper,clip_world_delta_xy
locks=load_locks(ff/'locked_params_v2_1.json')
rows=[]
for path in sorted((ff/'clean_episodes').glob('*_v0.09*.json')):
 j=json.loads(path.read_text())
 if j['mode'] not in ['BA-FF','IIR2-FF']:continue
 m=j['mapper'];mapper=CameraPlaneMapper(m['position'],m['rotation_camera_to_world'],m['fovy_degrees'],tuple(m['size']),m['plane_z'])
 with np.load(path.with_suffix('.npz')) as a:
  p=a['target_position'][:,:2];u=a['U'];tr=a['track_xy'];pre=a['pre_contact']
  close=np.flatnonzero(a['action'][:,-1]>0)[0];rev=np.flatnonzero(a['true_reversal'])[0]
  archived=a['ff_delta_world_xy']
 truth=np.diff(p,axis=0)*1000
 for model in ('BA','IIR2'):
  v=VisualVelocityProvider(model,locks,mapper)
  for i in range(close+1):
   vraw,_,_,_,ok=v.step(i,u[i],tr[i]);xy,_=clip_world_delta_xy(vraw)
   if j['mode']==model+'-FF':np.testing.assert_allclose(xy,archived[i],atol=1e-9,rtol=1e-6)
   if i<rev:continue
   rows.append(dict(seed=j['seed'],source=j['mode'],model=model,rel=i-rev,until=close-i,precontact=pre[i],available=int(ok),error=np.linalg.norm(xy*1000-truth[i-1]),forecast=np.linalg.norm(xy*1000-truth[i]),correct=int(xy@truth[i-1]>0)))
d=pd.DataFrame(rows);d.to_csv(base/'replay.csv',index=False)
assert d.seed.nunique()==20 and len(d.groupby(['source','model','seed']))==80
rng=np.random.default_rng(12);stats=[]
for name,sel in [('first',d.rel<3),('middle',d.rel.between(3,9)),('late',d.rel.between(10,14)),('close',d.until==0),('before_close',d.until.between(1,3)),('all_pre',d.precontact)]:
 h=d[sel];m=h.groupby(['seed','source','model'])[['error','forecast','correct']].mean().groupby(['seed','model']).mean().unstack()
 for feat in ['error','forecast','correct']:
  v=m[feat];z=v.BA-v.IIR2
  stats.append([name,feat,len(z),h.precontact.mean(),h.available.mean(),v.BA.mean(),v.IIR2.mean(),z.mean(),*np.percentile(rng.choice(z,(10000,len(z))).mean(1),[2.5,97.5])])
S=pd.DataFrame(stats,columns='window metric seeds precontact available BA IIR2 delta lo hi'.split())
S.to_csv(base/'replay_summary.csv',index=False);print(S.round(3).to_string(index=False))
