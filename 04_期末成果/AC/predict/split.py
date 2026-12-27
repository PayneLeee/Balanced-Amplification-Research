from task import *
from test import sensor,init_filter
assert json.load(open('selected.json'))['d']==0
def audit(seed):
 path=Path('split')/str(seed)
 path.mkdir(exist_ok=True,parents=True)
 orig=Path(f'test/{seed}_0_0.14_0.25')
 ref=np.load(orig/'source.npz');r=int(ref['rev'])
 signal=ref['BA60']
 e=scene(seed,.14)
 verify_env.r.has_platform_contact=lambda *args:(False,[])
 init=snap(e)
 M=e.raw.sim.model._model;ids=[{i for i in e.robot_geoms if ('finger'+str(j)) in str(M.geom(i).name)}for j in (1,2)]
 assert all(ids)
 try:
  for t in range(35):drive(e,1.6*(signal[t,:2]-e.proprio()['eef_pos'][:2]),.16,-1)
  check=snap(e)
  control=rollout(e,check,signal,r,2,ids)
  np.testing.assert_allclose(control,np.load(orig/'2_0_BA60.npz')['tr'],atol=1e-8,rtol=1e-9)
  for key in ('before','after'):
   x=signal.copy()
   if key=='before':x[r:,2:4]=0
   else:x[:r,2:4]=0
   tr=rollout(e,check,x,r,2,ids)
   source=control if key=='before' else np.load(orig/'0_0_BA60.npz')['tr']
   np.testing.assert_allclose(tr[:r-34],source[:r-34],rtol=1e-9,atol=1e-8)
   np.savez_compressed(path/(key+'.npz'),tr=tr)
  restore(e,init)
  mapper=CameraPlaneMapper.from_env(e,size=128,plane_z=.04)
  view,f=sensor(e,seed,3,.25,mapper)
  pol=init_filter(mapper,'BA60')
  def measure(t):
   u,meta=f.step(*view())
   _,z=pol.step(t,u,meta,e.proprio()['eef_pos'])
   return np.r_[z['position'][:2],z['ff'],z['jump_rejected']]
  for t in range(35):drive(e,1.6*(measure(t)[:2]-e.proprio()['eef_pos'][:2]),.16,-1)
  cache={}
  class Feed:
   def __getitem__(self,idx):
    t=idx[0]
    if t not in cache:cache[t]=measure(t)
    return cache[t][idx[1]]
  tr=rollout(e,snap(e),Feed(),r,0,ids)
  original=np.load(f'live/{seed}_3_0.14_0.25/2_0_BA60.npz')
  np.testing.assert_allclose(tr[0],original['tr'][0],rtol=1e-9,atol=1e-8)
  np.testing.assert_allclose(cache[35],original['signal'][35],atol=1e-8)
  np.savez_compressed(path/'live0.npz',tr=tr,visual=np.stack(list(cache.values())))
  print('OK',seed,time.time(),flush=True)
 finally:e.close()
if __name__=='__main__':
 for i in range(12+int(sys.argv[2]),50,12):
  audit(i)
