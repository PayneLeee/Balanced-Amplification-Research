from task import *
from pick_grid import choose
from itertools import product
def sensor(e,seed,rep,sd,mapper):
 projector=frontend.RobotProjector(e.raw,size=(128,128))
 f=frontend.MotionFrontend(initial_search_area=(24,48,44,30))
 rng=np.random.default_rng(4271000+seed+100*rep)
 def view():
  rgb=e.frame();mask=projector.mask()
  j=rng.normal(0,sd,2);A=np.array([[1,0,j[0]],[0,1,j[1]]],np.float32)
  return cv2.warpAffine(rgb,A,(128,128),borderMode=cv2.BORDER_REFLECT_101),cv2.warpAffine(mask.astype(np.uint8),A,(128,128),flags=cv2.INTER_NEAREST).astype(bool)
 f.reset(*view())
 return (view,f)
def init_filter(mapper,name):
 m=name.replace('old','')
 verify.config[m]=verify.config[name] if name.endswith('old') else orig[m]
 pol=verify.ImageController(m,'Q3_Float64_Shake',0,'Test',1.4,4.2,.16,mapper,np.array([.05,.05]),.05,{},base['bias_xy_m'])
 pol.stride=1;pol.offset=0
 return pol
def live(e,initial,mapper,seed,r,m,delta,ids,folder):
 restore(e,initial)
 view,fr=sensor(e,seed,3,.25,mapper)
 filters={name:init_filter(mapper,name) for name in NAMES}
 k=r+delta
 def measure(t,c):
  u,meta=fr.step(*view())
  y=[]
  for pol in c:
   _,z=pol.step(t,u,meta,e.proprio()['eef_pos'])
   y.append(np.r_[z['position'][:2],z['ff'],z['jump_rejected']])
  return y
 for t in range(35):
  q=measure(t,filters.values())[0];drive(e,1.6*(q[:2]-e.proprio()['eef_pos'][:2]),.16,-1)
 check=snap(e);ref=copy.deepcopy((fr,filters,rng_live(view).bit_generator.state))
 for name in NAMES:
  fr,controllers,state=copy.deepcopy(ref)
  rng_live(view).bit_generator.state=state
  signal=np.zeros((74,5))
  class Feed:
   def __getitem__(self,idx):
    t=idx[0]
    if not used[t]:
     signal[t]=measure(t,[controllers[name]])[0]
     used[t]=True
    return signal[idx]
  used=np.zeros(74,bool)
  trace=rollout(e,check,Feed(),k,m,ids)
  assert used.sum()==k+3-35
  np.savez_compressed(folder/f'{m}_{delta}_{name}.npz',tr=trace,signal=signal)
def rng_live(view):
 return next(x.cell_contents for x in view.__closure__ if isinstance(x.cell_contents,np.random.Generator))
def fork(e,signal):
 for t in range(35):drive(e,1.6*(signal[t,:2]-e.proprio()['eef_pos'][:2]),.16,-1)
 return snap(e)
def evaluate(seed,speed,m,d,stage):
 os.environ['SERVO_EPISODE_DIR']=str(Path('cache')/str(os.getpid()))
 e=scene(seed,speed)
 verify_env.r.has_platform_contact=lambda *args:(False,[])
 initial=snap(e)
 M=e.raw.sim.model._model
 ids=[{i for i in e.robot_geoms if ('finger'+str(j)) in str(M.geom(i).name)}for j in (1,2)]
 assert all(ids)
 n=3 if stage=='test' else 1
 mapper=CameraPlaneMapper.from_env(e,size=128,plane_z=.04)
 frames=[]
 for t in range(74):
  frames.append((e.frame(),e.position(),e.reversal))
  e.step(np.r_[np.zeros(6),-1])
 ref=np.array([x[1] for x in frames]);r=int(np.where([x[2] for x in frames])[0][2])
 assert 48<=r<=54
 def get_signals(rep):
  restore(e,initial)
  pr=frontend.RobotProjector(e.raw,size=(128,128))
  f=frontend.MotionFrontend(initial_search_area=(24,48,44,30))
  rng=np.random.default_rng(4271000+seed+rep*100)
  def get(rgb,mask):
   j=rng.normal(0,.25,2);A=np.array([[1,0,j[0]],[0,1,j[1]]],np.float32)
   return cv2.warpAffine(rgb,A,(128,128),borderMode=cv2.BORDER_REFLECT_101),cv2.warpAffine(mask.astype(np.uint8),A,(128,128),flags=cv2.INTER_NEAREST).astype(bool)
  obs=[]
  for t,(rgb,p,w) in enumerate(frames):
   if t==0:f.reset(*get(rgb,masks[0]))
   u,meta=f.step(*get(rgb,masks[t]))
   obs.append((u,meta,p,w))
  sigs={name:signal_for(obs,mapper,name)for name in NAMES+['BA','IIR2','EMA']}
  return obs,sigs
 restore(e,initial)
 proj=frontend.RobotProjector(e.raw,size=(128,128))
 masks=[]
 for t in range(74):
  masks.append(proj.mask())
  assert np.max(abs(ref[t]-e.position()))<1e-7
  e.step(np.r_[np.zeros(6),-1])
 try:
  for rep in range(n):
   path=Path(stage)/f'{seed}_{rep}_{speed}_0.25'
   path.mkdir(exist_ok=True,parents=True)
   obs,sigs=get_signals(rep)
   np.savez_compressed(path/'source.npz',ref=ref,rev=r,U=np.stack([u for u,meta,p,v in obs]),centers=np.stack([meta['center_xy'] for u,meta,p,v in obs]),**sigs)
   check=fork(e,sigs['BA60'])
   assert np.max(abs(e.position()-ref[35]))<1.e-6
   jobs=[(m,d,name) for name in NAMES]
   if rep==0:
    jobs+=[(0,d,'BA60')]
    if stage=='test':
     jobs+=[(m,d,name)for name in ('BA','IIR2','EMA')]
     jobs+=[(h,t,name)for h,t,name in product([m,1 if m!=1 else 3],[d,10 if d!=10 else 2],NAMES) if (h,t)!=(m,d)]
    if stage=='slow':
     jobs+=[(m,d,name,.048,1.6,10)for name in NAMES]
   for h,t,name,*args in jobs:
    file=path/('_'.join(map(str,[h,t,name,*args]))+'.npz')
    if file.exists():continue
    tr=rollout(e,check,sigs[name],r+t,h,ids,35,*args)
    assert np.isfinite(tr).all()
    np.savez_compressed(file,tr=tr)
   print('complete',stage,seed,rep,time.time(),flush=True)
  if stage=='test':
   path=Path('live')/f'{seed}_3_{speed}_0.25'
   path.mkdir(exist_ok=True,parents=True)
   np.savez_compressed(path/'source.npz',ref=ref,rev=r)
   live(e,initial,mapper,seed,r,m,d,ids,path)
   print('complete live',seed,time.time(),flush=True)
 finally:e.close()
if __name__=='__main__':
 spec=json.load(open('selected.json'))
 m=spec['m'];d=spec['d']
 stage=sys.argv[1]
 for i in range(12+int(sys.argv[2]),50,12):
  evaluate(i,.14 if stage=='test' else .09,m,d,stage)
