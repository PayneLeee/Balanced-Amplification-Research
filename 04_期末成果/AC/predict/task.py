from pilot import *
from common7 import FrozenFilter,DIR
import hashlib
orig=verify.config.copy()
verify.config.update(IIR2old=[14,.85],EMAold=[.35,0])
# select frozen parameters through original model names
def signal_for(obs,mapper,m):
 name=m.replace('old','')
 verify.config[name]=verify.config[m] if m.endswith('old') else orig[name]
 return signals(obs,mapper,name)
NAMES=['BA60','IIR2old','EMAold','AB','KF']
def build(seed,speed,rep,noise):
 e=scene(seed,speed)
 # suppress repeated diagnostic scans only, not contacts or carrier physics
 verify_env.r.has_platform_contact=lambda *args: (False,[])
 initial=snap(e)
 obs,mapper=observe(e,4271000+seed+rep*100,noise,74)
 turns=np.where([r for u,meta,p,r in obs])[0]
 r=int(turns[np.argmin(abs(turns-51))]);assert 48<=r<=54
 ref=np.stack([p for u,m,p,w in obs])
 sigs={m:signal_for(obs,mapper,m) for m in NAMES+['BA','IIR2','EMA']}
 restore(e,initial)
 for t in range(35):
  a=e.proprio()['eef_pos'];drive(e,1.6*(sigs['BA60'][t,:2]-a[:2]),.16,-1)
 assert np.max(abs(e.position()-ref[35]))<1.e-6
 common=snap(e)
 M=e.raw.sim.model._model
 ids=[{i for i in e.robot_geoms if ('finger'+str(j)) in str(M.geom(i).name)}for j in (1,2)]
 assert all(ids),[M.geom(i).name for i in e.robot_geoms]
 return e,common,ref,r,sigs,ids,obs
def rollout(e,pre,s,k,m,ids,start=35,depth=.048,kp=1.6,lead=8,hold=2):
 restore(e,pre)
 trace=[]
 for t in range(start,k+23):
  arm=e.proprio()['eef_pos'];p=e.position()
  sim=e.raw.sim; pairs=set()
  for c in sim.data.contact[:sim.data.ncon]:
   a,b=c.geom1,c.geom2
   if a in e.target_geoms:pairs.add(b)
   if b in e.target_geoms:pairs.add(a)
  touch=bool(pairs & e.robot_geoms)
  both=all(bool(g & pairs) for g in ids)
  trace.append(np.r_[t,arm,p,touch,e.proprio()['gripper_qpos'][0],both,e.reversal])
  xy=kp*(s[t,:2]+m*s[t,2:4]-arm[:2]) if t<=k+hold else np.zeros(2)
  z=.16 if t<k-lead else depth if t<k+7 else .20
  drive(e,xy,z,1 if t>=k else -1)
 return np.array(trace)
def runone(seed,speed,rep,noise,stage,jobs):
 path=Path(stage)/f'{seed}_{rep}_{speed}_{noise}';path.mkdir(exist_ok=True,parents=True)
 before=time.time()
 e,check,ref,r,sigs,ids,obs=build(seed,speed,rep,noise)
 np.savez_compressed(path/'source.npz',ref=ref,rev=r,U=np.stack([u for u,meta,p,v in obs]),centers=np.stack([meta['center_xy'] for u,meta,p,v in obs]),**sigs)
 print('ready',seed,r,'s',time.time()-before)
 try:
  for m,delta,name,*args in jobs:
   file=path/('_'.join(map(str,[m,delta,name,*args]))+'.npz')
   if file.exists():continue
   k=r+delta
   tr=rollout(e,check,sigs[name],k,m,ids,35,*args)
   a=k-35
   good=(tr[-5:,6]>ref[0,2]+.04)&(tr[-5:,7]>0)
   success=int(good.all());err=np.linalg.norm(tr[a,1:3]-tr[a,4:6])*1000
   first=np.flatnonzero(tr[:,7]);first=int(tr[first[0],0]-r) if len(first) else -99
   assert np.isfinite(tr).all()
   if stage=='dev' and seed==0 and not (path/'retest').exists():
    test=rollout(e,check,sigs[name],k,m,ids,35,*args)
    print('restore check',np.max(abs(tr-test)));np.testing.assert_allclose(tr,test,atol=1e-8);(path/'retest').touch()
   np.savez_compressed(file,tr=tr)
   print('row',seed,rep,speed,noise,m,delta,name,success,round(err,4),first,int(tr[-5:,9].all()),round(time.time()-before,1))
 finally:e.close()
if __name__=='__main__':
 stage=sys.argv[1];worker=int(sys.argv[2]);jobs=[]
 if stage=='dev':
  for delta in [4,2,6,0,10,16]:
   for m in [2,4,0,1,3,5]:
    for model in (NAMES if m else ['BA60']):jobs.append([m,delta,model])
  runone(worker,.14,0,.25,stage,jobs)
 else:
  for spec in json.load(open(stage+'.json'))[worker]:runone(*spec[:4],stage,spec[4])
