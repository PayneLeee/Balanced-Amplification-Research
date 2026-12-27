from pathlib import Path
import numpy as np, os, copy, time, sys, json, cv2
import verify_env,verify,frontend,mujoco
from velocity_feedforward import CameraPlaneMapper,own_controller
cv2.setNumThreads(1)
base=json.load(open('reference.json'))['spec']
def scene(seed,speed):
 os.environ['SERVO_EPISODE_DIR']=str(Path('cache')/str(os.getpid()))
 e=verify_env.DynamicEnv(init=seed,speed=speed,phase_seconds=6.,camera_size=128,period=1.)
 return e
def snap(e):
 return (copy.copy(e.raw.sim.data._data),copy.deepcopy({k:v for k,v in vars(e).items() if k not in ('raw','task','close')}),own_controller(e).goal_ori.copy(),e.raw.env.timestep,e.raw.env.cur_time,e.raw.robots[0].gripper.current_action.copy())
def restore(e,s):
 data,attrs,ori,ts,tm,cur=s
 e.raw.sim.data._data=copy.copy(data)
 vars(e).update(copy.deepcopy(attrs));own_controller(e).goal_ori=ori.copy()
 e.raw.env.timestep,e.raw.env.cur_time,e.raw.env.done=ts,tm,False
 e.raw.robots[0].gripper.current_action=cur.copy()
def observe(e,seed,sd=0,n=67):
 mapper=CameraPlaneMapper.from_env(e,size=128,plane_z=.04)
 projector=frontend.RobotProjector(e.raw,size=(128,128));f=frontend.MotionFrontend(initial_search_area=(24,48,44,30))
 rng=np.random.default_rng(seed)
 def view():
  rgb=e.frame();mask=projector.mask()
  if sd:
   j=rng.normal(0,sd,2);A=np.array([[1,0,j[0]],[0,1,j[1]]],np.float32)
   rgb=cv2.warpAffine(rgb,A,(128,128),borderMode=cv2.BORDER_REFLECT_101)
   mask=cv2.warpAffine(mask.astype(np.uint8),A,(128,128),flags=cv2.INTER_NEAREST).astype(bool)
  return rgb,mask
 f.reset(*view())
 obs=[]
 for t in range(n):
  u,meta=f.step(*view())
  obs.append((u,meta,e.position(),e.reversal))
  e.step(np.r_[np.zeros(6),-1])
 return obs,mapper
def signals(obs,mapper,model):
 c=verify.ImageController(model,'Q3_Float64_Shake',0,'Test',1.4,4.2,.15,mapper,np.array([.05,.05]),.05,{},base['bias_xy_m'])
 c.stride=1;c.offset=0
 out=[]
 for t,(u,meta,p,r) in enumerate(obs):
  a,z=c.step(t,u,meta,np.zeros(3))
  out.append(np.r_[z['position'][:2],z['ff'],z['jump_rejected']])
 return np.array(out)
def drive(e,xy,z,grip):
 arm=e.proprio()['eef_pos']
 e.step(np.r_[np.clip(xy/.05,-1,1),np.clip(1.75*(z-arm[2])/.05,-1,1),0,0,0,grip])
def run(e,signal,k,m,depth=.048,debug=False,start=0):
 trace=[]
 for t in range(start,k+23):
  arm=e.proprio()['eef_pos'];p=e.position()
  contact=e.truth()['robot_target_contact']
  gap=arm[:2]-p[:2]
  trace.append(np.r_[t,arm,p,contact,e.proprio()['gripper_qpos'][0]])
  i=min(t,k+2)
  d=signal[i,:2]+m*signal[i,2:4]-arm[:2]
  xy=1.6*d if t<=k+2 else np.zeros(2)
  z=.16 if t<k-10 else depth if t<k+7 else .20
  drive(e,xy,z,1 if t>=k else -1)
  if debug and t>=k-12:print(t, np.round(np.r_[arm[2],p[2],gap,signal[i,:2]-p[:2],trace[-1][-1]]*1000,1),int(contact))
 return np.array(trace)
if __name__=='__main__':
 start=time.time()
 e=scene(int(sys.argv[1]),.14)
 init=snap(e);print('setup',time.time()-start)
 obs,mapper=observe(e,0)
 print('turns',np.where([r for u,m,p,r in obs]),'vis',time.time()-start)
 signal=signals(obs,mapper,'BA60')
 print('err',np.round(1000*(signal[40:60,:2]-np.array([p[:2] for u,m,p,r in obs])[40:60]),2))
 restore(e,init)
 run(e,signal,52,2,start=0,debug=True)
 print('first',time.time()-start)
 for k in [48,52,56]:
  for m in [0,1,2,3,4]:
   restore(e,init);tr=run(e,signal,k,m)
   print(k,m, 'end',np.round(1000*tr[-1,[3,6,8]],1),'diff',np.round((tr[k,1:3]-tr[k,4:6])*1000,2),'contact',np.where(tr[:,7])[0][:3],round(time.time()-start,1))
 e.close()
