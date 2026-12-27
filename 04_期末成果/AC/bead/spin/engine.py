from core import *
import mujoco as mj
from functools import lru_cache
XML="""<mujoco model="inspection">
<option timestep=".002" gravity="0 0 -9.81" integrator="Euler"/>
<worldbody>
 <body name="probe" pos="0 0 .035">
  <joint name="x" type="slide" axis="1 0 0"/>
  <joint name="y" type="slide" axis="0 1 0"/>
  <inertial pos="0 0 0" mass=".65" diaginertia=".002 .002 .002"/>
  <geom type="cylinder" size=".008 .012" contype="0" conaffinity="0"/>
 </body>
 <body name="stage" mocap="true" pos="0 0 -.006">
  <geom type="cylinder" size=".04 .006" contype="0" conaffinity="0"/>
 </body>
</worldbody>
<actuator><motor joint="x" ctrlrange="-50 50"/><motor joint="y" ctrlrange="-50 50"/></actuator>
</mujoco>"""
@lru_cache(1)
def robot():return mj.MjModel.from_xml_string(XML)
def simulate(center,angle,pos,disp,gain,kp=.48,rate=24.):
 m=robot();d=mj.MjData(m)
 ref=kp*pos+gain*disp
 x=np.empty((len(t),2));force=np.empty_like(x)
 # Position of the prescribed workpiece is used for scene geometry and scoring only.
 board=np.column_stack((center*.001,angle*0-.006))
 quat=np.column_stack((np.cos(angle/2),angle*0,angle*0,np.sin(angle/2)))
 q=d.qpos;v=d.qvel;tor=d.ctrl; mo=d.mocap_pos[0];mq=d.mocap_quat[0];mass=.65*rate
 q[:]=pos[0]*.001
 for i in range(len(t)):
    mo[:]=board[i];mq[:]=quat[i]
    x[i]=q
    if i%25==0:cmd=(ref[i//25]*.001-kp*q)/F
    tor[0]=mass*(cmd[0]-v[0]);tor[1]=mass*(cmd[1]-v[1])
    force[i]=tor
    if i!=len(t)-1:mj.mj_step(m,d)
 assert np.max(np.abs(force))<50. and np.max(abs(x))<.07
 return x*1000,force
@lru_cache(1)
def matrices():
 # Exact linear map for the dev sweep. Basis responses include servo steps inside the camera interval.
 v=np.zeros(141);x=np.zeros(141);out=[]
 for j in range(len(t)):
    out.append(x.copy())
    if j%25==0:
        z=-.48*x;z[j//25]+=1;cmd=z/.05
    v+=.002*24*(cmd-v);x+=.002*v
 return np.array(out)
def baseline(ref):
 return np.einsum('ft,ti->fi',matrices(),ref)
def basis(ref,x0):
 return x0+baseline(ref-.48*x0)
def jerk(z,sub=1):return .001*np.diff(z[500::sub],n=3,axis=0)/(sub*.002)**3
def score(center,tip):
 err=np.linalg.norm((tip-center)[500:-1],axis=1)
 return dict(rmse=np.mean(err**2)**.5,med=np.median(err),p95=np.percentile(err,95),jerk500=rms(jerk(tip)),jerk20=rms(jerk(tip,25)),**{'in%d'%v:100*np.mean(err<=v) for v in (1,2,3,4,5)})
if __name__=='__main__':
 import time
 c,a,l,pt,p,v=scene(0,'index')
 z=full(encode(v,16))[0]
 w=simulate(c,a,p,z,1)
 y=basis(.48*p+z,p[0]);print(np.max(abs(y-w[0])),score(c,w[0]))
 start=time.perf_counter()
 for i in range(20):w=simulate(c,a,p,z,.9)
 print('per simulation:',(time.perf_counter()-start)/20)
