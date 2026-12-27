"""Flange spray pass. XY definitions mm, physical arm SI, trajectories at 500 Hz. Camera rate 20 Hz."""
from network import *
from scipy.spatial.transform import Rotation
import mujoco as mj
from dataclasses import dataclass

KP=.48; RATE=24.; DURATION=3.; PRE=1.2
T=np.round(np.arange(-600,1501)*dt,6);START=600
WIDTH=10.5;R0=41.;GAP=.150
# Aim slightly outside the mid-radius to compensate for the angular integration of a circular footprint.
AIM=R0+WIDTH**2/(2*R0)
HEIGHT=.1+GAP
Rin=33.;Rout=49.
class Obs:pass
def center_motion(seed,mode='line',rpm=40.,speed=50.,wobble=1.,jitter=.10,n=16,sym=False,cam=False):
    rng=np.random.default_rng([29916,int(seed)])
    p=Obs();p.seed=seed;p.aim=np.array([AIM,0.]);p.mode=mode
    theta,phase,kphase,rphase,beta,op=rng.uniform(0,2*np.pi,6)
    sign=rng.choice([-1,1])
    # Adjacent parts can have different spindle orientations. A single fixture turns consistently.
    v=rng.uniform(.9,1.1)*speed
    # Mild periodic chain velocity ripple, eccentric hub placement and lateral runout.
    vv=v*(1+rng.uniform(.01,.04)*np.sin(2*np.pi*rng.uniform(.6,1.5)*T+phase))
    if mode in ['index','dwell']:
        # The chain stops for the complete operation, using a cosine deceleration in the approach.
        vv*=.5+.5*np.cos(np.pi*np.clip((T+.57)/.32,0.,1.))
    if mode=='start':vv*=.5-.5*np.cos(np.pi*np.clip((T+.3)/.3,0.,1.))
    if mode=='uniform':vv[:]=v
    y=np.cumsum(vv)*dt;y-=y[START]+(0 if mode in ['index','dwell'] else v*1.5)
    p.chain=np.stack([np.full(len(T),440.),y],1)
    omega=np.full_like(T,rpm*np.pi/30.*sign)
    # Enter rotation during approach and reach rated speed before the gun opens.
    if mode not in ['continuous','uniform']:
        omega*=.5-.5*np.cos(np.pi*np.clip((T+.36)/.32,0.,1.))
    if mode=='off':omega[:]=0.
    # zero-mean speed ripple on the spindle across full turns
    angle=theta+np.cumsum(omega)*dt
    p.angle=angle+.007*np.sin(2*angle+op);p.local_t=angle
    lateral=rng.uniform(.3,1.3)*wobble*np.sin(y/100*2*np.pi+kphase)
    offset=wobble*rng.uniform(.05,.55)*rot(p.angle+rphase)
    xy=p.chain+offset+rng.uniform(-1.,1.,2);xy[:,0]+=lateral
    p.c=xy
    p.enc=np.diff(np.round(p.chain[::25],2),axis=0,prepend=np.round(p.chain[:1],2))
    p.v=v;p.spin=sign
    feat=np.sqrt(rng.uniform(20**2,56**2,n))[:,None]*rot(rng.uniform(-np.pi,np.pi,n))
    if sym:feat=np.r_[feat[:n//2],-feat[:n//2]]
    p.local=feat
    t=p.angle[::25,None,None]
    points=xy[::25,None,:]+np.cos(t)*feat+np.sin(t)*np.stack([-feat[:,1],feat[:,0]],axis=-1)
    obs=points+rng.normal(0,jitter,points.shape)
    p.pos=xy[::25]+rng.normal(0,jitter,(len(points),2))
    p.flow=np.diff(obs,axis=0,prepend=obs[:1])
    p.obs=obs
    if cam:
        from optics import measure
        p.pos,p.flow,p.diag=measure(xy[::25],p.angle[::25],seed,jitter_mm=jitter)
        p.obs=p.diag['points_mm']
        ct=np.cos(p.angle[0]);st=np.sin(p.angle[0]);p.local=(p.obs[0]-p.pos[0])@np.array([[ct,-st],[st,ct]])
    return p
@lru_cache(1)
def model():return mj.MjModel.from_xml_path(str(Path(__file__).with_name('model.xml').resolve()))
def init(m,d,J,pos):
    d.qpos[:]=np.array([0.,-.28,0.,-2.35,0.,2.06,.78])
    for _ in range(55):
        mj.mj_forward(m,d)
        e=np.r_[pos-d.site_xpos[0],Rotation.from_matrix(np.diag([1.,-1.,-1.])@d.site_xmat[0].reshape(3,3).T).as_rotvec()]
        if np.linalg.norm(e)<1.e-10:break
        mj.mj_jacSite(m,d,J[:3],J[3:],0)
        delta=J.T@np.linalg.solve(J@J.T+1e-6*np.eye(6),e)
        d.qpos[:]+=delta/max(1.,np.max(abs(delta))/.17)
    assert np.linalg.norm(e)<1e-7
def dynamics(p,motion,kp=KP):
    m=model();d=mj.MjData(m)
    wanted=p.pos+p.aim
    J=np.empty((6,7)); A=np.empty(6);B=np.eye(6)*1e-7
    init(m,d,J,np.r_[wanted[0]*.001,HEIGHT])
    q=np.empty((len(T),7));xyz=np.empty((len(T),3));tau=np.empty_like(q);rotv=np.empty_like(xyz)
    cmd=np.empty((len(T)//25,2))
    board=np.column_stack((p.c*.001,np.full(len(T),.1)))
    quat=np.column_stack((np.cos(p.angle/2),np.zeros((len(T),2)),np.sin(p.angle/2)))
    for i in range(len(T)):
        d.mocap_pos[0]=board[i];d.mocap_quat[0]=quat[i]
        mj.mj_step1(m,d);x=d.site_xpos[0];R=d.site_xmat[0].reshape(3,3)
        q[i]=d.qpos;xyz[i]=x;rotv[i]=R[:,2]
        if i==len(T)-1:tau[i]=tau[i-1];break
        if i%25==0:
            j=i//25
            u=(kp*(wanted[j]*.001-x[:2])+motion[j]*.001)/F
            cmd[j]=u
        mj.mj_jacSite(m,d,J[:3],J[3:],0);V=J@d.qvel
        A[:2]=RATE*(u-V[:2])
        A[2]=1600*(HEIGHT-x[2])-80*V[2]
        A[3]=800*(R[2,1]-R[1,2])-80*V[3]
        A[4]=800*(R[2,0]+R[0,2])-80*V[4]
        A[5]=800*(-R[0,1]-R[1,0])-80*V[5]
        b=-5*d.qvel
        w=J.T@np.linalg.solve(J@J.T+B,A-J@b)+b
        mj.mj_mulM(m,d,d.ctrl,w);d.ctrl[:]+=d.qfrc_bias-d.qfrc_passive;tau[i]=d.ctrl
        mj.mj_step2(m,d)
    margin=np.minimum(q-m.jnt_range[:,0],m.jnt_range[:,1]-q).min()
    ratio=np.max(abs(tau)/m.actuator_ctrlrange[:,1])
    assert ratio<1 and margin>0 and np.isfinite(xyz).all(),(ratio,margin)
    hit=xyz[:,:2]+rotv[:,:2]*((.1-xyz[:,2])/rotv[:,2])[:,None]
    return dict(q=q,tip=xyz,tau=tau,cmd=cmd,rotv=rotv,hit=hit,margin=margin,ratio=ratio)
# Dev-only predictor of XY motion for gain grids, accounting for 500 Hz torque servo and 20 Hz ZOH.
@lru_cache(None)
def matrix(kp=KP):
    N=len(T[::25]);x=np.zeros(N);v=np.zeros_like(x);rows=[]
    for i in range(len(T)):
        rows.append(x.copy())
        if i%25==0:
            z=-kp*x;z[i//25]+=1;cmd=z/F
        v+=dt*RATE*(cmd-v);x+=dt*v
    return np.array(rows)
def predict(p,motion,kp=KP):
    return p.pos[0]+np.einsum('ti,...ij->...tj',matrix(kp),kp*(p.pos-p.pos[0])+motion,optimize=False)
def jerk(tip):return rms(np.diff(tip[START:],axis=0,n=3)/(dt**3))
if __name__=='__main__':
 import time
 for mode in ['line','index','continuous']:
    p=center_motion(3,mode)
    s=time.time();r=dynamics(p,p.enc)
    print('time',time.time()-s,'limits',r['ratio'],r['margin'],'tracking',rms(r['hit'][START:]*1000-p.c[START:]-[AIM,0]),'jerk',jerk(r['tip']),'xy gap',abs(r['tip'][:,:2]*1000-predict(p,p.enc)-[AIM,0]).max(),'hit gap',abs(r['hit']*1000-predict(p,p.enc)-[AIM,0]).max())
