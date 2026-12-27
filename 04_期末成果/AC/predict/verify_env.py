"""Frozen official native trajectory setup, with normal policy actions thereafter.

The setup statements are extracted unchanged from the archived official preview.
Ground-truth methods are scoring/Oracle only, and never passed to policy/front end.
"""
from pathlib import Path
from types import SimpleNamespace
import ast,inspect,hashlib,json,os
import numpy as np
import official_preview as r
from functools import partial
# Only the explicitly rendered agentview is used. No unused camera observables.
r.OffScreenRenderEnv=partial(r.OffScreenRenderEnv,use_camera_obs=False)
base_offset=r.movable_offset
def path(motion,elapsed):
    if '_period' not in motion:return base_offset(motion,elapsed)
    # Constant speed lead-in to the common centre, then triangular motion.
    P=motion['_period']; s=motion['_speed']; mid=motion['_center']
    u=elapsed-mid/s
    d=elapsed*s if u<0 else mid+s*(P/2-abs((u+P/2)%(2*P)-P))
    return motion['_ax']*d
r.movable_offset=path


def initializer():
    node=ast.parse(inspect.getsource(r.render_one)).body[0]
    prefix=[];body=[]
    for statement in node.body:
        if isinstance(statement,ast.Try):
            for part in statement.body:
                body.append(part)
                if isinstance(part,ast.Expr) and isinstance(part.value,ast.Call) and isinstance(part.value.func,ast.Name) and part.value.func.id=='record_motion_baselines':break
            break
        prefix.append(statement)
    assert body and isinstance(body[-1],ast.Expr)
    node.body=prefix+body+[ast.Return(value=ast.Tuple(elts=[ast.Name(id=k,ctx=ast.Load()) for k in ['env','states','task','obs']],ctx=ast.Load()))]
    node.name='initialize_native';ast.fix_missing_locations(node)
    module=ast.Module(body=[node],type_ignores=[]);ast.fix_missing_locations(module)
    namespace=r.__dict__.copy();exec(compile(module,'<unchanged_official_setup>','exec'),namespace)
    (Path(os.environ.get('SERVO_EPISODE_DIR',str(Path(__file__).resolve().parent/'cache/setup_default')))/'generated_setup.py').write_text(ast.unparse(node)+'\n')
    return namespace[node.name]

class DynamicEnv:
    def __init__(self,init=0,speed=.03,phase_seconds=0.,camera_size=256,period=None):
        np.random.seed(init)
        item=next(i for i in r.preview_items(Path('configs'),['l1']) if i['suite']=='libero_object' and i['task_id']==0 and i['variant_name']=='traj00')
        args=SimpleNamespace(init_state_id=init,speed_mps=speed,sim_dt=.05,camera_size=camera_size,cycles=None,duration_seconds=20.,waypoint_stop_seconds=None,waypoint_smooth_stop=False,waypoint_accel_mps2=None,fps=20,settle_steps=80,platform_settle_steps=80,keep_static_support_contact=True,static_support_clearance_m=.001,carrier_override=None,realign_after_platform_settle=False,no_overlay_traces=True)
        setup=Path(os.environ.get('SERVO_EPISODE_DIR',str(Path(__file__).resolve().parent/'cache/setup_default')));setup.mkdir(parents=True,exist_ok=True)
        self.raw,self.states,self.task,self.obs=initializer()(item,args,setup/'setup_records')
        self.elapsed=0.;self.init=init;self.speed=speed;self.dt=.05
        # Native LIBERO evaluations open the gripper before the first policy call.
        for _ in range(10):self.obs,_,_,_=r.step_with_platform_hold(self.raw,np.array([0.,0,0,0,0,0,-1]),self.states)
        r.refresh_target_state_anchors(self.raw,self.states)
        self.target=self.states[0];self.target_body=r.target_body_name(self.raw,self.target['name']);self.basket_body=r.target_body_name(self.raw,'basket_1')
        self.target_geoms=set(r.target_geom_ids(self.raw,self.target['name']))
        self.robot_geoms=set(r.robot_geom_ids(self.raw))
        points=np.array(self.target['motion']['waypoints_xyz']);axis=points[1]-points[0];axis[2]=0;self.axis_world=axis/np.linalg.norm(axis)
        if period:
            mid=np.linalg.norm(axis)*.5
            self.target['motion'].update(_period=period,_speed=speed,_ax=self.axis_world,_center=mid)
            phase_seconds=mid/speed
        self.grounding_z=float(self.position()[2]);self.last_gripper=-1.;self.last_pos=None;self.prev_sign=0;self.reversal=False;self.contact_ever=False
        for _ in range(int(round(phase_seconds/self.dt))):self.step(np.array([0.,0,0,0,0,0,-1]))
        self.phase_seconds=self.elapsed;self.last_pos=self.position();self.prev_sign=0;self.reversal=False;self.contact_ever=False
    def position(self):
        return np.array(self.raw.sim.data.body_xpos[self.raw.sim.model.body_name2id(self.target_body)],float)
    def proprio(self):
        return dict(eef_pos=np.array(self.obs['robot0_eef_pos']),gripper_qpos=np.array(self.obs['robot0_gripper_qpos']),joint_pos=np.array(self.obs['robot0_joint_pos']))
    def frame(self,size=128):return r.render_named_camera(self.raw,'agentview',size)
    def project(self,position,size=128):
        sim=self.raw.sim;c=sim.model.camera_name2id('agentview');q=sim.data.cam_xmat[c].reshape(3,3).T@(np.asarray(position)-sim.data.cam_xpos[c]);uv=q[:2]/(-q[2])*np.array([1,-1])/np.tan(np.deg2rad(sim.model.cam_fovy[c]/2));return (uv+1)*(size-1)/2
    def truth(self):
        position=self.position();contacts=[]
        for i in range(self.raw.sim.data.ncon):
            c=self.raw.sim.data.contact[i];a,b=int(c.geom1),int(c.geom2)
            if (a in self.target_geoms and b in self.robot_geoms) or (b in self.target_geoms and a in self.robot_geoms):contacts.append(i)
        self.contact_ever=self.contact_ever or bool(contacts)
        basket=np.array(self.raw.sim.data.body_xpos[self.raw.sim.model.body_name2id(self.basket_body)])
        return dict(target_position=position,score_xy=self.project(position),eef_position=np.array(self.obs['robot0_eef_pos']),basket_position=basket,target_basket_distance=float(np.linalg.norm(position-basket)),pre_contact=not self.contact_ever,target_on_support=bool(position[2]<=self.grounding_z+.04),robot_target_contact=bool(contacts),true_reversal=bool(self.reversal))
    def step(self,action):
        action=np.asarray(action,float)
        if action.shape!=(7,) or not np.isfinite(action).all():raise ValueError('Invalid policy action')
        self.last_gripper=float(action[-1])
        self.obs,reward,done,info=r.step_with_physical_dynamic(self.raw,action,self.states,self.elapsed,self.dt)
        self.elapsed+=self.dt;position=self.position();self.reversal=False
        if self.last_pos is not None:
            v=float((position-self.last_pos)@self.axis_world);sgn=int(np.sign(v)) if abs(v)>max(1e-6,self.speed*self.dt*.1) else self.prev_sign
            self.reversal=bool(self.prev_sign and sgn and sgn!=self.prev_sign);self.prev_sign=sgn
        self.last_pos=position
        success=bool(self.raw.check_success()) if hasattr(self.raw,'check_success') else bool(self.raw.env._check_success())
        return self.obs,success,bool(done),info
    def hold(self):return np.array([0.,0,0,0,0,0,self.last_gripper])
    def close(self):self.raw.close()

if __name__=='__main__':
    e=DynamicEnv();print(e.task.language,e.proprio(),e.truth());e.close()
