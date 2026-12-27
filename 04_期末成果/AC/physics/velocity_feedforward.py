"""Calibrated, causal pixel-to-plane feedforward. No target truth is accepted."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

DT=.05
MAX_WORLD_SPEED=.15

@dataclass
class CameraPlaneMapper:
    position: np.ndarray
    rotation: np.ndarray
    fovy_degrees: float
    size: tuple=(128,128)
    plane_z: float=.04

    def __post_init__(self):
        self.position=np.asarray(self.position,float).copy();self.rotation=np.asarray(self.rotation,float).copy()
        assert self.position.shape==(3,) and self.rotation.shape==(3,3)
        assert np.isfinite(self.position).all() and np.isfinite(self.rotation).all()
        assert np.allclose(self.rotation.T@self.rotation,np.eye(3),atol=1e-10)
        assert self.size[0]==self.size[1] and self.size[0]>1,'Guide05 uses square128 camera'
        self.tan_half=float(np.tan(np.deg2rad(self.fovy_degrees)/2))
        assert self.tan_half>0

    @classmethod
    def from_env(cls,env,size=128,plane_z=.04):
        sim=env.raw.sim;c=sim.model.camera_name2id('agentview')
        shape=(size,size) if isinstance(size,int) else tuple(size)
        return cls(np.array(sim.data.cam_xpos[c]),np.array(sim.data.cam_xmat[c]).reshape(3,3),float(sim.model.cam_fovy[c]),shape,float(plane_z))

    def project(self,world):
        p=np.asarray(world,float);q=self.rotation.T@(p-self.position)
        if q.shape!=(3,) or q[2]>=-1e-12:raise ValueError('Point must be in front of camera')
        uv=q[:2]/(-q[2])*np.array([1.,-1.])/self.tan_half
        return (uv+1)*(np.array(self.size,float)-1)/2

    def unproject(self,pixel):
        p=np.asarray(pixel,float)
        if p.shape!=(2,) or not np.isfinite(p).all():raise ValueError('Finite causal pixel center required')
        w,h=self.size
        ray=self.rotation@np.array([(2*p[0]/(w-1)-1)*self.tan_half,-(2*p[1]/(h-1)-1)*self.tan_half,-1.])
        if abs(ray[2])<=1e-12:raise ValueError('Camera ray is parallel to static reference plane')
        distance=(self.plane_z-self.position[2])/ray[2]
        if distance<=0:raise ValueError('Static plane lies behind camera ray')
        return self.position+distance*ray

    def pixel_delta_to_world(self,center_xy,flow_px):
        center=np.asarray(center_xy,float);flow=np.asarray(flow_px,float)
        if center.shape!=(2,) or flow.shape!=(2,) or not np.isfinite(flow).all():raise ValueError('Finite2D center and per-frame flow required')
        delta=self.unproject(center+flow)-self.unproject(center)
        delta[2]=0.
        return delta

    def metadata(self):
        return dict(camera='agentview',position=self.position.tolist(),rotation_camera_to_world=self.rotation.tolist(),fovy_degrees=self.fovy_degrees,size=list(self.size),plane_z=self.plane_z,plane_is_static=True,uses_dynamic_target_height=False)

def decode_pixel_velocity(vector,gain):
    v=np.asarray(vector,float);g=float(gain)
    if v.shape!=(2,) or not np.isfinite(v).all() or not np.isfinite(g) or g<=0:raise ValueError('Finite2D vector and positive frozen gain required')
    return v/(4.*g)

def frozen_direction_gain(mode,locks):
    if mode in ['Raw','EMA','IIR2']:return 1.
    if mode in ['BA','SNA','FNA']:
        g=float(locks['SNA']['params']['gain']);assert abs(g-float(locks['FNA']['params']['gain']))<1e-12
        return g
    raise ValueError('Unknown frozen velocity model '+str(mode))

def clip_world_delta_xy(delta,maxstep=MAX_WORLD_SPEED*DT):
    x=np.asarray(delta,float)
    if x.shape not in [(2,),(3,)] or not np.isfinite(x).all():raise ValueError('Finite world displacement required')
    xy=x[:2].copy();norm=float(np.linalg.norm(xy));limit=float(maxstep)
    if norm>limit:xy*=limit/norm
    return xy,dict(world_delta_norm_before_m=norm,world_delta_norm_after_m=float(np.linalg.norm(xy)),world_velocity_clipped=norm>limit,world_step_cap_m=limit)

def own_controller(env):
    item=env.raw;seen=set()
    for _ in range(10):
        if id(item) in seen:break
        seen.add(id(item));robots=getattr(item,'robots',None)
        if robots:return robots[0].controller
        item=getattr(item,'env',None)
        if item is None:break
    raise ValueError('Cannot locate the robot own OSC controller')

def read_osc_scale(env):
    ctrl=own_controller(env)
    if not bool(getattr(ctrl,'use_delta',False)):raise ValueError('Feedforward requires OSC delta position control')
    if getattr(ctrl,'impedance_mode','fixed')!='fixed':raise ValueError('Unexpected variable-impedance action layout')
    dimension=int(ctrl.control_dim);zero=np.zeros(dimension);origin=np.asarray(ctrl.scale_action(zero),float)
    measured=[];negative=[]
    for axis in [0,1]:
        a=zero.copy();a[axis]=1.;b=zero.copy();b[axis]=-1.
        measured.append(np.asarray(ctrl.scale_action(a),float)-origin)
        negative.append(np.asarray(ctrl.scale_action(b),float)-origin)
    measured=np.asarray(measured);negative=np.asarray(negative);scale=np.array([measured[0,0],measured[1,1]])
    assert np.all(scale>0) and np.max(np.abs(origin[:3]))<1e-12
    expected=np.zeros_like(measured);expected[0,0]=scale[0];expected[1,1]=scale[1]
    assert np.max(np.abs(measured-expected))<1e-12 and np.max(np.abs(negative+expected))<1e-12
    input_min=np.asarray(ctrl.input_min);input_max=np.asarray(ctrl.input_max)
    assert np.allclose(input_min[:2],-1) and np.allclose(input_max[:2],1)
    meta=dict(controller_class=type(ctrl).__name__,controller_name=str(getattr(ctrl,'name','OSC_POSE')),use_delta=True,impedance_mode=getattr(ctrl,'impedance_mode','fixed'),control_dim=dimension,input_min=input_min.tolist(),input_max=input_max.tolist(),output_min=np.asarray(ctrl.output_min).tolist(),output_max=np.asarray(ctrl.output_max).tolist(),zero_scaled_action=origin.tolist(),unit_positive_scaled_deltas=measured.tolist(),unit_negative_scaled_deltas=negative.tolist(),position_scale_xy_m_per_unit_action=scale.tolist(),measurement='Actual controller.scale_action of zero/+unit/-unit; target goal delta, not guaranteed realized one-step displacement')
    return scale,meta

def apply_feedforward(action,delta_xy,osc_scale,gamma,active):
    a=np.asarray(action,float).copy();d=np.asarray(delta_xy,float);scale=np.asarray(osc_scale,float);gain=float(gamma)
    assert a.shape==(7,) and d.shape==(2,) and scale.shape==(2,)
    assert np.isfinite(a).all() and np.isfinite(d).all() and np.all(scale>0) and gain>=0
    correction=np.zeros(2)
    if bool(active) and gain>0:
        correction=gain*d/scale;unclipped=a[:2]+correction;a[:2]=np.clip(unclipped,-1,1)
        clipped=bool(np.any(a[:2]!=unclipped))
    else:
        # Preserve the exact stored No-FF policy action. OSC clips internally,
        # so this also preserves the reference plant input for out-of-range data.
        clipped=False
    return a,dict(ff_active=bool(active),gamma=gain,action_correction_xy=correction.tolist(),action_xy_clipped=clipped)
