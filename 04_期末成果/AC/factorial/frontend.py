"""Causal RGB motion frontend and masks projected from robot geometry only.

No target pose, target body/geom ID, contact flag, or simulator segmentation enters
this module. The default template is copied from the frozen offline Dev frame.
Images/masks use upright RGB coordinates matching sim.render(...)[::-1].
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import time
import math
import numpy as np
import cv2

DIRECTIONS = np.column_stack((np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)))
BASE = Path(__file__).resolve().parent
TRACKING_VERSION = 'rgb_mask_visibility_rank_attention_v3'


def _mask(mask, shape):
    if mask is None:
        return np.zeros(shape[:2],bool)
    out=np.asarray(mask,bool)
    if out.shape!=shape[:2]:
        raise ValueError(f'Mask/image shape mismatch {out.shape} {shape[:2]}')
    return out


def _matching_scores(image, template, arm_mask):
    """Weighted RGB Pearson correlation, with candidate-specific visible pixels."""
    hh,ww=template.shape[:2]
    patches=np.lib.stride_tricks.sliding_window_view(image,(hh,ww),axis=(0,1))
    sh=patches.shape[:2]
    x=patches.reshape(-1,3,hh*ww).astype(np.float32)
    masks=np.lib.stride_tricks.sliding_window_view(arm_mask,(hh,ww)).reshape(-1,hh*ww)
    w=(~masks).astype(np.float32)[:,None,:]
    n=w.sum(2)
    safe=np.maximum(n,1)
    z=template.transpose(2,0,1).reshape(1,3,-1).astype(np.float32)
    sx=(x*w).sum(2);sz=(z*w).sum(2)
    cov=(x*z*w).sum(2)-sx*sz/safe
    vx=np.maximum((x*x*w).sum(2)-sx*sx/safe,0)
    vz=np.maximum((z*z*w).sum(2)-sz*sz/safe,0)
    denom=np.sqrt(vx*vz)
    corr=np.divide(cov,denom,out=np.zeros_like(cov),where=denom>1e-5)
    score=np.clip(corr.mean(1),-1,1)
    return score.reshape(sh),n[:,0].reshape(sh)


def locate_rgb(image,template,arm_mask,previous=None,radius=6,min_pixels=20):
    hh,ww=template.shape[:2];h,w=image.shape[:2]
    if previous is None:
        left=top=0;right=w;bottom=h
    else:
        x,y=previous
        left=max(0,x-radius);top=max(0,y-radius)
        right=min(w,x+radius+ww);bottom=min(h,y+radius+hh)
    if right-left<ww or bottom-top<hh:
        return previous,-1.,0
    scores,count=_matching_scores(image[top:bottom,left:right],template,arm_mask[top:bottom,left:right])
    # Candidate-specific masked Pearson correlation has higher variance when
    # very few pixels remain visible. Rank with continuous visibility weighting
    # so a tiny exposed robot corner cannot beat a well-observed target patch.
    # The .45 acceptance threshold still applies to raw RGB NCC below.
    ranking=scores*np.sqrt(count/float(hh*ww))
    ranking=np.where(count>=min_pixels,ranking,-np.inf)
    if not np.isfinite(ranking).any():
        return previous,-1.,0
    yy,xx=np.unravel_index(np.argmax(ranking),ranking.shape)
    return (int(xx+left),int(yy+top)),float(scores[yy,xx]),int(count[yy,xx])


class MotionFrontend:
    def __init__(self,template_rgb=None,*,template_path=None,radius=6,min_pixels=20,min_confidence=.45,initial_search_area=None):
        if template_rgb is None:
            path=Path(template_path) if template_path else BASE/'soup_template_rgb.png'
            bgr=cv2.imread(str(path),cv2.IMREAD_COLOR)
            if bgr is None:raise FileNotFoundError(path)
            template_rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        self.template=np.asarray(template_rgb,np.uint8).copy()
        if self.template.ndim!=3 or self.template.shape[2]!=3:raise ValueError('RGB template required')
        self.radius=radius;self.min_pixels=min_pixels;self.min_confidence=min_confidence
        self.initial_search_area=None if initial_search_area is None else tuple(map(int,initial_search_area))
        self.prev_rgb=None;self.prev_mask=None;self.xy=None;self.frame=0;self.initialization='global_RGB_match'

    def _info(self,occluded,confidence,count,flow=None,elapsed=0.,candidate_count=0):
        hh,ww=self.template.shape[:2];x,y=self.xy
        return dict(frame=self.frame,tracking_version=TRACKING_VERSION,initialization=self.initialization,initial_search_area=self.initial_search_area,occluded=bool(occluded),confidence=float(confidence),ranking_score=float(confidence*np.sqrt(candidate_count/float(hh*ww))),valid_pixels=int(count),
                    match_valid_pixels=int(candidate_count),box_xywh=[x,y,ww,hh],center_xy=[x+ww/2,y+hh/2],
                    med_flow=[0.,0.] if flow is None else np.asarray(flow).tolist(),elapsed_ms=float(elapsed*1000))

    def reset(self,rgb,arm_mask=None):
        rgb=np.asarray(rgb,np.uint8);mask=_mask(arm_mask,rgb.shape)
        hh,ww=self.template.shape[:2]
        if self.initial_search_area is None:
            self.initialization='global_RGB_match'
            xy,score,count=locate_rgb(rgb,self.template,mask,None,self.radius,self.min_pixels)
            fallback=(min(26,rgb.shape[1]-ww),min(52,rgb.shape[0]-hh))
        else:
            left,top,width,height=self.initial_search_area
            if left<0 or top<0 or width<ww or height<hh or left+width>rgb.shape[1] or top+height>rgb.shape[0]:
                raise ValueError('Initial RGB attention window must fit the image and frozen template')
            self.initialization='common_Dev_RGB_attention_window'
            xy,score,count=locate_rgb(rgb[top:top+height,left:left+width],self.template,mask[top:top+height,left:left+width],None,self.radius,self.min_pixels)
            if xy is not None:xy=(xy[0]+left,xy[1]+top)
            fallback=(left,top)
        # Attention area is frozen from Dev RGB and shared by all speeds/groups.
        self.xy=xy if xy is not None else fallback
        self.prev_rgb=rgb.copy();self.prev_mask=mask.copy();self.frame=0
        return self._info(score<self.min_confidence or count<self.min_pixels,score,count,candidate_count=count)

    def step(self,rgb,arm_mask=None):
        started=time.perf_counter();rgb=np.asarray(rgb,np.uint8);mask=_mask(arm_mask,rgb.shape)
        if self.prev_rgb is None:
            info=self.reset(rgb,mask);info['elapsed_ms']=(time.perf_counter()-started)*1000
            return np.zeros(16,np.float64),info
        if rgb.shape!=self.prev_rgb.shape:raise ValueError('Frame resolution changed')
        self.frame+=1;old_xy=self.xy
        candidate,score,match_count=locate_rgb(rgb,self.template,mask,self.xy,self.radius,self.min_pixels)
        blocked=candidate is None or score<self.min_confidence or match_count<self.min_pixels
        if not blocked:self.xy=candidate
        hh,ww=self.template.shape[:2];x,y=old_xy
        a=cv2.cvtColor(self.prev_rgb,cv2.COLOR_RGB2GRAY);b=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        flow=cv2.calcOpticalFlowFarneback(a,b,None,.5,3,9,3,5,1.1,0)
        xx,yy=np.meshgrid(np.arange(x+1,x+ww-1),np.arange(y+1,y+hh-1))
        patch=flow[yy,xx]
        # Keep source and destination pixels clear of the projected arm.
        dx=np.clip(np.rint(xx+patch[...,0]).astype(int),0,rgb.shape[1]-1)
        dy=np.clip(np.rint(yy+patch[...,1]).astype(int),0,rgb.shape[0]-1)
        visible=(~self.prev_mask[yy,xx]) & (~mask[dy,dx])
        valid=patch[visible];count=len(valid)
        blocked=blocked or count<self.min_pixels
        if blocked:
            self.xy=old_xy;u=np.zeros(16,np.float64);median=np.zeros(2)
        else:
            u=np.maximum(valid@DIRECTIONS.T,0).mean(0);median=np.median(valid,axis=0)
        self.prev_rgb=rgb.copy();self.prev_mask=mask.copy()
        return u,self._info(blocked,score,count,median,time.perf_counter()-started,match_count)


def _unwrap_sim(env):
    candidate=env
    for _ in range(5):
        if hasattr(candidate,'sim'):return candidate.sim
        if hasattr(candidate,'env'):candidate=candidate.env
        else:break
    raise ValueError('Environment does not expose sim')


def robot_geom_ids(env):
    """Select only known robot/gripper name prefixes; never access object names."""
    sim=_unwrap_sim(env);model=sim.model;ids=[]
    for i in range(int(model.ngeom)):
        geom=str(model.geom_id2name(i) or '')
        body=str(model.body_id2name(int(model.geom_bodyid[i])) or '')
        if geom.startswith(('robot0_','gripper0_')) or body.startswith(('robot0_','gripper0_')):
            if hasattr(model,'geom_rgba') and float(model.geom_rgba[i,3])<=0:continue
            ids.append(i)
    return ids


def _local_vertices(model,geom_id):
    kind=int(model.geom_type[geom_id]);size=np.asarray(model.geom_size[geom_id],float)
    if kind==7: # mjGEOM_MESH; only robot mesh IDs selected by the caller.
        mesh=int(model.geom_dataid[geom_id]);adr=int(model.mesh_vertadr[mesh]);num=int(model.mesh_vertnum[mesh])
        if num:return np.asarray(model.mesh_vert[adr:adr+num],float)
    if kind==6: # box
        return np.array([[a,b,c] for a in [-size[0],size[0]] for b in [-size[1],size[1]] for c in [-size[2],size[2]]])
    theta=np.arange(24)*2*np.pi/24
    if kind in [3,5]: # capsule / cylinder, local longitudinal axis z
        points=[]
        for z in [-size[1],size[1]]:
            points.extend(np.column_stack((size[0]*np.cos(theta),size[0]*np.sin(theta),np.full(24,z))))
        if kind==3:
            for z in [-size[1],size[1]]:
                for lat in [-np.pi/2,-np.pi/4,np.pi/4,np.pi/2]:
                    points.extend(np.column_stack((size[0]*np.cos(lat)*np.cos(theta),size[0]*np.cos(lat)*np.sin(theta),np.full(24,z+size[0]*np.sin(lat)))))
        return np.asarray(points)
    # spheres, ellipsoids, and an explicit conservative fallback for other robot primitives.
    radii=size if kind==4 else np.full(3,size[0] if kind==2 else float(model.geom_rbound[geom_id]))
    p=[]
    for lat in np.linspace(-np.pi/2,np.pi/2,9):
        p.extend(np.column_stack((np.cos(lat)*np.cos(theta),np.cos(lat)*np.sin(theta),np.full(24,np.sin(lat))))*radii)
    return np.asarray(p)


class RobotProjector:
    """Cache local robot vertices and project them from current own-robot kinematics."""
    def __init__(self,env,camera='agentview',size=(128,128),dilate_px=3,image_orientation='upright'):
        self.sim=_unwrap_sim(env);self.camera=camera
        self.height,self.width=(int(size),int(size)) if np.isscalar(size) else tuple(map(int,size))
        self.dilate_px=int(dilate_px);self.orientation=image_orientation
        self.geoms=[(i,_local_vertices(self.sim.model,i)) for i in robot_geom_ids(env)]
        self.camera_id=int(self.sim.model.camera_name2id(camera))
        if not self.geoms:raise ValueError('No own robot geoms selected')

    def mask(self):
        sim=self.sim;cam=self.camera_id;mask=np.zeros((self.height,self.width),np.uint8)
        cam_pos=np.asarray(sim.data.cam_xpos[cam]);cam_rot=np.asarray(sim.data.cam_xmat[cam]).reshape(3,3)
        focal=(self.height/2)/math.tan(math.radians(float(sim.model.cam_fovy[cam]))/2)
        for i,local in self.geoms:
            rot=np.asarray(sim.data.geom_xmat[i]).reshape(3,3);pos=np.asarray(sim.data.geom_xpos[i])
            world=local@rot.T+pos
            cc=(world-cam_pos)@cam_rot;good=cc[:,2]<-1e-5
            cc=cc[good]
            if len(cc)<3:continue
            uv=np.column_stack((self.width/2+focal*cc[:,0]/(-cc[:,2]),self.height/2-focal*cc[:,1]/(-cc[:,2])))
            uv=np.clip(uv,-10000,10000).astype(np.float32)
            hull=cv2.convexHull(uv).astype(np.int32)
            cv2.fillConvexPoly(mask,hull,1)
        if self.dilate_px:
            k=2*self.dilate_px+1;mask=cv2.dilate(mask,np.ones((k,k),np.uint8))
        if self.orientation=='rotated180':mask=mask[::-1,::-1]
        elif self.orientation=='raw_bottom_up':mask=mask[::-1]
        elif self.orientation!='upright':raise ValueError(self.orientation)
        return np.ascontiguousarray(mask.astype(bool))


def robot_mask(env,size=(128,128),camera='agentview',dilate_px=3,image_orientation='upright'):
    return RobotProjector(env,camera,size,dilate_px,image_orientation).mask()


def grasp_gate(proprio,*,table_z,closed_width=.05,lift_clearance=.10):
    """Proprioceptive post-grasp proxy, with no target/contact information."""
    pos=np.asarray(proprio.get('eef_pos',proprio.get('robot0_eef_pos')),float)
    fingers=np.asarray(proprio.get('gripper_qpos',proprio.get('robot0_gripper_qpos')),float)
    if pos.shape!=(3,) or fingers.size<1 or not np.isfinite(pos).all() or not np.isfinite(fingers).all():
        raise ValueError('Finite eef_pos[3] and gripper_qpos required')
    width=float(np.abs(fingers).sum())
    return bool(width<=closed_width and pos[2]>=table_z+lift_clearance)


@dataclass
class ProprioGraspGate:
    table_z:float
    closed_width:float=.05
    lift_clearance:float=.10
    consecutive_frames:int=2
    approach_height:float=.10
    minimum_lift:float=.06
    def reset(self):
        self.latched=False;self.count=0;self.seen_approach=False;self.minimum_eef_z=float('inf')
    def __post_init__(self):self.reset()
    def step(self,proprio):
        # Reset hand can be high with neutral fingers. Require a preceding
        # table approach plus a later >=6cm lift, entirely from own kinematics.
        pos=np.asarray(proprio.get('eef_pos',proprio.get('robot0_eef_pos')),float)
        if pos.shape!=(3,) or not np.isfinite(pos).all():raise ValueError('Finite eef_pos[3] required')
        z=float(pos[2]);self.minimum_eef_z=min(self.minimum_eef_z,z)
        if z<=self.table_z+self.approach_height:self.seen_approach=True
        lifted=self.seen_approach and z-self.minimum_eef_z>=self.minimum_lift
        candidate=lifted and grasp_gate(proprio,table_z=self.table_z,closed_width=self.closed_width,lift_clearance=self.lift_clearance)
        self.count=self.count+1 if candidate else 0
        if self.count>=self.consecutive_frames:self.latched=True
        return self.latched
