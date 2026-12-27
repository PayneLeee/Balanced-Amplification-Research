"""Physical probe interception on the LIBERO conveyor. Run from AC/engineering with its env.sh."""
import copy, subprocess
import os, sys, json, hashlib, csv, time, itertools
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import batch, verify, verify_env, frontend, mujoco, cv2
from robosuite.utils.binding_utils import MjSim
from velocity_feedforward import CameraPlaneMapper,read_osc_scale,own_controller
root=Path(__file__).resolve().parent
base=batch.base
carrier='libero_dynamic_preview_platform_0_alphabet_soup_1'
orig=MjSim.from_xml_string
def attach(xml):
    if carrier not in xml:return orig(xml)
    x=ET.fromstring(xml)
    eef=x.find(".//body[@name='gripper0_eef']")
    table=x.find(".//body[@name='%s']"%carrier)
    attr=dict(contype='0',conaffinity='0',group='1',mass='0')
    ET.SubElement(eef,'geom',name='probe',type='sphere',pos='0 0 .025',size='.005',rgba='1 .35 0 0',**attr)
    ET.SubElement(eef,'geom',name='shaft',type='cylinder',pos='0 0 .011',size='.002 .011',rgba='.9 .6 .2 0',**attr)
    ET.SubElement(table,'geom',name='disk',type='cylinder',pos='-.100 0 .106',size=f'{radius*.001} .003',rgba='0 .65 .88 0',**attr)
    ET.SubElement(table,'geom',name='stem',type='cylinder',pos='-.100 0 .052',size='.005 .052',rgba='.2 .45 .5 0',**attr)
    ET.SubElement(x.find('contact'),'pair',geom1='probe',geom2='disk',condim='3',solref='.006 1',margin='0')
    return orig(ET.tostring(x,encoding='unicode'))
MjSim.from_xml_string=staticmethod(attach)
def episode(seed,model,launch,kv,show=False,capture=False,cache=None):
    env=verify_env.DynamicEnv(init=seed,speed=.14,phase_seconds=6.,camera_size=128,period=1.)
    # As in fine.py, reflect the final leg about the shifted turning point.
    env.target['motion']['_advance']=ms/1000.
    sim=env.raw.sim
    M,D=sim.model._model,sim.data._data
    tip,disk=[M.geom(n).id for n in ('probe','disk')]
    dt=M.opt.timestep
    assert abs(dt-.002)<1.e-9
    hover=base['static_grounding']+base['hover_offset']
    mapper=CameraPlaneMapper.from_env(env,size=128,plane_z=.04)
    scale,_=read_osc_scale(env)
    ctrl=own_controller(env);zero=np.zeros(ctrl.control_dim);zunit=zero.copy();zunit[2]=1
    zscale=float(ctrl.scale_action(zunit)[2]-ctrl.scale_action(zero)[2])
    c=verify.ImageController(model,batch.Q3,seed,'Test',1.4,kv,hover,mapper,scale,zscale,base['hardware'],base['bias_xy_m'])
    c.stride=1;c.offset=0
    front=frontend.MotionFrontend(initial_search_area=(24,48,44,30))
    projector=frontend.RobotProjector(env.raw,size=(128,128))
    jitter=np.random.default_rng(981000+seed)
    def view():
        rgb=env.frame();mask=projector.mask()
        d=jitter.normal(0,.25,2);matrix=np.array([[1,0,d[0]],[0,1,d[1]]],np.float32)
        return (cv2.warpAffine(rgb,matrix,(128,128),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101),
                cv2.warpAffine(mask.astype(np.uint8),matrix,(128,128),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(bool))
    front.reset(*view())
    samples=[];frames=[];movies=[]
    step=sim.step
    ids=[M.geom(n).id for n in ('probe','disk','shaft','stem')]
    assert abs(M.geom_size[disk,0]-radius*.001)<1e-10
    R=mujoco.Renderer(M,height=432,width=480)
    cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam)
    cam.type=mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth=-15;cam.elevation=-18;cam.distance=.159
    cam.lookat[:]=ref[105,3:6]+[0,0,.005]
    vid=subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s','480x432','-r','25','-i','-','-c:v','libx264','-crf','13','-threads','1','-preset','veryfast','-pix_fmt','yuv420p',str(root/'render'/(code+'.mp4'))],stdin=subprocess.PIPE)
    def record(*args,**kwargs):
        ret=step(*args,**kwargs)
        force=normal=0.
        for idx in np.flatnonzero((D.contact.geom1==tip)|(D.contact.geom2==tip)):
            co=D.contact[idx]
            if disk not in (co.geom1,co.geom2):continue
            f=np.zeros(6)
            mujoco.mj_contactForce(M,D,idx,f)
            force=float(f[0]);normal=abs(float(co.frame[2]))
        if len(samples)>=1250:
            M.geom_rgba[ids,3]=1
            R.update_scene(D,camera=cam)
            vid.stdin.write(R.render().tobytes())
            M.geom_rgba[ids,3]=0
        samples.append([*D.geom_xpos[tip],*D.geom_xpos[disk],force,normal])
        return ret
    start=0
    if cache:
        D=sim.data._data=copy.copy(cache['d'])
        vars(env).update(copy.deepcopy(cache['env']))
        ctrl.goal_ori=cache['ori'].copy()
        env.raw.env.timestep,env.raw.env.cur_time=cache['time']
        front,c.filter,c.last_position,c.held,jitter,samples,frames=copy.deepcopy(cache['s'])
        start=50
    sim.step=record
    try:
        for t in range(start,launch+4):
            if t==50 and cache is not None and not cache:
                cache.update(d=copy.copy(D),env=copy.deepcopy({k:v for k,v in vars(env).items() if k not in ('raw','task','close')}),
                             ori=ctrl.goal_ori.copy(),time=(env.raw.env.timestep,env.raw.env.cur_time),
                             s=copy.deepcopy((front,c.filter,c.last_position,c.held,jitter,samples,frames)))

            eef=env.proprio()['eef_pos']
            rgb,mask=view();u,info=front.step(rgb,mask)
            c.hover=hover if t<launch else .112
            action,meta=c.step(t,u,info,eef)
            frames.append([*eef,*env.position(),*action,*meta['ff'],meta['jump_rejected'],env.reversal])
            if capture and t>=34:
                ids=[M.geom(n).id for n in ('probe','disk','shaft','stem')]
                M.geom_rgba[ids,3]=1
                movies.append(env.frame(512))
                M.geom_rgba[ids,3]=0
            env.step(action)
            if show and t>=48:
                a=np.array(samples[-25:])
                print(t, np.round(a[-1,:6]*1000,1), np.round(np.linalg.norm(a[-1,:2]-a[-1,3:5])*1000,2),round(a[:,6].max(),3),round(a[:,7].max(),3),int(meta['jump_rejected']))
    finally:
        sim.step=step
        vid.stdin.close();assert vid.wait()==0
        R.close()
    assert len(samples)==len(frames)*25
    return np.array(samples),np.array(frames),np.asarray(movies)

from fine import motion
MjSim.from_xml_string=staticmethod(attach)
verify_env.r.movable_offset=motion
(root/'render').mkdir(exist_ok=True)
z=np.load(root/'raw/i07_0.npz')
for radius in [12,11,13]:
    for ms in ([0,20] if radius==12 else [20]):
        for j,model in enumerate(['Linear','KF','AB']):
            code=f'{ms}_{radius}_{model}'
            h=list(z['ms']).index(ms);r=list(z['rad']).index(radius)
            ref=np.r_[z['pre'][j,h],z['a'][j,h,r]]
            a,b,_=episode(7,model,50,4.2)
            diffs=[float(np.max(abs(x-y))) for x,y in [(ref,a[1200:]),(b[30:],z['b'][j,h,r]),(b[:30,:13],z['warm'])]]
            print('CHECK',code,*diffs,flush=True)
    batch.Reuse.release()
    batch.Reuse.last=None
