"""Physical probe interception on the LIBERO conveyor. Run from AC/engineering with its env.sh."""
import copy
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
    ET.SubElement(table,'geom',name='disk',type='cylinder',pos='-.100 0 .106',size='.018 .003',rgba='0 .65 .88 0',**attr)
    ET.SubElement(table,'geom',name='stem',type='cylinder',pos='-.100 0 .052',size='.005 .052',rgba='.2 .45 .5 0',**attr)
    ET.SubElement(x.find('contact'),'pair',geom1='probe',geom2='disk',condim='3',solref='.006 1',margin='0')
    return orig(ET.tostring(x,encoding='unicode'))
MjSim.from_xml_string=staticmethod(attach)
def episode(seed,model,launch,kv,show=False,capture=False,cache=None):
    env=verify_env.DynamicEnv(init=seed,speed=.14,phase_seconds=6.,camera_size=128,period=1.)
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
    jitter=np.random.default_rng(20000+seed)
    def view():
        rgb=env.frame();mask=projector.mask()
        d=jitter.normal(0,.25,2);matrix=np.array([[1,0,d[0]],[0,1,d[1]]],np.float32)
        return (cv2.warpAffine(rgb,matrix,(128,128),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101),
                cv2.warpAffine(mask.astype(np.uint8),matrix,(128,128),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(bool))
    front.reset(*view())
    samples=[];frames=[];movies=[]
    step=sim.step
    def record(*args,**kwargs):
        ret=step(*args,**kwargs)
        force=normal=0.
        for idx in np.flatnonzero((D.contact.geom1==tip)|(D.contact.geom2==tip)):
            co=D.contact[idx]
            if disk not in (co.geom1,co.geom2):continue
            f=np.zeros(6)
            mujoco.mj_contactForce(M,D,idx,f)
            force=float(f[0]);normal=abs(float(co.frame[2]))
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
        for t in range(start,launch+5):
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
    finally:sim.step=step
    assert len(samples)==len(frames)*25
    return np.array(samples),np.array(frames),np.asarray(movies)
if __name__=='__main__' and sys.argv[1]=='dev':
    try:
        for launch in [50,55,59]:
            a,b,_=episode(11,'Linear',launch,4.2,True)
            print('turn',np.flatnonzero(b[:,-1]),'reject',sum(b[30:,-2]),'disk turn',np.argmax(a[1100:,4])+1100)
    finally:
        if batch.Reuse.last:batch.Reuse.release()
seeds=[i for i in range(40) if i not in (10,11,12,13)]
if __name__=='__main__' and sys.argv[1]=='study':
    dest=root/'raw';dest.mkdir(exist_ok=True)
    gains=json.load(open('match.json'))
    i=int(sys.argv[2])
    try:
        for seed in seeds[i::12]:
            for label in ('fixed','transfer'):
                for m in ['Linear','KF','AB','EMA']:
                    kv=4.2 if label=='fixed' else gains[m]
                    cache={}
                    for launch in (50,51,54,57,60):
                        key=f'{label}_{seed}_{m}_{launch}'
                        f=dest/(key+'.npz')
                        if f.exists():continue
                        a,b,_=episode(seed,m,launch,kv,cache=cache)
                        assert np.isfinite(a).all() and np.isfinite(b).all()
                        np.savez_compressed(dest/(key+'.tmp.npz'),a=a[1200:],b=b,kv=kv,pre_force=a[:1200,6].max())
                        (dest/(key+'.tmp.npz')).replace(f)
                        print('done',time.time(),key)
    finally:
        if batch.Reuse.last:batch.Reuse.release()
