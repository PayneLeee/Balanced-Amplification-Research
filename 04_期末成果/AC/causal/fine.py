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
SEEDS=[s for s in range(50) if s not in [10,11,12,13,40,41,42,43]]
ADV=[0,-20,-10,10,20]
RAD=[12,8,9,10,11,13,14,15,16]
MODELS=['Linear','KF','AB']
def motion(m,elapsed):
    adv=m.get('_advance',0)
    if not adv:return verify_env.path(m,elapsed)
    peak=m['_center']/m['_speed']+2.5
    # Only the final reversal changes. Reflect about the new peak with no jump in position.
    if elapsed<peak-.15:return verify_env.path(m,elapsed)
    dist=m['_center']+m['_speed']*(.5-adv-abs(elapsed-peak+adv))
    return m['_ax']*dist
verify_env.r.movable_offset=motion
def trial(seed,rep,timing=ADV,radii=RAD,models=MODELS):
    env=verify_env.DynamicEnv(init=seed,speed=.14,phase_seconds=6.,camera_size=128,period=1.)
    sim=env.raw.sim
    M,D=sim.model._model,sim.data._data
    tip,disk=[M.geom(n).id for n in ('probe','disk')]
    assert abs(M.opt.timestep-.002)<1.e-9 and M.geom_rbound[disk]>.017
    hover=base['static_grounding']+base['hover_offset']
    mapper=CameraPlaneMapper.from_env(env,size=128,plane_z=.04)
    scale,_=read_osc_scale(env)
    ctrl=own_controller(env);zero=np.zeros(ctrl.control_dim);zunit=zero.copy();zunit[2]=1
    zscale=float(ctrl.scale_action(zunit)[2]-ctrl.scale_action(zero)[2])
    jitter=np.random.default_rng(20000+seed if rep==-1 else 981000+100*rep+seed)
    projector=frontend.RobotProjector(env.raw,size=(128,128))
    front=frontend.MotionFrontend(initial_search_area=(24,48,44,30))
    def view():
        rgb=env.frame();mask=projector.mask()
        d=jitter.normal(0,.25,2);matrix=np.array([[1,0,d[0]],[0,1,d[1]]],np.float32)
        return (cv2.warpAffine(rgb,matrix,(128,128),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101),
                cv2.warpAffine(mask.astype(np.uint8),matrix,(128,128),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(bool))
    front.reset(*view())
    def policy(name):
        pol=verify.ImageController(name,batch.Q3,seed,'Test',1.4,4.2,hover,mapper,scale,zscale,base['hardware'],base['bias_xy_m'])
        pol.stride=1;pol.offset=0
        return pol
    controllers=[policy(m) for m in models]
    c=controllers[0];frames=[];samples=[]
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
    def advance(t):
        eef=env.proprio()['eef_pos']
        u,info=front.step(*view())
        c.hover=hover if t<50 else .112
        action,meta=c.step(t,u,info,eef)
        if t<30:
            for other in controllers[1:]:
                a,_=other.step(t,u,info,eef)
                assert np.array_equal(action,a)
        frames.append([*eef,*env.position(),*action,*meta['ff'],meta['jump_rejected'],env.reversal])
        env.step(action)
    def checkpoint():
        return (copy.copy(D),copy.deepcopy({k:v for k,v in vars(env).items() if k not in ('raw','task','close')}),
                ctrl.goal_ori.copy(),env.raw.env.timestep,env.raw.env.cur_time,
                copy.deepcopy((front,c.filter,c.last_position,c.held,jitter)),len(frames),len(samples))
    def restore(state,keep_policy=False):
        nonlocal D,front,jitter
        data,attrs,ori,ts,tm,policy_state,n,m=state
        D=sim.data._data=copy.copy(data)
        vars(env).update(copy.deepcopy(attrs))
        ctrl.goal_ori=ori.copy()
        env.raw.env.timestep,env.raw.env.cur_time,env.raw.env.done=ts,tm,False
        front,filt,last,held,jitter=copy.deepcopy(policy_state)
        if not keep_policy:c.filter,c.last_position,c.held=filt,last,held
        del frames[n:];del samples[m:]
    sim.step=record
    all_a=[];all_b=[];before=[]
    try:
        M.geom_size[disk,0]=.018
        for t in range(30):advance(t)
        common=checkpoint()
        for c in controllers:
            restore(common,True)
            M.geom_size[disk,0]=.018
            for t in range(30,49):advance(t)
            branch=checkpoint()
            for ms in timing:
                restore(branch)
                M.geom_size[disk,0]=.018
                env.target['motion']['_advance']=ms/1000.
                for t in range(49,52):advance(t)
                assert len(samples)==1300 and max(row[6] for row in samples)==0
                before.append(samples[1200:1300])
                assert abs(np.argmax(np.asarray(before[-1])[:,4])*2-100-(20-ms))<=2
                drop=checkpoint()
                for r in radii:
                    restore(drop)
                    M.geom_size[disk,0]=r*.001
                    for t in range(52,54):advance(t)
                    assert len(samples)==1350
                    all_a.append(samples[1300:])
                    all_b.append(frames[30:])
        shape=(len(models),len(timing),len(radii))
        a=np.array(all_a).reshape(*shape,50,8)
        b=np.array(all_b).reshape(*shape,24,17)
        pre=np.array(before).reshape(*shape[:2],100,8)
        assert np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(pre).all()
        return dict(a=a,b=b,pre=pre,warm=np.array(frames[:30])[:,:13],model=models,ms=timing,rad=radii,seed=seed,rep=rep)
    finally:
        sim.step=step
if __name__=='__main__':
    i=int(sys.argv[1]);dest=root/'raw';dest.mkdir(exist_ok=True)
    try:
        if i<0:
            d=trial(7,-1,[0],[12])
            for j,m in enumerate(MODELS):
                old=np.load(sys.argv[2]+'/extra/r12_7_'+m+'_50.npz')
                for x,y in [(d['a'][j,0,0],old['a'][100:150]),(d['b'][j,0,0],old['b'][30:54]),(d['pre'][j,0],old['a'][:100])]:
                    print('equiv',m,np.abs(x-y).max());assert np.abs(x-y).max()<1e-7
        else:
            for seed in SEEDS[i::12]:
                for rep in range(5):
                    name=dest/f'i{seed:02d}_{rep}.npz'
                    if name.exists():continue
                    now=time.time();d=trial(seed,rep)
                    np.savez_compressed(name.with_suffix('.tmp.npz'),**d)
                    name.with_suffix('.tmp.npz').replace(name)
                    print('done',name.name,time.time()-now)
    finally:
        if batch.Reuse.last:batch.Reuse.release()
