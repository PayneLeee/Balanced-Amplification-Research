"""Panda interception, shared-state causal interventions, from the prior 20 Hz experiment."""
from fine import *
# Measured from the previous 210 pairs, before observing any new data.
DELAY=[-.155,.150,.160]   # fraction of a 50 ms sample on position feedback
LABEL=['B','K','A']
POST={0:[0,1,2],1:[1,0],2:[2,0]}
CONDITIONS={0:[12,10],20:[14,12]}
def experiment(seed,rep,old=False):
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
    jitter=np.random.default_rng((981000 if old else 1723000)+100*rep+seed)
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
    controllers=[policy(m) for m in MODELS]
    frames=[];samples=[];last=None;previous_ff=None
    axis=env.axis_world[:2].copy()
    neutral=M.geom_pos[disk].copy()
    assert np.allclose(neutral,[-.1,0,.106])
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
    def advance(t,active,delay=0.,velocity_delay=0.):
        nonlocal last,previous_ff
        eef=env.proprio()['eef_pos']
        u,info=front.step(*view())
        pos=controllers[0].last_position
        actions=[];ff=[]
        for c in controllers:
            c.hover=hover if t<50 else .112
            a,meta=c.step(t,u,info,eef)
            actions.append(a);ff.extend(meta['ff'])
        act=actions[active]
        if t<30:assert all(np.array_equal(act,x) for x in actions)
        if delay or velocity_delay:
            ref=pos[:2]+delay*(last[:2]-pos[:2])
            now=np.asarray(ff[2*active:2*active+2])
            past=np.asarray(previous_ff[2*active:2*active+2])
            corrected=1.4*(ref+verify.MIRROR-eef[:2])+4.2*(now+velocity_delay*(past-now))
            act[:2]=np.clip(corrected/scale,-1.,1.)
        previous_ff=ff
        last=pos
        frames.append([*eef,*env.position(),*act,*ff,meta['jump_rejected'],active,delay])
        env.step(act)
    def checkpoint():
        # Only the mutable state of the three parallel estimators is needed.
        states=[(c.filter,c.last_position,c.held) for c in controllers]
        return (copy.copy(D),copy.deepcopy({k:v for k,v in vars(env).items() if k not in ('raw','task','close')}),
                ctrl.goal_ori.copy(),env.raw.env.timestep,env.raw.env.cur_time,
                copy.deepcopy((front,states,jitter,last,previous_ff)),len(frames),len(samples))
    def restore(check):
        nonlocal D,front,jitter,last,previous_ff
        data,attrs,ori,ts,tm,states,n,m=check
        M.geom_pos[disk]=neutral;M.geom_size[disk,0]=.018
        D=sim.data._data=copy.copy(data)
        vars(env).update(copy.deepcopy(attrs))
        ctrl.goal_ori=ori.copy()
        env.raw.env.timestep,env.raw.env.cur_time,env.raw.env.done=ts,tm,False
        front,cc,jitter,last,previous_ff=copy.deepcopy(states)
        for c,parts in zip(controllers,cc):c.filter,c.last_position,c.held=parts
        del frames[n:];del samples[m:]

    sim.step=record
    results=[];logs=[];rads=[];codes=[]
    try:
        for t in range(30):advance(t,0)
        common=checkpoint()
        for idx in [1,2]:
            for mode in ['P','V','PV']:
                restore(common)
                d=DELAY[idx]
                u=d if 'P' in mode else 0.
                v=d if 'V' in mode else 0.
                for t in range(30,52):advance(t,idx,u,v)
                assert max(row[6] for row in samples)==0
                drop=checkpoint()
                for radius in [12,10]:
                    restore(drop)
                    M.geom_size[disk,0]=radius*.001
                    for t in range(52,54):advance(t,idx,u,v)
                    results.append(samples[1200:].copy());logs.append(frames[30:].copy())
                    rads.append(radius);codes.append(LABEL[idx]+mode)
        return dict(seed=seed,rep=rep,axis=axis,code=codes,rad=rads,a=np.array(results),b=np.array(logs),warm=np.array(frames[:30]))
    finally:
        M.geom_size[disk,0]=.018;sim.step=step
if __name__=='__main__':
    i=int(sys.argv[1]);dest=root/'constant';dest.mkdir(exist_ok=True)
    try:
        for seed in SEEDS[i::6]:
            for rep in [0,1]:
                name=dest/f'i{seed:02d}_{rep}.npz'
                if name.exists():continue
                now=time.time();d=experiment(seed,rep)
                np.savez_compressed(name.with_suffix('.tmp.npz'),**d)
                name.with_suffix('.tmp.npz').replace(name)
                print('done',name.name,time.time()-now)
    finally:
        if batch.Reuse.last:batch.Reuse.release()
