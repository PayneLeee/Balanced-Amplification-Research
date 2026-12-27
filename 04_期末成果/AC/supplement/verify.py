"""07b mirror servo; controller sees RGB/own proprioception and static Dev locks only."""
from pathlib import Path
import os,sys,time,json
import numpy as np
from common7 import ROOT,DIR,DT,GAIN,FrozenFilter,gain,save,save_npz,sha
MIRROR=np.array([-.10,0.]);T=210;WARM=30

def metrics(a,speed):
    p=a['target'];goal=p[:,:2]+MIRROR;e=a['eef'];dist=np.linalg.norm(e[:,:2]-goal,axis=1)
    rev=np.flatnonzero(a['reversal']);events=[]
    for r in rev[(rev>=35)&(rev<=T-11)]:
        old=p[r-1,:2]-p[r-3,:2];old/=max(np.linalg.norm(old),1e-12);ee=e[r+1:r+11,:2];dd=dist[r+1:r+11]
        event=dict(reversal=int(r),post_rev_overshoot_mm=1000*max(0.,float(np.max((ee-e[r,:2])@old))),post_rev_rmse_mm=1000*float(np.sqrt(np.mean(dd**2))))
        for radius in [15,20]:
            event[f'lockon_{radius}mm_pct']=100*float(np.mean(dd<=radius/1000));event[f'reacquire_{radius}mm_pct']=100*float(np.any(dist[r:r+9]<=radius/1000))
        events.append(event)
    keys=['post_rev_overshoot_mm','post_rev_rmse_mm','lockon_15mm_pct','lockon_20mm_pct','reacquire_15mm_pct','reacquire_20mm_pct']
    out={k:float(np.mean([v[k]for v in events]))if events else None for k in keys}
    err=e[WARM:,:2]-goal[WARM:];power=np.abs(np.fft.rfft(err-err.mean(0),axis=0))**2;freq=np.fft.rfftfreq(len(err),DT);hf=float(power[freq>4].sum()/power.sum())if power.sum()>0 else 0.
    delta=np.diff(p[:,:2],axis=0);mapped=np.diff(a['plane_truth_xy'],axis=0);norm=np.linalg.norm(delta,axis=1);rel=np.linalg.norm(mapped-delta,axis=1)/np.maximum(norm,1e-12)
    eligible=(norm>=.8*speed*DT)&(norm<=1.2*speed*DT);eligible[:29]=False
    for r in rev:eligible[max(0,r-3):min(len(eligible),r+2)]=False
    visible=~a['occluded'][WARM:];position_error=np.linalg.norm(a['raw_position'][WARM:,:2]-p[WARM:-1,:2],axis=1);valid=position_error[visible]
    out.update(event_count=len(events),events=events,full_track_rmse_mm=1000*float(np.sqrt(np.mean(dist[WARM:]**2))),warm_end_tracking_error_mm=1000*float(dist[30]),
        eef_jerk_mps3=float(np.sqrt(np.mean(np.sum((np.diff(e[WARM:],n=3,axis=0)/DT**3)**2,axis=1)))),cmd_jerk=float(np.sqrt(np.mean(np.sum((np.diff(a['action'][WARM:,:2],n=3,axis=0)/DT**3)**2,axis=1)))),
        dropout_rate=float(a['occluded'].mean()),tracking_dropout_rate=float(a['occluded'][WARM:].mean()),jump_reject_rate=float(a['jump_rejected'].mean()),jump_outlier_only_rate=float(a['jump_outlier'].mean()),contact_steps=int(a['contact'].sum()),
        clipped_action_rate=float(a['action_clipped'][WARM:].mean()),expected_spike_mean_Hz=float(a['rate_mean'][WARM:].mean()),total_spikes=int(a['spike_count'][WARM:].sum()),spike_saturation_rate=float(a['rate_cap'][WARM:].mean()),adc_clip_rate=float(a['adc_rail'][WARM:].mean()),adc_overrange_rate=float(a['adc_overrange'][WARM:].mean()),
        finite=all(np.isfinite(v).all()for v in a.values()if np.issubdtype(v.dtype,np.number)),max_tracking_error_m=float(dist[WARM:].max()),max_eef_step_m=float(np.linalg.norm(np.diff(e,axis=0),axis=1).max()),
        error_highfreq_power_fraction=hf,persistent_highfreq_instability=bool(hf>.5 and dist[WARM:].max()>.05),min_halfperiod_frames=int(np.diff(rev).min())if len(rev)>1 else None,halfperiod_frames=np.diff(rev).tolist(),
        max_target_lift_m=float(np.max(p[:,2]-a['static_grounding'][0])),out_of_view_frames=int(np.sum(np.any((a['true_pixel']<0)|(a['true_pixel']>127),axis=1))),
        corrected_RGB_error_median_mm=1000*float(np.median(valid))if len(valid)else None,corrected_RGB_error_p95_mm=1000*float(np.quantile(valid,.95))if len(valid)else None,corrected_RGB_error_max_mm=1000*float(position_error.max()),
        geometry_uniform_frames=int(eligible.sum()),geometry_relative_median=float(np.median(rel[eligible]))if eligible.any()else None,geometry_relative_p95=float(np.quantile(rel[eligible],.95))if eligible.any()else None,geometry_max_abs_m=float(np.linalg.norm(mapped-delta,axis=1).max()))
    return out

class ImageController:
    def __init__(self,model,condition,seed,split,kp,kv,hover,mapper,scale,zscale,hardware,bias):
        self.model=model;self.condition=condition;self.kp=kp;self.kv=kv;self.hover=hover;self.mapper=mapper;self.scale=scale;self.zscale=zscale;self.hardware=hardware;self.bias=np.asarray(bias,float)
        self.filter=FrozenFilter(model)if model not in ['No-FF','GT-Vel-FF']else None;self.last_position=None
        self.uniform=np.random.default_rng(np.random.SeedSequence([20261210,73,0 if split=='Dev'else 1,seed])).random((T,16,2,20))
    def step(self,t,u,front,eef,gt_delta=None):
        assert gt_delta is None or self.model=='GT-Vel-FF'
        center=np.asarray(front['center_xy']);raw=self.mapper.unproject(center);raw[:2]-=self.bias
        if self.last_position is None:self.last_position=raw.copy()
        jump=bool(np.linalg.norm(raw[:2]-self.last_position[:2])>.030);rejected=bool(front['occluded']or jump);delayed=self.last_position.copy()
        if not rejected:self.last_position=raw.copy()
        y=np.zeros(16);v=np.zeros(2);flow=np.zeros(2);rates=np.zeros(16);count=0;rail=over=0.
        if self.filter:
            y=self.filter.step(u);v=y@DIR
            if self.condition in ['Q1a_Spiking_Clean','Q4_Spiking_Shake']:
                beta=self.hardware['beta_servo'];rates=np.clip(10+beta*np.maximum(y,0),0,100);counts=(self.uniform[t]<rates[:,None,None]*.0025).sum((1,2));count=int(counts.sum());flow=((counts/(2*DT)-10)@DIR)/(4*beta*gain(self.model))
            elif self.condition=='Q1b_ADC4bit_Clean':
                dq=self.hardware['ADC_delta_q'];codes=np.rint(v/dq);rail=float(np.mean(np.abs(codes)>=7));over=float(np.mean(np.abs(v)>self.hardware['V_FS']));flow=np.clip(codes,-7,7)*dq/(4*gain(self.model))
            elif self.model=='IIR2_scaled':flow=(self.filter.base_y@DIR)/4
            else:flow=v/(4*gain(self.model))
            ff=self.mapper.pixel_delta_to_world(center,flow)[:2]
        elif self.model=='GT-Vel-FF':ff=np.asarray(gt_delta,float)[:2].copy()
        else:ff=np.zeros(2)
        if rejected:ff[:]=0
        norm=np.linalg.norm(ff)
        if norm>.020:ff*=.020/norm
        if t==0 or (t-WARM)%self.stride==self.offset:self.held=ff.copy()
        ff=self.held.copy()
        if t<WARM:xy=2*(self.last_position[:2]+MIRROR-eef[:2])
        else:xy=self.kp*(delayed[:2]+MIRROR-eef[:2])+self.kv*ff
        raw_action=np.r_[xy/self.scale,(self.hover-eef[2])/self.zscale,np.zeros(3),-1.];action=np.clip(raw_action,-1,1)
        return action,dict(y=y,v=v,flow=flow,ff=ff,position=self.last_position.copy(),raw_position=raw,rate_cap=float(np.mean(rates>=100-1e-12)),rate_mean=float(rates.mean()),spike_count=count,adc_rail=rail,adc_overrange=over,action_clipped=bool(np.any(action!=raw_action)),jump_rejected=rejected,jump_outlier=jump)

def run(spec):
    global T
    T=spec.get("frames",210)
    from verify_env import DynamicEnv
    from frontend import MotionFrontend,RobotProjector
    from velocity_feedforward import CameraPlaneMapper,read_osc_scale,own_controller
    import cv2
    directory=ROOT/'runs'/spec['key'];assert not(directory/'result.json').exists(),spec['key'];directory.mkdir(parents=True,exist_ok=True)
    os.environ['SERVO_EPISODE_DIR']=str(directory)
    env=DynamicEnv(init=spec['init'],speed=spec['speed'],phase_seconds=6.,camera_size=128,period=spec.get("period"));started=time.time()
    try:
        grounding=spec['static_grounding'] # Dev calibration only; always passed for Test.
        if spec['split']=='Test':assert 'static_grounding'in spec and 'hardware'in spec
        hover=grounding+spec['hover_offset'];mapper=CameraPlaneMapper.from_env(env,size=128,plane_z=.04)
        scale,osc=read_osc_scale(env);ctrl=own_controller(env);zero=np.zeros(ctrl.control_dim);zunit=zero.copy();zunit[2]=1
        zscale=float(ctrl.scale_action(zunit)[2]-ctrl.scale_action(zero)[2]);assert np.allclose(scale,[.05,.05]) and zscale>0
        controller=ImageController(spec['model'],spec['condition'],spec['init'],spec['split'],spec['Kp'],spec['Kv'],hover,mapper,scale,zscale,spec.get('hardware',{}),np.asarray(spec['bias_xy_m']))
        controller.stride=20//spec.get('hz',20)
        controller.offset=spec.get('offset',0)
        front=MotionFrontend(initial_search_area=(24,48,44,30));projector=RobotProjector(env.raw,size=(128,128));jitter=np.random.default_rng(20000+spec['init'])
        def view():
            rgb=env.frame();mask=projector.mask()
            if 'Shake'in spec['condition']:
                d=jitter.normal(0,.25,2);matrix=np.array([[1,0,d[0]],[0,1,d[1]]],np.float32)
                rgb=cv2.warpAffine(rgb,matrix,(128,128),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                mask=cv2.warpAffine(mask.astype(np.uint8),matrix,(128,128),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(bool)
            return rgb,mask
        rgb,mask=view();front.reset(rgb,mask)
        targets=[];eefs=[];contacts=[];reversals=[];pixels=[];planes=[];actions=[];occlusions=[];evidence=[];ys=[];vectors=[];flows=[];ffs=[];posest=[];rawpos=[];frames=[];aux={k:[]for k in ['rate_cap','rate_mean','spike_count','adc_rail','adc_overrange','action_clipped','jump_rejected','jump_outlier']}
        last_gt=None
        for t in range(T+1):
            truth=env.truth();p=np.asarray(truth['target_position']);eef=np.asarray(env.proprio()['eef_pos']);pixel=mapper.project(p)
            targets.append(p);eefs.append(eef);contacts.append(truth['robot_target_contact']);reversals.append(truth['true_reversal']);pixels.append(pixel);planes.append(mapper.unproject(pixel)[:2])
            if t==T:break
            rgb,mask=view();u,info=front.step(rgb,mask)
            if spec.get('capture'):frames.append(rgb)
            # The privileged provider is the only route from target truth to actions.
            gt_delta=(np.zeros(3)if last_gt is None else p-last_gt)if spec['model']=='GT-Vel-FF'else None
            action,meta=controller.step(t,u,info,eef,gt_delta);last_gt=p.copy()
            evidence.append(u);ys.append(meta['y']);vectors.append(meta['v']);flows.append(meta['flow']);ffs.append(meta['ff']);posest.append(meta['position']);rawpos.append(meta['raw_position']);actions.append(action);occlusions.append(info['occluded'])
            for k in aux:aux[k].append(meta[k])
            env.step(action)
        a={k:np.asarray(v)for k,v in dict(target=targets,eef=eefs,contact=contacts,reversal=reversals,true_pixel=pixels,plane_truth_xy=planes,action=actions,occluded=occlusions,U=evidence,Y=ys,V=vectors,flow=flows,ff=ffs,estimated_position=posest,raw_position=rawpos,static_grounding=[grounding],**aux).items()}
        result=dict(spec=spec,metrics=metrics(a,spec['speed']),static_grounding=grounding,z_hover=hover,OSC=osc,zscale=zscale,camera=mapper.metadata(),seconds=time.time()-started,source7b_sha256={f:sha(ROOT/f)for f in ['verify.py','verify_env.py','official_preview.py','frontend.py','velocity_feedforward.py','common7.py']})
        save_npz(directory/'trajectory.npz',**a)
        if frames:save_npz(directory/'rgb.npz',rgb=np.asarray(frames,np.uint8))
        save(directory/'result.json',result);print('EPISODE_COMPLETE',spec['key'],json.dumps({k:result['metrics'][k]for k in ['post_rev_rmse_mm','lockon_15mm_pct','dropout_rate','contact_steps']}),flush=True)
        return result
    finally:env.close()

if __name__=='__main__':run(json.loads(Path(sys.argv[1]).read_text()))
