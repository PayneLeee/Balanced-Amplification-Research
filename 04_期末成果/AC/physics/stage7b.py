"""Locked 07b sequential gates and the one-shot640-episode confirmation matrix."""
import os,sys,json,time,subprocess,concurrent.futures
import numpy as np
from common7 import ROOT,save,sha,FrozenFilter,DIR,params,MODELS
from parallax7b import CARDS
CONDITIONS={'Q1a_Spiking_Clean':['BA','IIR2','IIR2_scaled','EMA','SNA','FNA'],'Q1b_ADC4bit_Clean':['BA','IIR2','IIR2_scaled','EMA','SNA','FNA'],'Q2_Float64_Clean':['No-FF','GT-Vel-FF','BA','IIR2','IIR2_scaled','EMA','SNA','FNA'],'Q3_Float64_Shake':['BA','IIR2','IIR2_scaled','EMA','SNA','FNA'],'Q4_Spiking_Shake':['BA','IIR2','IIR2_scaled','EMA','SNA','FNA']}
def execute(s,slot=0):
    save(ROOT/'configs/jobs'/f"{s['key']}.json",s);idx,uuid=CARDS[slot%len(CARDS)];env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,MUJOCO_EGL_DEVICE_ID=str(idx),__GL_SHADER_DISK_CACHE='0')
    with(ROOT/'logs'/f"{s['key']}.log").open('w')as f:p=subprocess.run(['bash','env_run.sh','servo7b.py',str(ROOT/'configs/jobs'/f"{s['key']}.json")],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    assert p.returncode==0,f"Failed {s['key']}; original log retained"
    return json.loads((ROOT/'runs'/s['key']/'result.json').read_text())
def batch(jobs,workers=36):
    out=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers)as pool:
        futures={pool.submit(execute,s,i):s for i,s in enumerate(jobs)}
        for f in concurrent.futures.as_completed(futures):
            d=f.result();out.append(d);print('BATCH',len(out),'/',len(jobs),d['spec']['key'],flush=True)
    return sorted(out,key=lambda d:d['spec']['key'])
def spec(key,bias,seed=0,model='GT-Vel-FF',kp=1.1,kv=3.6,split='Dev',condition='Q2_Float64_Clean',**extra):
    return dict(key=key,init=seed,model=model,Kp=kp,Kv=kv,split=split,condition=condition,speed=.14,hover_offset=.12,static_grounding=bias['static_grounding'],bias_xy_m=bias['bias_xy_m'],**extra)
def finish(audit):
    save('results/stage0_precheck_and_lock.json',audit);save('results/stage0_precheck_and_lock.sha256.json',dict(sha256=sha(ROOT/'results/stage0_precheck_and_lock.json')));print('STAGE0',audit['status'],audit.get('controller_lock',audit.get('reason')),flush=True)
    if audit['status']=='NO-GO':
        save('results/exp7b_v2_servo_summary.json',dict(status='not_run_NO_GO',formal_Test_episodes=0,planned=640,reason=audit['reason']))
        save('results/exp7b_v2_paired_stats.json',dict(status='not_applicable_NO_GO',pairs=[]));(ROOT/'results/exp7b_v2_episodes.csv').write_text('condition,model,init,post_rev_rmse_mm,post_rev_overshoot_mm,lockon_15mm_pct,lockon_20mm_pct\n')
        save('figures/demo_skip_receipt.json',dict(status='not_generated_NO_GO',reason='No Test run permitted'))
def main():
    assert(ROOT/'results/immutable_before_remote.json').exists();assert not(ROOT/'results/stage0_precheck_and_lock.json').exists()
    while not(ROOT/'results/dev_parallax_lock.json').exists():
        if(ROOT/'logs/parallax_pipeline.log').exists():
            log=(ROOT/'logs/parallax_pipeline.log').read_text()
            assert'Traceback'not in log,log[-2000:]
        time.sleep(2)
    bias=json.loads((ROOT/'results/dev_parallax_lock.json').read_text());assert bias['Test_used']is False
    sources=['servo7b.py','stage7b.py','parallax7b.py','common7.py','dynamic_env.py','official_preview.py','frontend.py','velocity_feedforward.py','env_run.sh']
    protocol=dict(guide_sha256=sha(ROOT/'configs/07b_神经形态视觉伺服四象限修正与收官指引.md'),source_sha256={f:sha(ROOT/f)for f in sources},frozen_models={m:params(m)for m in MODELS},sevenA_not_rerun=True,parallax_lock_sha256=sha(ROOT/'results/dev_parallax_lock.json'),phase_seconds=6.,steps=210,warmup_steps=30,mirror_xy_m=[-.1,0],plane_z=.04,Kp_warm=2.,Kz=1.,delay_pos=1,FF_norm_cap_m=.020,position_jump_cap_m=.030,
        Stage0A=dict(Kp=1.1,Kv=3.6,Dev=[0],gates='dropout<=5%,jump reject<=5%,contact0,RGB median<10mm/P95<20mm,halfperiod>=15,uniform geometry median<1%/P95<2%,finite'),
        RGB_error_eligibility='All tracking frames t>=30 with front.occluded false, including continuity-rejected raw estimates; no exclusion of accepted high-confidence mistakes',
        geometry_eligibility='t>=30,GT XY stepnorm0.8..1.2nominal,exclude +/-2 observations of reversal; all trajectory retained',
        NoFF_stability='All5Dev finite,contact0,dropout<=5%,maxtrackingXYerror<.25m,EEFstep<.05m;highfreq residual instability means >4Hz powerfraction>.5 AND peakerror>.05m (same preregistered operational definition as07)',
        Stage0B=dict(Kp=[.8,1.1,1.4],Kv=[3.,3.6,4.2],Dev=list(range(5)),episodes=60,selection='Minimum mean5Dev GT postrevRMSE among Kp with all5stable NoFF;ties lowerKp thenKv',GO='GT RMSE reduction>=35% and>=6mm,meanGT20mm frameoccupancy>=80%,15mm>=65%,eachGT contact0/dropout<=5%;no posthoc relaxation'),
        Stage0C='ReplayBA frozenfilter openloop over selectedGT CleanDev0..3 causalU,t>=30;beta60/p95positiveY;FS2*p95maxabsV;noTest or added modelselection',
        spiking='M2,16dir,20 independent Bernoulli2.5ms bins per50ms frame,r0=10,rmax100;softwareBinomial approximation,not exactPoisson/membraneLIF',random_spike='PCG64 SeedSequence[20261210,73,split0Dev1Test,init];210x16x2x20precomputed;identical acrossallmodels andconditions;allclocks advance on rejection',random_shake='PCG64(20000+init);independentGaussian0.25px XY translation atreset and eachframe;RGB+alignedrobotmask only;sharedQ3/Q4',
        float_IIR_scaled='Symbolically cancelexternalgain using retained baseIIR vector in ideal readout,so exactsameactions;hardware sees scaledY',statistics='20independentstates,paired5000bootstrap,Wilcoxon2sidedunadjusted;noeventpseudoreplication',scoring='Reversals35..199;next10observationsRMSE/frameoccupancy;eventreacquireanyrev..rev+8,alreadylockedat0counts;mean within episode first',conditions=CONDITIONS,Test_ids=list(range(10,20))+list(range(40,50)),planned_Test=640,GPU_available_selection=CARDS,EGL_device_binding='Explicit physical index0/1/2 AND full CUDA UUID; no probe of GPU3 needed',VLA_services=False,workers=36,demo='CapturefourformalTestseed10 runs:Q1aBA/IIR2/SNA plus Q2NoFF anchor (no velocityreadout);2x2labelanchortransparently')
    save('results/protocol7b.json',protocol);save('results/protocol7b.sha256.json',dict(sha256=sha(ROOT/'results/protocol7b.json')))
    audit=dict(status='running',parallax_lock=bias,stage0A=[],stage0B=[],protocol_sha256=sha(ROOT/'results/protocol7b.json'))
    d=execute(spec('A_GT_s0',bias));m=d['metrics'];ok=bool(m['finite']and m['dropout_rate']<=.05 and m['jump_reject_rate']<=.05 and m['contact_steps']==0 and m['corrected_RGB_error_median_mm']is not None and m['corrected_RGB_error_median_mm']<10 and m['corrected_RGB_error_p95_mm']<20 and m['min_halfperiod_frames']is not None and m['min_halfperiod_frames']>=15 and m['geometry_relative_median']is not None and m['geometry_relative_median']<.01 and m['geometry_relative_p95']<.02)
    audit['stage0A']=[dict(spec=d['spec'],metrics=m,passed=ok)];save('results/stage0_progress.json',audit)
    if not ok:audit.update(status='NO-GO',reason='Stage0A failed;fixed07bphysicalsettings retained, noTest');finish(audit);return
    jobs=[]
    for kp in [.8,1.1,1.4]:
        for seed in range(5):
            jobs.append(spec(f'B_NoFF_kp{kp:.1f}_s{seed}',bias,seed,'No-FF',kp,0))
            for kv in [3.,3.6,4.2]:jobs.append(spec(f'B_GT_kp{kp:.1f}_kv{kv:.1f}_s{seed}',bias,seed,'GT-Vel-FF',kp,kv))
    ds=batch(jobs);audit['stage0B']=[dict(spec=d['spec'],metrics=d['metrics'])for d in ds];stable=[]
    for kp in [.8,1.1,1.4]:
        rr=[d['metrics']for d in ds if d['spec']['Kp']==kp and d['spec']['model']=='No-FF']
        if all(m['finite']and m['contact_steps']==0 and m['dropout_rate']<=.05 and m['max_tracking_error_m']<.25 and m['max_eef_step_m']<.05 and not m['persistent_highfreq_instability']for m in rr):stable.append(kp)
    choices=[]
    for kp in stable:
        for kv in [3.,3.6,4.2]:
            rr=[d for d in ds if d['spec']['model']=='GT-Vel-FF'and d['spec']['Kp']==kp and d['spec']['Kv']==kv];choices.append((float(np.mean([d['metrics']['post_rev_rmse_mm']for d in rr])),kp,kv,rr))
    if not choices:audit.update(status='NO-GO',reason='No stableNoFFKp');finish(audit);return
    rmse,kp,kv,selected=min(choices,key=lambda x:x[:3]);baseline=float(np.mean([d['metrics']['post_rev_rmse_mm']for d in ds if d['spec']['model']=='No-FF'and d['spec']['Kp']==kp]));occ15=float(np.mean([d['metrics']['lockon_15mm_pct']for d in selected]));occ20=float(np.mean([d['metrics']['lockon_20mm_pct']for d in selected]));relative=(baseline-rmse)/baseline;absolute=baseline-rmse
    go=bool(relative>=.35 and absolute>=6 and occ20>=80 and occ15>=65 and all(d['metrics']['finite']and d['metrics']['contact_steps']==0 and d['metrics']['dropout_rate']<=.05 for d in selected))
    lock=dict(GO=go,Kp=kp,Kv=kv,delay_pos=1,Kz=1.,speed=.14,phase_seconds=6.,hover_offset=.12,mirror_xy_m=[-.1,0],bias_xy_m=bias['bias_xy_m'],static_grounding=bias['static_grounding'],GT_rmse_mm=rmse,NoFF_rmse_mm=baseline,relative_improvement=relative,absolute_improvement_mm=absolute,GT_lockon_15mm_pct=occ15,GT_lockon_20mm_pct=occ20,stable_Kp=stable,selected_GT_keys=[d['spec']['key']for d in selected],Dev_ids=list(range(5)))
    save('results/stage0_servo_lock.json',lock);save('results/stage0_servo_lock.sha256.json',dict(sha256=sha(ROOT/'results/stage0_servo_lock.json')));audit['controller_lock']=lock
    if not go:audit.update(status='NO-GO',reason='Stage0B operational GO failed; no relaxation');finish(audit);return
    positive=[];vectors=[]
    for d in selected:
        if d['spec']['init']>=4:continue
        with np.load(ROOT/'runs'/d['spec']['key']/'trajectory.npz')as z:u=z['U']
        f=FrozenFilter('BA');y=np.stack([f.step(x)for x in u]);positive.extend(y[30:][y[30:]>0]);vectors.extend(np.max(np.abs(y[30:]@DIR),axis=1))
    p95=float(np.quantile(positive,.95));v95=float(np.quantile(vectors,.95));hardware=dict(beta_servo=60/p95,positive_BA_p95=p95,V_FS=2*v95,ADC_delta_q=2*v95/7,M=2,r0=10,rmax=100,Dev_ids=[0,1,2,3],Test_used=False)
    save('results/stage0_hardware_lock.json',hardware);save('results/stage0_hardware_lock.sha256.json',dict(sha256=sha(ROOT/'results/stage0_hardware_lock.json')));audit.update(status='GO',stage0C=hardware);finish(audit)
    ss=[]
    for condition,models in CONDITIONS.items():
        for model in models:
            for seed in list(range(10,20))+list(range(40,50)):
                ss.append(spec(f'T_{condition}_{model}_s{seed}',bias,seed,model,kp,kv,'Test',condition,hardware=hardware,capture=bool(seed==10 and((condition=='Q1a_Spiking_Clean'and model in ['BA','IIR2','SNA'])or(condition=='Q2_Float64_Clean'and model=='No-FF')))))
    assert len(ss)==640;save('results/formal_Test_manifest.json',ss);batch(ss);save('results/exp7b_v2_execution_complete.json',dict(episodes=640,all_completed=True,Test_retuning=False));print('ALL640_COMPLETE',flush=True)
if __name__=='__main__':main()
