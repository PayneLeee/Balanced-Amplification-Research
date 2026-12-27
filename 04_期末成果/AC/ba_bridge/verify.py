"""Audit discretisation of a fixed engineering BA ring. No fitting and no trial selection."""
from pathlib import Path
import os, sys, subprocess, hashlib, ctypes as ct, json, platform
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
AC=HERE.parent
base=AC/'ba_priority'
sys.path[:0]=[str(HERE),str(AC/'bead'),str(AC/'engineering')]
import numpy as np, pandas as pd, cv2, mujoco
import flow_sensor, bench, arm
from common7 import FrozenFilter,GAIN,DIR
cv2.setNumThreads(1)
TAU=.060
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load():
    binary=HERE/'ring.so'
    args=['cc','-O3','-std=c11','-ffp-contract=off','-fPIC','-dynamiclib' if sys.platform=='darwin' else '-shared',str(HERE/'ring.c'),'-o',str(binary)]
    subprocess.run(args,check=True)
    lib=ct.CDLL(str(binary));P=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.ring.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_double,P,P,P,P]
    lib.ring.restype=None
    return lib
def recompute(flows,n,lib):
    phi=np.arange(n)*2*np.pi/n
    D=np.column_stack([np.cos(phi),np.sin(phi)])
    # Both encodings start from the individual vectors measured between real input frames.
    U=np.zeros((len(flows),n))
    for t,f in enumerate(flows[1:],1):
        dots=(f@D.T if n==16 else np.einsum('ij,kj->ik',f,D,optimize=False))
        U[t]=np.maximum(dots,0.).mean(0)
    v=np.empty((len(U),2));diag=np.zeros_like(v)
    lib.ring(n,len(U),TAU,np.inf,D,U,v,diag)
    assert np.isfinite(v).all() and (diag[:,1]==0).all()
    return U,v,diag[:,0].astype('int32')
def norm(x):return np.linalg.norm(x,axis=-1)
def maxabs(x):return np.abs(x).max()
def replay(seed,lib,kv,main):
    with np.load(base/'runs'/f'{seed}_BA.npz') as data: old=dict(data)
    board=bench.path('weave',seed)
    assert np.array_equal(board,old['board_y'])
    cam=flow_sensor.measure(board[::arm.SUB],seed,.2,return_frames=True)
    assert np.array_equal(cam['pos'],old['pos']) and np.array_equal(old['U'],cam['U'])
    assert len(cam['flows'])==len(old['cmd'])+1 and len(cam['frames'])==141
    assert kv==old['kv'] and old['kp']==.48 and old['rate']==24 and old['lag']==0
    u16,x16,r16=recompute(cam['flows'],16,lib)
    u512,x512,r512=recompute(cam['flows'],512,lib)
    assert np.array_equal(u16,old['U'])
    original=FrozenFilter('BA')
    assert original.p['tau']==TAU
    y=np.array([original.step(u)@DIR/(4*GAIN) for u in u16])
    scale=.001*cam['mm_per_px']
    assert maxabs(x16-y)<1e-11 and maxabs(x16[:,0]*scale-old['disp'])<1e-14
    def repeat(v):
        return arm.control(cam['pos'],v[:,0]*scale,kv,.48,24.,ref=board,lag=0)
    a,b=repeat(x16),repeat(x512)
    verify_cmd=maxabs(a['cmd']-old['cmd']);verify_q=maxabs(a['q']-old['q'])
    verify_tip=1.e3*max(norm(a['tip']-old['tip']))
    assert verify_cmd<1e-10 and verify_q<1e-10 and verify_tip<1e-8
    scores=[bench.score(r,board) for r in (a,b)]
    for item in ('cover','rmse','jerk','jerk500','longest'):
        assert abs(scores[0][item]-main.loc[seed,item])<1.e-7
    # Pointwise geometric decisions, before aggregating cover by workpiece.
    grid=400+(np.arange(1800)+.5)*.1
    def within(r):
        tip=r['tip'][500:]*1000
        e=np.interp(grid,tip[:,0],tip[:,1]-board[500:]*1000)
        return abs(e)<=1.5
    mask16,mask512=within(a),within(b)
    assert abs(100*mask16.mean()-scores[0]['cover'])<1e-10 and abs(100*mask512.mean()-scores[1]['cover'])<1e-10
    dv=norm(x16-x512);dt=norm(a['tip']-b['tip'])*1.e3
    fs=cam['frames']
    np.savez_compressed(HERE/'input'/f'{seed}.npz',frames=fs,points=cam['valid_points'],flow=np.vstack(cam['flows']),pos=cam['pos'],U16=u16,U512=u512)
    if seed==68130:
        for j in (60,61):
            assert cv2.imwrite(str(HERE/f'camera_{seed}_{j}.png'),fs[j])
    np.savez_compressed(HERE/'replay'/f'{seed}.npz',time=a['t'],board_y=board,disp16=x16,disp512=x512,rect16=r16,rect512=r512,cmd16=a['cmd'],cmd512=b['cmd'],tip16=a['tip'],tip512=b['tip'],within16=mask16,within512=mask512)
    row=dict(seed=seed,frames=len(fs),flow_pairs=len(fs)-1,rect16_frames=np.count_nonzero(r16),rect512_frames=np.count_nonzero(r512),
        rect16_used=np.count_nonzero(r16[:-1]),rect512_used=np.count_nonzero(r512[:-1]),max_input_U16=maxabs(old['U']-u16),
        max_ref16_px=max(norm(x16-y)),max_ref16_cmd_mps=verify_cmd,max_ref16_q_rad=verify_q,max_ref16_tip_mm=verify_tip,
        max_disp_px=dv.max(),max_used_disp_px=dv[:-1].max(),sse_disp_px2=np.sum(dv*dv),disp_max_frame=np.argmax(dv),
        max_tip_mm=dt.max(),max_tip_pass_mm=dt[500:].max(),max_lat_mm=1.e3*maxabs(a['tip'][:,1]-b['tip'][:,1]),
        max_cmd_mps=maxabs(a['cmd']-b['cmd']),max_tip_step=np.argmax(dt),sse_tip_mm2=np.sum(dt*dt),steps=len(dt),changed_bins=np.count_nonzero(mask16!=mask512))
    for n,sc in zip((16,512),scores):
        for f in ('cover','rmse','longest','jerk','jerk500'):
            row[f'{f}_{n}']=sc[f]
    row['cover_diff_pp']=scores[0]['cover']-scores[1]['cover']
    flowdf=pd.DataFrame(dict(seed=seed,frame=np.arange(len(fs)),measured=np.arange(len(fs))>0,used=np.arange(len(fs))<len(fs)-1,rectified16=r16,rectified512=r512,dx16=x16[:,0],dy16=x16[:,1],dx512=x512[:,0],dy512=x512[:,1],difference_px=dv))
    return row,flowdf
def main():
    for folder in ['input','replay']:(HERE/folder).mkdir(exist_ok=True)
    lib=load()
    locked=pd.read_csv(base/'locked.csv',float_precision='round_trip').query("phase=='main' and model=='BA'")
    assert len(locked)==1
    reference=AC.parent/"tmp/ba_modes/experiment/ring.c"
    if reference.exists():assert sha(HERE/"ring.c")==sha(reference)
    kv=float(locked.gain.iloc[0])
    refs=pd.read_csv(base/'test.csv').query("phase=='main' and model=='BA'").set_index('seed')
    assert sorted(refs.index)==list(range(68100,68164))
    rows=[];fr=[]
    for seed in sorted(refs.index):
        r,f=replay(seed,lib,kv,refs)
        rows.append(r);fr.append(f)
    d=pd.DataFrame(rows)
    assert np.isfinite(d.values).all()
    d.to_csv(HERE/'per_seed.csv',index=False)
    pd.concat(fr,ignore_index=True).to_csv(HERE/'per_frame.csv',index=False)
    vals=dict(seeds=len(d),kv=kv,kp=.48,lag=0,tau=TAU,rate=24.,mm_per_pixel=.5)
    for field in ['frames','flow_pairs','rect16_frames','rect512_frames','rect16_used','rect512_used','steps','changed_bins']:
        vals[field]=int(d[field].sum())
    for field in ['max_input_U16','max_ref16_px','max_ref16_cmd_mps','max_ref16_q_rad','max_ref16_tip_mm','max_disp_px','max_used_disp_px','max_tip_mm','max_tip_pass_mm','max_lat_mm','max_cmd_mps']:
        vals[field]=float(d[field].max())
    for field in ['cover_16','cover_512','cover_diff_pp','rmse_16','rmse_512','longest_16','longest_512','jerk_16','jerk_512','jerk500_16','jerk500_512']:
        vals[field]=float(d[field].mean())
    vals['rms_disp_px']=float(np.sqrt(d.sse_disp_px2.sum()/d.frames.sum()))
    vals['rms_tip_mm']=float(np.sqrt(d.sse_tip_mm2.sum()/d.steps.sum()))
    vals['max_abs_cover_diff_pp']=float(d.cover_diff_pp.abs().max())
    vals['rect16_seeds']=int((d.rect16_frames>0).sum()); vals['rect512_seeds']=int((d.rect512_frames>0).sum())
    (HERE/'summary.json').write_text(json.dumps(vals,indent=2)+'\n')
    print(json.dumps(vals,indent=2),flush=True)
    src=[HERE/'verify.py',HERE/'flow_sensor.py',HERE/'ring.c',base/'trial.py',base/'test.csv',base/'locked.csv',AC/'bead'/'sensor.py',AC/'bead'/'bench.py',AC/'bead'/'arm.py',AC/'engineering'/'filters.py',AC/'engineering'/'params.json',AC/'engineering'/'common7.py',AC/'engineering'/'locked_params_v2_1.json',AC/'physics/_setup/lib/robosuite/models/assets/robots/panda/robot.xml']
    src+=sorted((base/'runs').glob('*_BA.npz'))
    meta=dict(python=sys.version,opencv=cv2.__version__,mujoco=mujoco.__version__,numpy=np.__version__,pandas=pd.__version__,compiler=subprocess.check_output(['cc','--version']).decode().splitlines()[0],sha256={os.path.relpath(k,HERE):sha(k) for k in src})
    (HERE/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__': main()
