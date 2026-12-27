"""Score actual physical episodes. Use only result.json files written after trajectory completion."""
from pathlib import Path
import csv,json,sys
import numpy as np
rows=[]
def score(path):
    d=json.loads(path.read_text())
    s=d['spec'];m=d['metrics'];k=s['key'];a=np.load(path.parent/'trajectory.npz')
    e=a['eef'];p=a['target'];t0=40
    dist=np.linalg.norm((e[:,:2]-p[:,:2]+[.10,0])*1000,axis=1)
    rev=np.flatnonzero(a['reversal'])
    ev=rev[(rev>=t0)&(rev+10<len(p))]
    w=ev[:,None]+np.arange(1,11)
    window=np.zeros(len(p),bool);window[w]=True
    def rms(z):return np.sqrt(np.mean(z**2)) if z.size else None
    def jerk(e):return rms(np.linalg.norm(np.diff(e,axis=0,n=3)*8000,axis=1))
    assert abs(m['full_track_rmse_mm']-rms(dist[30:]))<1e-8
    assert abs(m['eef_jerk_mps3']-jerk(e[30:]))<1e-8
    assert m['finite'] and len(e)==len(a['action'])+1
    reject=a['jump_rejected'][t0:]
    pix_err=np.linalg.norm(a['raw_position'][t0:,:2]-p[t0:-1,:2],axis=1)*1000
    pr=s.get('period',0);delta=np.diff(p[t0:,:2],axis=0)
    if s.get("hz"):
        st=20//s['hz']
        for t in range(t0,len(e)-1):
            assert np.array_equal(a['ff'][t],a['ff'][t-(t-30-s['offset'])%st])
    intact=not (m['contact_steps'] or m['out_of_view_frames'] or reject.mean()>.05 or np.quantile(pix_err,.95)>30 or m['max_target_lift_m']>.04)
    return dict(key=k,study=k.split('_')[0],q=s['condition'][:2],model=s['model'],seed=s['init'],cap=s.get('caps',[0])[0],first_error=np.linalg.norm(a['raw_position'][0,:2]-p[0,:2])*1000,kp=s['Kp'],kv=s['Kv'],phase=s.get('offset',0),hz=s.get('hz',20),period=pr,score_start=t0,frames=len(e)-1,events=len(ev),actual_period=np.diff(rev).mean()*.05,median_speed=np.median(np.linalg.norm(delta,axis=1))/.05,rmse=rms(dist[t0:]),post=np.sqrt(np.mean(dist[w]**2,axis=1)).mean(),jerk=jerk(e[t0:]),clip=a['action_clipped'][t0:].mean(),lock15=(dist[w]<=15).mean(),share=window[t0:].mean(),mse_post=np.mean((window*dist**2)[t0:]),mse_else=np.mean(((~window)*dist**2)[t0:]),rmse_30=m['full_track_rmse_mm'],jerk_30=m['eef_jerk_mps3'],post_30=m['post_rev_rmse_mm'],contact=m['contact_steps'],outside=m['out_of_view_frames'],lift=m['max_target_lift_m'],dropout=a['occluded'][t0:].mean(),reject=reject.mean(),rgb95=np.quantile(pix_err,.95),intact=intact)

for path in sorted(Path('runs').glob('*_*/result.json')):
    rows.append(score(path))
if not rows:sys.exit('No data')
with open('physical.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),'episodes, failed tracking:',sum(not r['intact'] for r in rows))
