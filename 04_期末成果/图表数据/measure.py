"""Paired, frame-level direction response and RMS jerk. Run inside the chart data directory."""
import pandas as pd, numpy as np, json
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'AC/supplement'
data=pd.read_csv(root/'B_raw.csv').query('controller=="common"')
assert len(data)==60 and len(data.groupby(['model','seed']))==60
assert data.kp.eq(1.4).all() and data.kv.eq(4.2).all()
groups=['BA','FNA','SNA','EMA','IIR2']
trials=[]; events=[]
for seed,g in data.groupby('seed'):
    ref=None
    for r in g.itertuples():
        a=np.load(root/'runs'/r.key/'trajectory.npz')
        tar=a['target'][:,:2];pos=a['eef']
        k=np.flatnonzero(a['reversal']);k=k[k>=40]
        if ref is None:ref=(tar,k)
        assert len(k)==8 and np.array_equal(k,ref[1]) and np.allclose(tar,ref[0],atol=1e-7)
        jerk=np.linalg.norm(np.diff(pos[40:],n=3,axis=0)*20**3,axis=1)
        jerk=np.mean(jerk**2)**.5
        assert abs(jerk-r.jerk)<1e-7
        dist=np.linalg.norm((pos[:,:2]-tar+np.array([.10,0]))*1000,axis=1)
        frames=np.arange(40,len(dist))[:,None]-k
        age=np.arange(40,len(dist))[:,None]-np.flatnonzero(a['reversal'])[None,:]
        err=np.mean(dist[40:][np.any((age>0)&(age<=10),axis=1)]**2)**.5
        assert abs(err-np.sqrt(r.turn))<1.e-6
        trials.append((seed,r.model,jerk,err,r.flag))
        for n in k:
            axis=tar[n+5]-tar[n]
            axis/=np.linalg.norm(axis)
            assert np.dot(tar[n]-tar[n-1],axis)>0
            # First video interval, ending in frame n+j, whose hand motion points the new way.
            dx=np.diff(pos[n-1:n+9,:2],axis=0)@axis
            j=np.nonzero(dx>0)[0][0]
            idx2=np.flatnonzero((dx[1:]>0)&(dx[:-1]>0)); j2=idx2[0] if len(idx2) else np.nan
            events.append((seed,r.model,n,j*50,j2*50,dx[0]>0))
events=pd.DataFrame(events,columns=['seed','model','target_frame','delay_ms','confirm_two_ms','already_aligned'])
df=pd.DataFrame(trials,columns=['seed','model','jerk','early_rmse','flag']).merge(events.groupby(['seed','model'],as_index=False)[['delay_ms','confirm_two_ms']].mean(),validate='one_to_one')
assert len(df)==60 and len(events)==480
events.to_csv('turns.csv',index=False)
df.to_csv('by_seed.csv',index=False)
piv=events.pivot(index=['seed','target_frame'],columns='model',values='delay_ms')
def pivot(k):return df.pivot(index='seed',columns='model',values=k)
t=pivot('delay_ms');j=pivot('jerk')
ids=np.random.default_rng(20261224).integers(0,12,(50000,12))
def ci(a):return np.quantile(a,[.025,.975]).tolist()
def boot(a):return a.values[ids].mean(1)
m={}
for model in groups:
    z=piv[model]-piv.BA
    out={'model':model,'ms':float(t[model].mean()),'jerk':float(j[model].mean()),'turn':float(pivot('early_rmse')[model].mean()),
    'sooner':float((t.BA-t[model]).mean()),'smoother':float(100*(1-j[model].mean()/j.BA.mean())),
    'earlier_count':int((z<0).sum()),'same':int((z==0).sum()),'later_count':int((z>0).sum()),
    'ms_ci':ci(boot(t.BA-t[model])),'smooth_ci':ci(100*(1-boot(j[model])/boot(j.BA))),
    'abs_jerk_ci':ci(boot(j[model])),'abs_time_ci':ci(boot(t[model]))}
    m[model]=out
    print(model,' '.join(f'{k}:{v:.3f}' if isinstance(v,(float,int)) else str(np.round(v,2)) for k,v in list(out.items())[1:]))
print('BA jerk vs FNA',100*(1-j.BA.mean()/j.FNA.mean()))
print('Excluding flagged pairs',t[~pivot('flag').any(axis=1)].mean().round(3).to_dict())
print('Matched seed 19, 72',piv.loc[(19,72)].to_dict())
print('All intervals match', np.all((piv-piv.BA.values[:,None])%50==0))
Path('results.json').write_text(json.dumps(m,indent=1))
