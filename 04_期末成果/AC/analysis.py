import pandas as pd,numpy as np,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'project/平衡放大'
E=root/'experiments'
F=E/'closedloop_mt_feedforward_v2'
def first(mask):return next(iter(np.flatnonzero(mask)),None)
rows=[];tries=[]
for r in pd.read_csv(F/'results/trajectory_metrics.csv').itertuples():
 if r.cohort not in ('clean','shake'):continue
 m=r.mode
 folder=F/(r.cohort+'_episodes')
 if m=='No-FF':folder=E/'closedloop_study3_mechanisms/exp4b_prefetch/episodes';m='Fixed-Prefetch'
 p,=folder.glob(f'{m}_s{r.seed}_v{r.speed}_*.npz')
 j=json.loads(p.with_suffix('.json').read_text())
 assert j['success']==r.success_rate
 with np.load(p) as a:
  t=a['target_position'];e=a['eef_position'];c=a['robot_target_contact'];g=a['action'][:,-1]>0
  h=~a['target_on_support'];q=a['gripper_qpos']
 assert len(t)==r.steps
 x=(e-t)*1000;err=np.linalg.norm(x[:,:2],axis=1)
 starts=np.flatnonzero(g&~np.r_[False,g[:-1]])
 k=first(c);b=first(g)
 lift=first(np.convolve((h&c).astype(int),np.ones(3),'valid')==3)
 end=next(iter(np.flatnonzero(~g & (np.arange(len(g))>b))),len(g)) if b!=None else 0
 d=dict(scene=r.cohort+str(r.speed),mode=r.mode,seed=r.seed,success=int(j['success']),over=r.wrong_way_overshoot_mm,rmse=r.tracking_rmse_mm,contact=k,close=b,lift=lift,attempts=len(starts),first_lift=int(lift!=None and b<=lift and lift+2<end),ever=int(lift!=None),lift_before200=int(lift!=None and lift<200),source=str(p.relative_to(E)))
 for name,i in [('contact',k),('close',b)]:
  if i is not None and i>0:d.update({name+'_xy':err[i],name+'_v':np.linalg.norm(x[i,:2]-x[i-1,:2])*20,name+'_z':x[i,2],name+'_width':abs(q[i,0]-q[i,1])*1000})
 # additional checks
 for n,f in enumerate(starts):
  u=f+int(np.sum(np.cumprod(g[f:])))
  if lift is not None and f>lift:break
  if f==0:continue
  tries.append(dict(scene=d['scene'],mode=r.mode,seed=r.seed,attempt=n+1,t=f,xy=err[f],v=np.linalg.norm(x[f,:2]-x[f-1,:2])*20,z=x[f,2],raised=int(lift!=None and f<=lift and lift+2<u),success=d['success']))
 for height in [30,40,50]:
  for frames in [2,3,5]:
   valid=(t[:,2]>t[0,2]+height/1000)&c
   d[f'h{height}_{frames}']=first(np.convolve(valid.astype(int),np.ones(frames),'valid')==frames)
 rows.append(d)
D=pd.DataFrame(rows);D.to_csv('A.csv',index=False)
print(D.groupby(['scene','mode'])[['success','ever','first_lift','lift_before200']].sum())
H=D[D.scene=='clean0.09']
print(H.groupby('success')[['over','rmse','contact_xy','close_xy','close_v','lift','attempts']].median().T)
print(pd.crosstab([H.ever,H.first_lift],H.success))
for ref in ['No-FF','IIR2-FF']:
 a,b=[H[H['mode']==m].set_index('seed').sort_index() for m in ['BA-FF',ref]]
 z=(a.success!=b.success)
 print(ref,pd.concat([i.loc[z,['success','lift','close_xy','close_v','contact_xy']] for i in (a,b)],axis=1).round(1).to_string())
S=[]
for p in (E/'neuromorphic_spiking_servo_v2/runs').glob('T_*/trajectory.npz'):
 j=json.loads(p.with_name('result.json').read_text());spec=j['spec']
 with np.load(p) as a:
  dist=np.linalg.norm(a['eef'][:,:2]-(a['target'][:,:2]+[-.1,0]),axis=1)
  ds=np.concatenate([dist[i+1:i+11] for i in np.flatnonzero(a['reversal']) if 35<=i<=199])
 rates={r:100*np.mean(ds<=r/1000) for r in range(1,51)}
 for r in [15,20]:assert np.isclose(rates[r],j['metrics'][f'lockon_{r}mm_pct'])
 S.append(dict(scene=spec['condition'],mode=spec['model'],seed=spec['init'],**{str(r):v for r,v in rates.items()}))
C=pd.DataFrame(S);assert len(C)==640
C.to_csv('C.csv',index=False)
M=C.groupby(['scene','mode']).mean().drop(columns='seed')
M.to_csv('C_mean.csv')
print(M.loc[(slice(None),['BA','IIR2_scaled','IIR2']),['5','10','15','20','25','30','40']].round(1).to_string())
T=pd.DataFrame(tries);T.to_csv('attempts.csv',index=False)
for s in D.scene.unique():
 a=T[T.scene==s]
 print(s,a.groupby(pd.cut(a.xy,[0,10,20,30,40,50,1000]))['raised'].agg(['sum','size']))
 h=D[D.scene==s]
 print(h.groupby(pd.cut(h.lift.fillna(500),[0,99,199,299,399,501])).success.agg(['sum','size']))
print(H.filter(regex='^h').notna().sum(),H[['close','contact']].isna().sum())
