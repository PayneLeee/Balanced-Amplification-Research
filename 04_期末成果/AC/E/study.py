"""Reanalyse delay interventions. No model inference or simulator required."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
root=base.parents[1]/'project/平衡放大/experiments'
s2=root/'closedloop_pi05_v2/stage4_episodes'
s3=root/'closedloop_study3_mechanisms/exp4b_prefetch/episodes'
seeds=list(range(10,20))+list(range(40,45))
eps=[];events=[]
for path in sorted(s2.glob('*.json'))+sorted(s3.glob('*.json')):
 j=json.loads(path.read_text())
 if j['seed'] not in seeds: continue
 m=j['mode'].split('-')[0]
 if m not in ('BA','IIR2','EMA'):continue
 tag='prefetch' if path.parent==s3 else 'delay'+str(j['delay'])
 assert (j['H'],j['fallback'],j['period'],j['phase_seconds'],j['max_steps'])==(10,24,6,6,400)
 meta=dict(mode=m,seed=j['seed'],speed=j['speed'],protocol=tag)
 with np.load(path.with_suffix('.npz')) as a:
  xy=(a['eef_position']-a['target_position'])[:,:2]*1000
  d=np.linalg.norm(xy,axis=1);g=a['action'][:,-1]>0;con=a['robot_target_contact']
  high=~a['target_on_support']; pos=a['target_position'];hold=a['held']
  assert j['hold_steps']==sum(hold) and len(g)==j['steps']
  rev=np.flatnonzero(a['true_reversal'] & a['pre_contact'])
  f=np.flatnonzero(g & ~np.r_[False,g[:-1]])
  def start(mask):return next(iter(np.flatnonzero(mask)),np.nan)
  lift=start(np.convolve((con&high).astype(int),np.ones(3),'valid')==3)
  for k,i in enumerate(f):
   if i>lift:break
   end=i+int(np.cumprod(g[i:]).sum())
   events.append(dict(**meta,k=k+1,i=i,raised=int(i<=lift and lift+2<end),
    **{'lag'+str(l):d[i-l] if i>=l else np.nan for l in (0,2,5,10,15,20)}))
  r=rev[0] if len(rev) else None
  over=np.nan
  if r is not None and r>=2 and r+10<len(g):
   old=pos[r-1,:2]-pos[r-2,:2];old/=np.linalg.norm(old)
   ee=a['eef_position'][r:r+11,:2]
   over=1000*np.max((ee-ee[0])@old)
  first=rev[0] if len(rev) else -1
  assert first>=2 and first+10<len(g)
  meta.update(rev=int(first),travel=1000*np.linalg.norm(np.diff(ee,axis=0),axis=1).sum(),hold_window=hold[r:r+10].sum(),start_dist=d[r],end_dist=d[r+10],change=d[r]-d[r+10],z0=a["eef_position"][r,2],z10=a["eef_position"][r+10,2],precontact=int(a["pre_contact"][r+10]))
  eps.append(dict(**meta,hold=int(hold.sum()),calls=j['call_count'],steps=len(g),
   contact=int(con.any()),lift=lift,raised=int(np.isfinite(lift)),success=int(j['success']),over=over,
   gate=j['grasp_gate_config_sha256'],x0=pos[0,0],y0=pos[0,1],source=str(path.relative_to(root))))
D=pd.DataFrame(eps);T=pd.DataFrame(events)
assert len(D)==360 and D.gate.nunique()==1 and D.groupby(['mode','seed','speed','protocol']).size().eq(1).all()
D.to_csv(base/'episodes.csv',index=False);T.to_csv(base/'attempts.csv',index=False)
print(D.groupby(['seed','speed'])[['x0','y0']].agg(lambda x:np.ptp(x)).max())
print(D.groupby(['speed','protocol'])[['hold','calls','over','contact','raised','success']].mean().round(3))
print(D.groupby(['mode','protocol','speed'])[['raised','success']].sum().unstack())
print(pd.crosstab(D.raised,D.success))
print(T.groupby(['speed','protocol']).raised.sum())
rng=np.random.default_rng(20261216)
def summary(v):
 z=np.array(v)
 if not len(z):return np.nan,np.nan,np.nan
 return np.r_[z.mean(),np.percentile(rng.choice(z,(10000,len(z))).mean(1),[2.5,97.5])]
g=D.groupby(['speed','mode','protocol'])
g[['over','travel','hold','contact','raised','success']].mean().to_csv(base/'summary.csv')
def evaluate(w,keys,tag,f,v):
 a=w[w[v]==1].merge(w[w[v]==0],on=keys,suffixes=('_yes','_no'))
 assert not a.duplicated(keys+[x for x in a if x.startswith(('mode_','protocol_'))]).any()
 for j in f:
  z=(a[j+'_yes']-a[j+'_no']).dropna()
  a['score_'+j]=(z<0).astype(float)+.5*(z==0)
 a.to_csv(base/(tag+'.csv'),index=False)
 u=a.groupby('seed')[['score_'+j for j in f]].mean()
 for name in u:
  rows.append([tag,name,len(a),len(u),*summary(u[name])])
 if 'lag0' in f:rows.append([tag,'timing_difference',len(a),len(u),*summary(u.score_lag0-u.score_lag10)])
rows=[]
cols=['speed','seed','mode','protocol']
t=T.merge(D[cols+['over']],on=cols,validate='many_to_one')
for sp,w in t.groupby('speed'):
 for label,sub,by in [('delay',w[w.protocol!='prefetch'],['seed','mode']),('detector',w,['seed','protocol']),('prefetch',w[w.protocol.isin(['delay2','prefetch'])],['seed','mode'])]:
  name=label+str(sp)
  evaluate(sub,by+['k'],name+'_attempt',['over','lag20','lag15','lag10','lag5','lag2','lag0'],'raised')
  evaluate(D.merge(sub[cols].drop_duplicates(),on=cols),by,name+'_task',['over'],'success')
R=pd.DataFrame(rows,columns='tag variable pairs seeds mean lo hi'.split());R.to_csv(base/'match.csv',index=False)
print(R[R.variable.isin(['score_over','score_lag10','score_lag0','timing_difference'])].round(3).to_string(index=False))
# Within-episode contrast of a lift attempt versus the immediately preceding failure.
def adjacent(df,labels,cohort):
 df=df.sort_values(labels+['k']).copy()
 prev=df.groupby(labels).shift()
 selected=df.raised.eq(1)&prev.raised.eq(0)
 both=df.loc[selected,labels+['k']].copy()
 assert (df.k[selected]-prev.k[selected]).eq(1).all()
 for l in (20,15,10,5,2,0):
  key='lag'+str(l)
  diff=prev[key][selected]-df[key][selected]
  assert diff.notna().all()
  both[key]=diff
 both.to_csv(base/(cohort+'_retry.csv'),index=False)
 seeds=both.seed.unique()
 # Time negative control. Randomly swap the paired attempts jointly within an initial state.
 score=both.filter(regex='^lag').apply(lambda x:(x>0).astype(float)+.5*(x==0))
 u=score.groupby(both.seed).mean()
 z=u.lag0-u.lag10
 from itertools import product
 signs=np.array(list(product([-1,1],repeat=len(z))),dtype='int8')
 p=(np.abs(signs@z.to_numpy())>=abs(z.sum())-1e-9).mean()
 for k in u:
  checks.append([cohort,k,len(both),len(seeds),*summary(u[k]),np.nan])
 checks.append([cohort,'lag0_minus_lag10',len(both),len(seeds),*summary(z),p])
checks=[]
for name,h in [('delay',T[(T.speed==.09)&(T.protocol!='prefetch')]),('prefetch',T[(T.speed==.09)&(T.protocol=='prefetch')])]:
 adjacent(h,cols,name)
old=pd.read_csv(base.parent/'D/events.csv').rename(columns={'attempt':'k'})
for s in ['clean0.09','shake0.09']:
 adjacent(old[old.scene==s],['scene','mode','seed'],s)
checks=pd.DataFrame(checks,columns='cohort metric episodes seeds mean lo hi p_swap'.split())
checks.to_csv(base/'retry.csv',index=False)
print(checks[checks.metric.isin(['lag10','lag0','lag0_minus_lag10'])].round(4).to_string(index=False))
changes=[]
for s,d in D.groupby('speed'):
 for ref,alt in [('delay0','delay4'),('delay2','prefetch')]:
  for variable in ['over','success','raised','contact','hold','travel']:
   table=d.pivot(index=['seed','mode'],columns='protocol',values=variable)
   diff=table[alt]-table[ref]
   changes.append([s,ref,alt,variable,(diff>0).sum(),(diff<0).sum(),*summary(diff.groupby('seed').mean())])
delta=pd.DataFrame(changes,columns='speed ref alt measure greater smaller delta lo hi'.split())
delta.to_csv(base/'delta.csv',index=False);print(delta[delta.speed==.09].round(3).to_string(index=False))
# Falsification: compare adjacent failures before either attempt has lifted.
ctrl=[]
for name,w,index in [('delay',T[(T.speed==.09)&(T.protocol!='prefetch')],cols),('prefetch',T[(T.speed==.09)&(T.protocol=='prefetch')],cols),*[(s,old[old.scene==s],['scene','mode','seed']) for s in ['clean0.09','shake0.09']]]:
 w=w.sort_values(index+['k']).copy()
 prv=w.groupby(index).shift()
 w['closer']=(w.lag0<prv.lag0).astype(float)+.5*(w.lag0==prv.lag0)
 w=w[prv.raised==0]
 u=w.groupby(index+['raised']).closer.mean().unstack().dropna().groupby('seed').mean()
 ctrl.append([name,len(u),u[0].mean(),u[1].mean(),*summary(u[1]-u[0])])
ctrl=pd.DataFrame(ctrl,columns='cohort seeds fail_to_fail fail_to_lift diff lo hi'.split());print(ctrl.round(3));ctrl.to_csv(base/'control.csv',index=False)
# Prospective real rollout specification. Do not launch any services here.
tasks=[]
for seed in seeds+list(range(45,50)):
 for phase in [6.,5.5,5.,4.5]:
  for m in ['BA-FF','IIR2-FF','No-FF']:
   tasks.append(dict(seed=seed,speed=.09,mode=m,gamma=.5 if m!='No-FF' else 0.,phase_seconds=phase,gate_mode='all',experiment='reversal_phase_v1',outdir='phase_test_v1/episodes',shake_px=0.))
assert len(set((t['seed'],t['phase_seconds'],t['mode']) for t in tasks))==240
(base/'phase_tasks.json').write_text(json.dumps(tasks,indent=2))
pairs=[]
for s in ['clean0.09','shake0.09']:
 a=old[(old.scene==s)&(old.k==1)]
 a=a[a['mode'].isin(['BA-FF','IIR2-FF'])].copy()
 for row in a.itertuples():
  with np.load(root/row.source) as data:
   rr=np.flatnonzero(data['pre_contact'] & data['true_reversal'])
   assert rr[0]==25
   ee=data["eef_position"][25:36,:2];p=data["target_position"];old_dir=p[24,:2]-p[23,:2]
   a.loc[row.Index,"over"]=1000*np.max((ee-ee[0])@(old_dir/np.linalg.norm(old_dir)))
 u=a.pivot(index='seed',columns='mode',values=['over','xy','t','raised','success'])
 for k,x in u.iterrows():
  pairs.append(dict(scene=s,seed=k,over_diff=x.over['BA-FF']-x.over['IIR2-FF'],close_diff=x.xy['BA-FF']-x.xy['IIR2-FF'],ba_gap_ms=(x.t['BA-FF']-25)*50,iir_gap_ms=(x.t['IIR2-FF']-25)*50,task_diff=x.success['BA-FF']-x.success['IIR2-FF']))
P=pd.DataFrame(pairs);P.to_csv(base/'transfer.csv',index=False)
for s,v in P.groupby('scene'):
 print(s,v[['ba_gap_ms','iir_gap_ms']].median(),summary(v.close_diff),pd.crosstab(v.over_diff<0,v.close_diff<0))
