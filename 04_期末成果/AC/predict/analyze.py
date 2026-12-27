from pathlib import Path
import json,sys
from stats import *
from pick_grid import choose,NAMES
from choose_extra import extra
HERE=Path(__file__).resolve().parent
def collect(stage):
 rows=[]
 for folder in sorted(Path(stage).glob('*_*')):
  seed,rep,v,noise=folder.name.split('_')
  src=np.load(folder/'source.npz')
  ref=src['ref'];r=int(src['rev'])
  assert r>=48 and r<=54
  for f in folder.glob('*_*.npz'):
   m,delta,name,*args=f.stem.split('_')
   m=int(m);delta=int(delta)
   lead=int(args[2]) if args else 8
   k=r+delta
   with np.load(f) as data:
    tr=data['tr']
    signal=data['signal'] if stage in ('live','live2') else src[name]
   assert tr.shape==(k+23-35,11) and np.isfinite(tr).all() and np.array_equal(tr[:,0],np.arange(35,k+23))
   a=k-35
   idx=np.flatnonzero(tr[:,7]);first=int(tr[idx[0],0]) if len(idx) else k+23
   ok=(tr[:,6]-ref[0,2]>.04)&(tr[:,7]==1)
   err=np.linalg.norm(tr[:,1:3]-tr[:,4:6],axis=1)*1000
   pred=signal[:,:2]+m*signal[:,2:4]
   times=np.arange(r,min(r+3,k+3))
   instant=np.linalg.norm(pred[times]-ref[times+m,:2],axis=1)*1000
   free=(tr[:,0]<first)&(tr[:,0]<=k+2)
   # Component of actual motion along the incoming direction.
   fall=np.flatnonzero((tr[:,0]>=r-1)&(tr[:,0]<=r+2)&(tr[:,10]>0)&(tr[:,0]<first))
   true_ms=(k-tr[fall[0],0])*50 if len(fall) else np.nan
   label={'BA60':'BA','BA':'BA72','IIR2':'IIR2matched','IIR2old':'IIR2','EMA':'EMAmatched','EMAold':'EMA'}.get(name,name)
   if not m:label='none'
   rows.append(dict(stage=stage,seed=int(seed),rep=int(rep),speed=float(v),noise=float(noise),T=m*50,gap=delta*50,lead=lead*50,model=label,success=int(ok[-5:].all()),strict=int(ok[-5:].all() and tr[-5:,9].all()),anylift=int(ok.any()),contact=int(bool(len(idx))),both=int(tr[:,9].any()),close_mm=err[a],height_mm=1000*(tr[-1,6]-ref[0,2]),pre_turn=int(first>r),actual_ms=true_ms,first_contact_ms=(first-r)*50 if len(idx) else np.nan,early_nominal_pred_mm=instant.mean(),reject_rate=signal[35:k+3,4].mean(),free_track_mm=err[free].mean() if free.any() else np.nan))
  src.close()
 d=pd.DataFrame(rows).sort_values(['stage','speed','lead','gap','T','model','seed','rep'])
 keys=['speed','lead','T','gap','model','seed','rep']
 assert not d.duplicated(keys).any()
 d.to_csv(stage+'.csv',index=False,float_format='%.8g')
 print(stage,len(d),d.success.sum(),d.strict.sum(),d.seed.nunique(),d.rep.nunique())
 return d
def cross(d,stage):
 cols=['speed','lead','gap','T']
 grid=d.pivot_table(index=cols,columns='model',values='success',aggfunc='sum')
 grid['n']=d.groupby(cols+['model']).size().groupby(level=[0,1,2,3]).min()
 grid['best_diff_pp']=100*(grid.BA-grid[['AB','KF','IIR2','EMA']].max(axis=1))/grid.n
 grid.to_csv(stage+'_grid.csv',float_format='%.6g')
def results(d,tag,m='BA',baselines=('IIR2','EMA','AB','KF'),score='success'):
 t=d.pivot(index=['seed','rep'],columns='model',values=score)
 if m!='BA':t=t.drop(columns=['BA']).rename(columns={m:'BA'})
 assert len(t)==(114 if tag in ['primary','primary_both','replicate','replicate_both'] else 38)
 assert not t[['BA',*baselines]].isna().any().any()
 stats=pd.DataFrame([paired(t,b)for b in baselines])
 stats['p_holm']=holm(stats.p)
 stats.insert(0,'group',tag)
 return stats
def analyze():
 spec=json.load(open('selected.json'));other=json.load(open('secondary.json'))
 assert choose()==spec and extra()==other
 h=spec['m']*50;g=spec['d']*50
 df=pd.concat([pd.read_csv(n+'.csv')for n in ['dev','extra','test','live','second','slow','repeat','live2']],ignore_index=True)
 df.to_csv('episodes.csv',index=False,float_format='%.8g')
 print('total',len(df))
 assert df.groupby('stage').size().to_dict()==dict(dev=1872,extra=960,test=38*34,live=190,second=228,slow=418,repeat=684,live2=190)
 for stage,sub in df.groupby('stage'):
  assert set(sub.seed)==set(range(12) if stage=='dev' else range(6) if stage=='extra' else range(12,50))
 summary=df.groupby(['stage','speed','lead','gap','T','model']).agg(n=('success','size'),lifts=('success','sum'),strict=('strict','sum'),success_rate=('success','mean'),anylift=('anylift','sum'),mm=('close_mm','mean'),finger=('both','mean'),has_turn=('actual_ms','count'),actual_ms=('actual_ms','median'),first_contact=('first_contact_ms','median'),height=('height_mm','mean'),rejected=('reject_rate','mean'),predict_mm=('early_nominal_pred_mm','mean')).reset_index()
 summary.to_csv('rates.csv',index=False,float_format='%.8g')
 p=df.query('stage=="test" and T==@h and gap==@g')
 a=results(p.query("model not in ['BA72','IIR2matched','EMAmatched']"),'primary')
 b=results(df.query('stage=="second" and T>0'),'second')
 main=pd.concat([a,b],ignore_index=True);main['p_holm8']=holm(main.p)
 main.to_csv('primary.csv',index=False,float_format='%.9g')
 print(main.round(4).to_string(index=False))
 rp=df.query('stage=="repeat"')
 rc=results(rp.query("model not in ['BA72','IIR2matched','EMAmatched']"),'replicate')
 twelve=pd.concat([main,rc],ignore_index=True)
 twelve['holm12']=holm(twelve.p)
 twelve.to_csv('all_candidates.csv',index=False,float_format='%.10g')
 print(twelve.tail(4).round(5).to_string(index=False))
 others=[results(rp,'replicate_both',score='strict'),results(rp.query('rep==5'),'replicate_matched','BA72',('IIR2matched','EMAmatched','AB','KF')),results(df.query('stage=="live2"'),'live2'),results(p,'primary_both',score='strict'),results(p.query('rep==0'),'matched','BA72',('IIR2matched','EMAmatched','AB','KF')),results(df.query('stage=="live"'),'live')]
 for lead in (400,500):
  others.append(results(df.query('stage=="slow" and T>0 and lead==@lead'),'slow'+str(lead)))
 for (t,gap),group in df.query('stage=="test" and rep==0 and T>0').groupby(['T','gap']):
  others.append(results(group,f'{t}_{gap}'))
 for stage in ('test','second','slow'):
  u=df.query("stage==@stage and T==0")
  v=df[(df.stage==stage)&(df.model=='BA')&(df.lead==u.iloc[0].lead)&(df.gap==u.iloc[0].gap)&(df['T']==(h if stage!='second' else other['m']*50))&(df.rep==u.iloc[0].rep)]
  others.append(results(pd.concat([u,v]),stage+'_vs_none',baselines=['none']))
 x=pd.concat(others,ignore_index=True);x['holm_all_secondary']=holm(x.p);x.to_csv('sensitivity.csv',index=False,float_format='%.9g')
 inter=[]
 screen=df.query('stage=="test" and rep==0 and T>0')
 he=50 if h!=50 else 150;ge=500 if g!=500 else 100
 for model in ['IIR2','EMA','AB','KF']:
  z=screen.pivot(index=['seed','T','gap'],columns='model',values='success')
  z=(z.BA-z[model]).unstack(['T','gap'])
  interaction=(z[h,g]-z[he,g])-(z[h,ge]-z[he,ge])
  ix=interaction.to_numpy()
  ci=np.quantile(boot(38)@ix*100/38,[.025,.975])
  inter.append([model,ix.mean()*100,*ci,exact(ix)])
 q=pd.DataFrame(inter,columns=['model','triple_diff_pp','lo','hi','p'])
 q['holm']=holm(q.p);q.to_csv('interactions.csv',index=False)
if __name__=='__main__':
 import os
 os.chdir(HERE)
 for st in sys.argv[1:]:
  if st=='all':analyze()
  else:
   d=collect(st)
   if st in ['dev','extra']:cross(d,st)
