from pathlib import Path
import numpy as np,pandas as pd
base=Path(__file__).resolve().parents[1]
D=pd.read_csv(base/'episodes.csv')
T=pd.read_csv(base/'attempts.csv')
keys=['scene','seed','mode']
T=T.merge(D[keys+['over','source','lift']],on=keys,validate='many_to_one')
for p,g in T.groupby('source'):
 with np.load(base.parent/'project/平衡放大/experiments'/p) as a:
  xy=1000*np.linalg.norm((a['eef_position']-a['target_position'])[:,:2],axis=1)
  T.loc[g.index,'steps']=len(xy)
  for lag in [0,2,5,10,15,20]:
   i=g.t.to_numpy()-lag
   T.loc[g.index,'lag'+str(lag)]=np.where(i>=0,xy[i],np.nan)
assert np.allclose(T.xy,T.lag0)
T.to_csv('events.csv',index=False)
D=D.merge(T[keys+['steps']].drop_duplicates(),on=keys,validate='one_to_one')
assert len(D)==380
rng=np.random.default_rng(2026)
def compare(h,match,y,features,tag):
 pairs=h[h[y]==1].merge(h[h[y]==0],on=match,suffixes=('_win','_loss'))
 pairs.to_csv(tag+'.csv',index=False)
 result=[]
 for f in features:
  dif=pairs[f+'_loss']-pairs[f+'_win']
  v=pd.DataFrame(dict(seed=pairs.seed,delta=dif,win=(dif>0).astype(float)+.5*(dif==0))).dropna()
  u=v.groupby('seed').mean()
  if len(u)==0:continue
  z=u.to_numpy()[rng.integers(len(u),size=(10000,len(u)))].mean(1)
  result.append([tag,f,len(v),len(u),u.delta.mean(),*np.percentile(z[:,0],[2.5,97.5]),u.win.mean(),*np.percentile(z[:,1],[2.5,97.5])])
 return result
out=[]
for s in ['clean0.09','shake0.09','clean0.03']:
 t=T[T.scene==s];d=D[D.scene==s].copy()
 print(s,t.raised.sum(),d.ever.sum(),len(t),t.t.min())
 out+=compare(t,['seed','attempt'],'raised',['lag20','lag15','lag10','lag5','lag2','lag0','v','over'],s+'_lift')
 for i in [1,2,3]:
  q=t[t.attempt<=i].groupby('mode seed'.split()).xy.min().rename('min'+str(i))
  d=d.join(q,on=['mode','seed'])
 out+=compare(d,['seed'],'success',['over','rmse','min1','min2','min3'],s+'_task')
 for deadline in [200,250,300,350,400]:
  d[str(deadline)]=(d.success==1)&(d.steps<=deadline)
 print(d.groupby('mode')[[str(i) for i in range(200,401,50)]].sum())
 d.to_csv(s+'_deadlines.csv',index=False)
R=pd.DataFrame(out,columns='test feature pairs seeds gain lower upper fraction low high'.split())
R.to_csv('comparison.csv',index=False);print(R.iloc[:26].round(3).to_string(index=False))
checks=[]
for s in ['clean0.09','shake0.09']:
 p=pd.read_csv(s+'_lift.csv')
 for label,w in [('within5',(p.t_win-p.t_loss).abs()<=5),('BA_IIR2',p.mode_win.isin(['BA-FF','IIR2-FF'])&p.mode_loss.isin(['BA-FF','IIR2-FF'])),('all',p.seed.notna())]:
  q=p[w];u=pd.DataFrame({f:(q[f+'_win']<q[f+'_loss']).astype(float) for f in ['lag10','lag5','lag2','lag0']}).groupby(q.seed).mean()
  checks.append([s,label,len(q),len(u),*u.mean()])
  if label=='all':
   b=u.lag0-u.lag10
   print(s,b.mean(),np.percentile(rng.choice(b,size=(10000,len(b))).mean(1),[2.5,97.5]))
Z=pd.DataFrame(checks,columns='scene subset pairs seeds ms500 ms250 ms100 ms0'.split());print(Z);Z.to_csv('checks.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc',size=14)
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
ax.axhline(50,ls=':',color='gray')
for s,col,lab in [('clean0.09','#087a78','干净高速'),('shake0.09','#cd5a24','微震高速')]:
 v=R[R.test==s+'_lift'].iloc[:6];x=np.array([-1000,-750,-500,-250,-100,0])
 ax.plot(x,v.fraction*100,'o-',label=lab,color=col,lw=2)
 ax.fill_between(x,v.low.to_numpy()*100,v.high.to_numpy()*100,color=col,alpha=.12)
ax.set(ylim=(25,100),xticks=x)
ax.set_xlabel('相对闭合指令的时间（毫秒）',fontproperties=font)
ax.set_title('同一初态、第同一次尝试中，抬起方水平误差更小的比例（%）'.replace('第同一次','相同序号的'),fontproperties=font)
ax.spines[['top','right']].set_visible(False);ax.legend(prop=font,frameon=False)
fig.savefig('timing.png',dpi=180)
