from pathlib import Path
import numpy as np,pandas as pd,json
base=Path(__file__).resolve().parent
run=base.parents[1]/'project/平衡放大/experiments/neuromorphic_spiking_servo_v2/runs'
rows=[]
for p in sorted(run.glob('T_*/trajectory.npz')):
 j=json.loads(p.with_name('result.json').read_text());s=j['spec']
 with np.load(p) as a:
  xy=1000*np.linalg.norm(a['eef'][:,:2]-(a['target'][:,:2]+[-.1,0]),axis=1);rev=np.flatnonzero(a['reversal'])
  r=rev[(rev>=35)&(rev<=199)]
  mask=np.arange(len(xy))>=30
  windows=r[:,None]+np.arange(1,11)
  assert np.unique(windows).size==windows.size
  mask[windows]=False
  # Both windows computed with pooled frame RMSE within each episode
  def rms(v):return np.sqrt(np.mean(v**2))
  assert np.isclose(np.sqrt((xy[windows]**2).mean(1)).mean(),j['metrics']['post_rev_rmse_mm'])
  rows.append([s['condition'],s['model'],s['init'],len(xy),*list(rev)[:1],len(r),rms(xy[windows]),rms(xy[mask]),np.mean(xy[windows]),np.mean(xy[mask])])
d=pd.DataFrame(rows,columns='condition model seed frames first_rev count after other mean_after mean_other'.split())
print(d.groupby(['frames','first_rev','count']).size().head())
print(d.groupby(['condition','model'])[['after','other']].mean().round(2).to_string())
assert len(d)==640 and d['count'].eq(6).all()
d.to_csv(base/'episodes.csv',index=False)
rng=np.random.default_rng(20261216);res=[]
for scene,h in d.groupby('condition'):
 for name in ['IIR2_scaled','FNA','EMA','SNA','IIR2']:
  def values(model):return h[h.model==model].set_index('seed').sort_index()[['after','other','mean_after','mean_other']]
  b=values('BA');c=values(name)
  assert b.index.equals(c.index) and len(b)==20
  z=b-c;z['interaction']=z.after-z.other
  arr=z.to_numpy()
  lo,hi=np.percentile(arr[rng.integers(20,size=(10000,20))].mean(1),[2.5,97.5],axis=0)
  for i,k in enumerate(z):
   res.append([scene,name,k,b.mean().get(k,np.nan),c.mean().get(k,np.nan),z[k].mean(),lo[i],hi[i],sum(z[k]<0)])
summary=pd.DataFrame(res,columns='condition reference window BA ref difference low high lower_count'.split())
summary.to_csv(base/'summary.csv',index=False)
print(summary[summary.reference.eq('IIR2_scaled')&summary.window.isin(['after','other','interaction'])].round(3).to_string(index=False))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
def font(size):return FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc',size=size)
fig,ax=plt.subplots(figsize=(9.2,4.3))
fig.subplots_adjust(left=.18,right=.965,top=.72,bottom=.19)
def title(x,y,s,size,col):fig.text(x,y,s,fontproperties=font(size),color=col)
title(.04,.88,'BA 的跟踪优势集中在目标掉头后的半秒',19,'#172f44')
title(.04,.77,'与同增益二阶低通相比，BA 减少的水平跟踪误差（RMSE，毫米）',13,'#475c6c')
for f,label,color,offset in [('after','反转后 0.5 秒','#057671',.12),('other','其余时段','#b45a24',-.12)]:
 s=summary[summary.reference.eq('IIR2_scaled')&summary.window.eq(f)]
 y=np.arange(5)[::-1]+offset
 ax.errorbar(-s.difference,y,xerr=[s.high-s.difference,s.difference-s.low],fmt='o',color=color,label=label,capsize=3,lw=2)
 for val,yy in zip(-s.difference,y): ax.text(val+.16,yy,f'{val:+.2f}',color=color,va='center',fontsize=10)
ax.set_yticks(range(4,-1,-1),['干净 · 脉冲','干净 · 4-bit','干净 · 浮点','微震 · 浮点','微震 · 脉冲'],fontproperties=font(12))
ax.tick_params(axis='y',length=0,pad=12);ax.set_xlim(-.4,2.65);ax.set_ylim(-.5,4.55)
ax.axvline(0,color='#b0c0c1',ls='--',lw=1,zorder=-1);ax.spines[:].set_visible(False)
ax.legend(loc='center',bbox_to_anchor=(.52,.52),prop=font(11),frameon=False)
title(.045,.038,'每组 20 个相同初态。误差线表示按初态配对重采样的 95% 区间。正值表示 BA 误差较小。',11,'#42586b')
fig.savefig(base/'windows.png',dpi=180)
