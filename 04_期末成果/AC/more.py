import pandas as pd,numpy as np
D=pd.read_csv('A.csv');T=pd.read_csv('attempts.csv');C=pd.read_csv('C.csv');keys=['scene','mode','seed']
for r in (20,25,30,35):
 D['hit'+str(r)]=D.set_index(keys).index.isin(T[(T.t<200)&(T.xy<=r)].set_index(keys).index)
H=D[D.scene=='clean0.09']
D.to_csv('episodes.csv',index=False)
rng=np.random.default_rng(42);idx=rng.integers(0,20,(5000,20))
out=[]
for s,h in D.groupby('scene'):
 for r in [20,25,30,35]:
  v=h.groupby(['seed','hit'+str(r)]).success.agg(['sum','size','mean']).unstack().reindex(columns=pd.MultiIndex.from_product([['sum','size','mean'],[False,True]]))
  delta=v['mean'][True]-v['mean'][False]
  counts=v.fillna(0).to_numpy()[:,:4]
  def diff(x):
   a,b,c,d=x.T
   return b/d-a/c
  with np.errstate(invalid='ignore'):
   y=diff(counts[idx].sum(1));ci=np.nanpercentile(y,[2.5,97.5]) if np.isfinite(y).any() else [np.nan]*2
   out.append([s,r,*counts.sum(0),diff(counts.sum(0)),*ci,delta.count(),delta.mean()])
P=pd.DataFrame(out,columns='scene radius success_out success_in n_out n_in difference lo hi matched_seeds within_seed_diff'.split());P.to_csv('association.csv',index=False);print(P.round(3).to_string(index=False))
R=[]
for s,h in C.groupby('scene'):
 def arr(m):return h[h['mode']==m].sort_values('seed').iloc[:,3:].to_numpy()
 for m in ['IIR2_scaled','IIR2','FNA']:
  d=arr('BA')-arr(m);assert d.shape==(20,50)
  lo,hi=np.percentile(d[idx].mean(1),[2.5,97.5],axis=0)
  for i in range(50):R.append([s,m,i+1,d.mean(0)[i],lo[i],hi[i]])
B=pd.DataFrame(R,columns='scene ref radius diff_pp lo hi'.split());B.to_csv('C_diff.csv',index=False)
print(B[(B.ref=='IIR2_scaled')&B.radius.isin([10,20,25,40])].round(2).to_string(index=False))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc',size=14)
fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
for a in ax:
 a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
for i,(lab,col) in enumerate([('未进入','#a4b3c4'),('进入','#087a78')]):
 u=P[P.radius==20];z='in' if i else 'out';n=u['n_'+z];v=u['success_'+z]
 bars=ax[0].bar(np.arange(3)+.36*(i-.5),100*v/n,.36,label=lab,color=col)
 ax[0].bar_label(bars,labels=[f'{int(a)}/{int(b)}' for a,b in zip(v,n)],padding=3)
ax[0].set(ylim=(0,115));ax[0].set_xticks(range(3),['干净低速','干净高速','微震高速'],fontproperties=font)
ax[0].set_title('A   前10秒闭合时进入20毫米内与否，分组看任务成功率（%）',fontproperties=font)
ax[0].legend(prop=font,frameon=False,loc='upper right')
for (s,u),col,lab in zip(B[B.ref=='IIR2_scaled'].groupby('scene'),['#057971','#ca6129','#375da5','#7d5497','#8a9325'],['干净脉冲','干净量化','干净浮点','微震浮点','微震脉冲']):
 ax[1].plot(u.radius,u.diff_pp,color=col,label=lab,lw=2)
ax[1].axhline(0,lw=.8,color='gray');ax[1].set_xlabel('跟踪容差（毫米）',fontproperties=font)
ax[1].set_title('C   反转后达标帧占比差，BA 减同增益二阶（百分点）',fontproperties=font)
ax[1].legend(prop=FontProperties(fname=font.get_file(),size=10),frameon=False)
fig.savefig('AC.png',dpi=180)
