from plant import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
def font(size):return FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc',size=size)
ink='#163650';gray='#4e6778';teal='#007871';warm='#bb4e27';violet='#7657ab'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c9d5dc','xtick.color':gray,'ytick.color':gray,'font.size':11})
fig,ax=plt.subplots(1,3,figsize=(15,5.45))
fig.subplots_adjust(left=.047,right=.977,top=.68,bottom=.21,wspace=.22)
def note(x,y,s,n,c=ink):fig.text(x,y,s,color=c,fontproperties=font(n))
note(.033,.89,'平衡放大在什么条件下更有用？',22)
note(.033,.81,'离线闭环估计   /   纵轴为对照模型比 BA 多出的全程跟踪误差（毫米）。正值表示 BA 更准，负值表示对照更准。',14,gray)
for a in ax:
 a.axhline(0,color='#6f8796',lw=1)
 a.grid(axis='y',color='#e3eaee',lw=.8)
 a.tick_params(length=0,pad=7)
 a.set_axisbelow(True)
 a.margins(x=.09)
def plot(a,u,x,lab,c,sty='o-',labels=False):
 a.plot(x,u,sty,color=c,lw=2.3,label=lab,ms=6)
 if labels:
  for i,v in enumerate(u):a.annotate(f'{v:+.2f}',(x[i],v),xytext=(0,9 if v>=0 else -16),textcoords='offset points',ha='center',color=c)
def title(a,s,x,lim):
 a.set_title(s,loc='left',color=ink,fontproperties=font(15),pad=12);a.set_xlabel(x,fontproperties=font(12),color=gray,labelpad=7);a.set_ylim(*lim)
d=pd.read_csv(out/'paired.csv');d=d[d.metric=='rmse']
w=d.query("experiment=='frequency' and regime=='Q2_Float64_Clean' and variant=='primary'").sort_values('interval',ascending=False)
for m,l,c in [('IIR2_scaled','同增益 IIR2',teal),('FNA','强前馈 FNA',warm)]:
 plot(ax[0],w[w.reference==m].advantage.values,np.arange(4),l,c,labels=m=='IIR2_scaled')
ax[0].set_xticks(range(4),['4','2','1','0.5'])
title(ax[0],'01   干净画面，浮点读出','反转间隔（秒）',(-2.9,3))
w=d.query("experiment=='updates' and type=='FF' and reference=='IIR2_scaled'").sort_values('hz')
for r,l,c in [(regimes[0],'干净浮点',teal),(regimes[3],'微震脉冲',violet)]:
 plot(ax[1],w[w.regime==r].advantage.values,np.arange(4),l,c,labels=r==regimes[3])
ax[1].set_xticks(range(4),['2','5','10','20'])
title(ax[1],'02   对照为同增益 IIR2','速度前馈更新频率（Hz）',(-.45,1.14))
w=d.query("experiment=='fine_budget' and objective=='rmse' and regime=='Q3_Float64_Shake' and budget<=30").sort_values('budget')
for m,l,c,t in [('IIR2_scaled','同增益 IIR2',teal,'o-'),('FNA','强前馈 FNA',warm,'o-'),('EMA','EMA',violet,'s--')]:
 z=w[w.reference==m]
 plot(ax[2],z.advantage.values,z.budget.values,l,c,t)
ax[2].set_xticks([12,15,20,25,30])
title(ax[2],'03   微震画面，浮点读出','抖动预算（$m/s^3$）',(-2.25,3.45))
for a in ax:a.legend(prop=font(10.4),frameon=False,loc='upper left' if a!=ax[2] else 'upper right',handlelength=1.3,handletextpad=.5)
note(.033,.036,'第一图用合成往返轨迹。第二、三图回放原视觉数据。第三图分别调整各模型的控制增益，选参时保留 5% 余量。结果未经新一轮 Panda 物理仿真。',12,gray)
fig.savefig(out/'sweeps.png',dpi=185)
