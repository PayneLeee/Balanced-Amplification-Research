from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
base=Path(__file__).resolve().parent
ft=fm.FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc')
ink='#142f45';muted='#506979';blue='#156d78';red='#bc512b'
def label(x,y,s,size=13,c=ink,**kw):
 fig.text(x,y,s,fontproperties=ft,fontsize=size,color=c,**kw)
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#becad2','xtick.color':muted,'ytick.color':muted})
fig=plt.figure(figsize=(13.5,6.45),dpi=145)
label(.042,.915,'过冲更小，为什么没抓得更好？',24,weight='bold')
label(.042,.851,'高速汤罐抓取仿真   /   目标速度 0.09 m/s   /   每帧 50 毫秒',13,muted)
label(.042,.75,'01   动作延迟增大，过冲和完成数同时下降',16,blue)
label(.536,.75,'02   抬起的那次尝试，何时对得更准？',16,blue)
D=pd.read_csv(base/'episodes.csv')
D=D[(D.speed==.09)&(D.protocol!='prefetch')].groupby('protocol').agg({'over':'mean','success':'sum','raised':'sum'})
for i,(name,h) in enumerate([('模拟交付延迟',''),('反转过冲',''),('持续抬起',''),('完成放置','')]):
 label(.045+i*.118,.626,name,13,muted)
for i,row in enumerate(D.itertuples()):
 y=.52-i*.127
 for xx,s in enumerate([str(100*i)+' ms',f'{row.over:.2f} mm',f'{row.raised}/45',f'{row.success}/45']):
  fig.text(.045+xx*.118,y,s,fontsize=15,color=ink if xx in [0,2] else (blue if xx==1 else red),weight='bold' if xx==3 else 'normal')
 fig.add_artist(plt.Line2D([.045,.484],[y-.035,y-.035],color='#dbe2e5',lw=1))
ax=fig.add_axes([.571,.235,.383,.39])
C=pd.read_csv(base/'retry.csv')
ax.axhline(50,color='#b6c1ca',ls='--',lw=1)
for name,cl,l,mark in [('clean0.09',blue,'干净前馈','o'),('shake0.09',red,'微震前馈','s'),('delay','#6e71a1','延迟组','^'),('prefetch','#778b4b','预取组','D')]:
 w=C[C.cohort==name].iloc[:6];x=[-1000,-750,-500,-250,-100,0]
 ax.plot(x,100*w['mean'],label=l,color=cl,lw=2,marker=mark,ms=5)
ax.set(ylim=[0,102],xticks=x,yticks=[0,25,50,75,100])
ax.set_xticklabels(['−1000','−750','−500','−250','−100','0'])
ax.legend(prop=ft,loc='lower left',ncol=4,frameon=False,columnspacing=1,handletextpad=.35,handlelength=1.35)
label(.538,.657,'与前次失败相比，水平误差更小的比例（%）',12,muted)
label(.633,.15,'距闭合指令的时间（毫秒，0 为指令时刻）',12,muted)
label(.042,.108,'左图每组为 15 个初态 × 3 种检测器，过冲取首次反转后半秒。',11,muted)
label(.042,.053,'右图仅比较有过失败后又抬起的回合，同初态先平均。比例反映两次尝试的差异，不能当作任务成功率。',11,muted)
fig.savefig(base/'evidence.png',dpi=190)
fig=plt.figure(figsize=(13,5.9),dpi=145)
label(.05,.91,'目标刚掉头时估得更准，夹爪闭合时还占优吗？',23,weight='bold')
label(.05,.826,'同一批干净高速视觉输入，分别用 BA 和 IIR2 读出目标每帧位移。下图显示两者估计误差之差。',13,muted)
a=pd.read_csv(base/'replay.csv')
h=a[a.rel<11].groupby(['seed','model','rel']).error.mean().unstack('model')
x=np.arange(0,501,50)
delta=(h.IIR2-h.BA).unstack().mean()
ax=fig.add_axes([.08,.245,.855,.475])
ax.axhline(0,color=ink,lw=.85)
ax.axvspan(525,1280,color='#eaf0f5')
ax.bar(x,delta,width=32,color=[blue if i>0 else red for i in delta])
ax.set(xlim=(-40,1300),ylim=(-.35,1.56),yticks=[0,.5,1,1.5],xticks=[0,100,200,300,400,500,700,900,1100,1250])
ax.tick_params(labelsize=11)
label(.05,.748,'BA 每帧少估错多少毫米（正值表示 BA 更准）',12,blue)
b=a[(a.until==0)&(a.model=='BA')].copy();assert len(b)==40
for n,(src,color) in enumerate([('BA-FF',blue),('IIR2-FF',red)]):
 w=b[b.source==src];z=(w.rel*50).value_counts().sort_index()
 y=1.09-.58*n
 for t,k in z.items():
  ax.scatter([t]*k,y-.067*np.arange(k),s=24,color=color,edgecolors='none')
 ax.text(570,y+.14,'%s    闭合中位时间 %g ms'%(src,w.rel.median()*50),fontproperties=ft,fontsize=13,color=color)
ax.text(555,-.24,'每个点代表一个回合的首次闭合指令',fontproperties=ft,fontsize=11,color=muted)
label(.37,.135,'距首次反转的时间（毫秒）',13,ink)
label(.05,.043,'左侧只画所有回合都尚未闭合的前 500 毫秒。右侧仅标记闭合时间，未将缺失的估计误差设为零。20 个初态，每个初态两条轨迹。',11,muted)
fig.savefig(base/'timing_gap.png',dpi=190)
