import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd,numpy as np
from pathlib import Path
def ft(n):return FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc',size=n)
ink='#123448';g='#007367';o='#ae4725';blue='#4264a0';muted='#506677'
def label(x,y,s,n,c=ink,al='left'):
    fig.text(x,y,s,fontproperties=ft(n),color=c,ha=al)
def axes(x,y,w,h):
    a=fig.add_axes([x,y,w,h]);a.spines[:].set_visible(False)
    a.tick_params(labelsize=11,length=0,pad=5,colors=muted)
    a.grid(axis='y',lw=.7,color='#dce5e6');a.set_axisbelow(True)
    return a
def save(f):
    fig.savefig(f+'.png',dpi=170)
    fig.savefig('/tmp/ba_eng_'+f+'.png',dpi=72)
    plt.close(fig)
fig=plt.figure(figsize=(13,6.9))
label(.04,.91,'同样大小的扰动，平衡放大会放大哪一种？',23)
label(.04,.838,'在兴奋与抑制群体的方向活动上施加短暂扰动，随后撤去扰动。两条曲线从相同的初始幅度出发。',14,muted)
ax=axes(.076,.232,.52,.451)
label(.076,.728,'方向活动的合成幅度 / 初始幅度',14)
df=pd.read_csv('transient.csv')
for col,c in [('differential',g),('common',o)]:ax.plot(df.ms,df[col],lw=3,color=c)
ax.axhline(1,color=muted,lw=.9,ls='--')
ax.axvline(54,color=muted,lw=.8,ls=':')
ax.set_xlim(0,300);ax.set_ylim(0,2.65)
for v,c in [(2.272,g),(.352,o)]:ax.scatter(54,v,s=52,c=c,zorder=3)
ax.text(64,2.31,'2.27 ×',color=g,weight='bold',size=14);ax.text(64,.42,'0.35 ×',color=o,weight='bold',size=14)
ax.set_xlabel('扰动结束后的时间（ms）',fontproperties=ft(12),color=muted)
label(.64,.664,'兴奋上升，抑制下降',17,g)
label(.64,.602,'先放大，再衰减。约 54 ms 达到峰值。',13,muted)
label(.64,.484,'兴奋和抑制同向变化',17,o)
label(.64,.421,'活动从起点开始衰减。',13,muted)
label(.64,.307,'回路区分扰动的方向，无法判断',14)
label(.64,.253,'这个扰动来自目标还是噪声。',14)
label(.04,.065,'原 60 ms 时间常数，第一方向模线性化。曲线表示两个内部状态的欧氏范数，不能直接当作视觉信噪比或末端跟踪增益。',12,muted)
save('dynamics')
fig=plt.figure(figsize=(13,6.8))
label(.04,.903,'弱信号通过低精度读出前，普通滤波器也能从放大中获益',21)
label(.04,.828,'同一批方向证据缩放至原幅度的 25%。读出后恢复到原标度，比较稳定段位移估计误差，越小越好。',14,muted)
w=pd.read_csv('weak.csv')
for i,(mode,h,cap) in enumerate([('adc4','4 位对称量化',.46),('spike2','每通道两个神经元的脉冲计数',1.75)]):
    ax=axes(.073+i*.48,.262,.393,.415)
    label(.073+i*.48,.713,h,15)
    a=w[(w['mode']==mode)&(w.amplitude==.25)].pivot(index='model',columns='gain',values='rmse').loc[['BA','EMA','IIR2','FNA']]
    for j,color in enumerate(['#aebfcb',g]):
        x=np.arange(4)+.177*(2*j-1)
        ax.bar(x,a.iloc[:,j],width=.335,color=color)
        for X,Y in zip(x,a.iloc[:,j]):ax.text(X,Y+cap*.03,f'{Y:.3f}',ha='center',size=10,color=ink)
    ax.set_ylim(0,cap)
    ax.set_xticks(range(4),a.index,fontsize=13)
label(.29,.149,'■  单位增益',13,muted);label(.50,.149,'■  约 3.03 倍增益',13,g)
label(.04,.058,'单位为像素 / 帧。两图纵轴刻度不同。固定量程和读出资源，仅模拟方向信号幅度变小，未改变相机曝光。',12,muted)
save('readout')
if Path('M_means.csv').exists():
    x=pd.read_csv('T_means.csv').query('subset=="all"')
    y=pd.read_csv('M_means.csv').query('subset=="all"')
    labels=['BA','Linear','IIR2','EMA','Euro','AB','KF','ABpos','KFpos']
    display=['BA','四状态递推','IIR2','EMA','One Euro','α-β','Kalman','位置 α-β','位置 Kalman']
    fig=plt.figure(figsize=(13,8.1))
    label(.04,.912,'固定控制器与匹配平滑度，分别回答两个选型问题',22)
    label(.04,.85,'每秒反转的同一批 12 个初态。数字为组均值。深绿格表示同一列光流组中最小的跟踪误差。',14,muted)
    ax=fig.add_axes([.047,.185,.90,.616]);ax.axis('off');ax.set_xlim(-1.36,5.11);ax.set_ylim(-.15,10.9)
    for j,s in enumerate(['固定参数下 RMSE','实测 jerk','匹配后 RMSE','实测 jerk','前馈增益']):
        ax.text(j+.5,9.44,s,ha='center',va='center',fontproperties=ft(13),color=ink)
    ax.text(1,10.4,'固定 Kp = 1.4，Kv = 4.2',ha='center',va='center',fontproperties=ft(14),color=blue)
    ax.text(3.5,10.4,'固定 Kp = 1.4，标定 Kv',ha='center',va='center',fontproperties=ft(14),color=g)
    t=x[x.profile=='regular'].set_index('model').reindex(labels)
    z=y.set_index('model').reindex(labels)
    for i,m in enumerate(labels):
        h=8-i
        ax.text(-.07,h+.5,display[i],ha='right',va='center',fontproperties=ft(14),color=ink)
        for j,number in enumerate([t.rmse[m],t.jerk[m],z.rmse[m],z.jerk[m],z.kv[m]]):
            ok=j<2 or bool(z.match_ok[m])
            win=(j==0 and abs(number-t.rmse.iloc[:7].min())<1e-8 or j==2 and ok and abs(number-z.iloc[:7].query("match_ok==True").rmse.min())<1e-8) and i<7
            fill=g if win else ('#f1e6de' if not ok else '#f3efe7' if i>6 else '#e6eff4' if j<2 else '#e3f0ec')
            ax.add_patch(plt.Rectangle((j+.02,h+.037),.96,.92,facecolor=fill))
            ax.text(j+.5,h+.5,f'{number:.3f}' if np.isfinite(number) else '—',fontsize=13,color='white' if win else ink,ha='center',va='center')
    label(.045,.113,'RMSE 单位为 mm，越小越准。jerk 单位为 m/s³，匹配目标为 21.5 ± 2%。末两行采用位置观测，输入不同，单列。',12,muted)
    label(.045,.055,'完整 BA 与简化递推在同一时间常数下比较。右侧用开发轨迹插值选取速度前馈增益，评价时参数保持不变。',12,muted)
    save('physical')
