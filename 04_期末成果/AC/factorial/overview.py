from pathlib import Path
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.patches import Rectangle
from plot import font,short,ink,teal,gray,rust
sets=[('confirm',20),('confirm',25),('extra',15),('consistent',25)]
fig=plt.figure(figsize=(14,8.7))
def note(x,y,s,pt=12,c=ink):
    fig.text(x,y,s,fontproperties=font(pt),color=c)
note(.036,.934,'BA 在哪些条件下能同时赢过四个对手？',22)
note(.036,.884,'物理筛选   /   每格 4 对初态。数值是最佳对手的平均误差减去 BA 的平均误差（mm），正值表示 BA 更准。',13,gray)
grid=pd.read_csv('combined.csv')
palette=LinearSegmentedColormap.from_list('delta',[rust,'#f4d5c4','#fafafa','#c6e7e0',teal])
for i,cap in enumerate([15,20,25]):
    ax=fig.add_axes([.087+.31*i,.547,.268,.255])
    ax.set_title('jerk 上限 '+str(cap)+r'  $\mathrm{m/s^3}$',fontproperties=font(14),color=ink,pad=9)
    ax.set_xlim(0,3);ax.set_ylim(0,3)
    ax.set_xticks([.5,1.5,2.5],['5 Hz','10 Hz','20 Hz'])
    ax.set_yticks([.5,1.5,2.5],['2 s','1 s','0.5 s'] if not i else [])
    ax.tick_params(length=0,labelsize=11,colors=gray)
    for sp in ax.spines.values():sp.set_visible(False)
    if i==0:ax.set_ylabel('反转间隔',fontproperties=font(12),color=gray)
    for r in grid[grid.cap==cap].itertuples():
        y={2:0,1:1,.5:2}[r.period];x={5:0,10:1,20:2}[r.hz]
        color=palette(np.clip(.5+r.edge/.85,0,1))
        ax.add_patch(Rectangle((x,y),1,1,facecolor=color,edgecolor='white',linewidth=2))
        if (r.period,r.hz,r.cap) in [(2,5,20),(2,5,25),(1,5,15),(1,20,25)]:
            ax.add_patch(Rectangle((x+.04,y+.04),.92,.92,facecolor='none',edgecolor=ink,linewidth=1.7))
        fg='white' if np.dot(color[:3],[.3,.6,.1])<.55 else ink
        ax.text(x+.5,y+.62,f'{r.edge:+.2f}',size=13,weight='bold',ha='center',va='center',color=fg)
        ax.text(x+.5,y+.28,short(r.best)+(' *' if r.source=='reserve' else ''),size=10,ha='center',va='center',color=fg)
note(.036,.481,'每格标注最佳对手。* 表示初次超出预算后统一降低增益重测。深色边框为进入十初态复验的组合。',12,gray)
note(.036,.418,'十初态复验   /   BA 与各对手的配对差和 95% 区间（mm）',16)
for i,(group,cap) in enumerate(sets):
    r=pd.read_csv(group+'_summary.csv').query('cap==@cap').iloc[0]
    b=pd.read_csv(group+'_diff.csv').query('cap==@cap').set_index('model').loc[['SNA','IIR2_scaled','FNA','EMA']]
    ax=fig.add_axes([.080+.233*i,.135,.18,.194])
    ax.axvline(0,color='#566d7b',lw=1)
    ax.set_title(f'{r.period:g} s   /   {r.hz:g} Hz   /   上限 {cap}',fontproperties=font(12.5),color=ink,pad=10)
    for y,z in enumerate(b.itertuples()):
        col=teal if z.lo>0 else rust if z.hi<0 else gray
        ax.errorbar(z.edge,y,xerr=[[z.edge-z.lo],[z.hi-z.edge]],fmt='o',color=col,capsize=3,lw=1.7,ms=5)
    ax.set_ylim(-.6,3.6);ax.set_xlim(-.55,1.8)
    ax.set_yticks(range(4),['SNA','IIR2','FNA','EMA']);ax.set_xticks([-.5,0,.5,1,1.5])
    ax.tick_params(colors=gray,length=0,pad=4,labelsize=9)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.grid(axis='x',alpha=.22)
    note(.085+.233*i,.071,('主复验' if i<2 else '补测复核')+f'   同时胜出 {r.joint_wins}/10',12,teal if r.stable else ink)
note(.036,.016,'同时胜出要求同一初态下全程 RMSE 低于全部四个对手。每个组合单独检验，主复验与补测复核采用不同的初态组。',11,gray)
fig.savefig('overview.png',dpi=170)
fig.savefig('overview_small.png',dpi=85)
