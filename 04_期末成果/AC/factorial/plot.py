from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.patches import Rectangle
def font(pt):
    return FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc',size=pt)
ink='#102e41';gray='#506675';teal='#047067';rust='#984127'
def short(m):return 'IIR2' if m=='IIR2_scaled' else m
def note(x,y,s,pt=12,c=ink):
    fig.text(x,y,s,fontproperties=font(pt),color=c)
def draw():
    global fig
    t=pd.read_csv('screen_summary.csv')
    if Path('reserve_summary.csv').exists():
        t['supplement']=False
        correction=pd.read_csv('reserve_summary.csv').assign(supplement=True)
        t=pd.concat([t[t.legal],correction],ignore_index=True)
        assert len(t)==27
    else:t['supplement']=False
    c=pd.read_csv('confirm_summary.csv')
    d=pd.read_csv('confirm_diff.csv')
    s=pd.read_csv('sensitivity_diff.csv')
    fig=plt.figure(figsize=(14.2,8.35))
    note(.04,.935,'三因素交叉实验  |  BA 能领先最强对手多少？',22)
    note(.04,.887,'上图为筛选结果，每格 4 对初态。数字是最佳对手的平均跟踪误差减去 BA 的平均误差（mm）。',13,gray)
    cmap=LinearSegmentedColormap.from_list('delta',[rust,'#fbebdf','#f6f7f6','#d0eee9',teal])
    scale=TwoSlopeNorm(0,-.6,.6)
    for j,cap in enumerate([15,20,25]):
        ax=fig.add_axes([.092+.309*j,.552,.262,.252])
        table=t[t.cap==cap].set_index(['period','hz'])
        ax.set_title('jerk 上限 '+str(cap)+r'  $\mathrm{m/s^3}$',fontproperties=font(14),color=ink,pad=10)
        ax.set_xlim(0,3);ax.set_ylim(0,3)
        ax.set_xticks([.5,1.5,2.5],['5 Hz','10 Hz','20 Hz'])
        ax.set_yticks([.5,1.5,2.5],['2 s','1 s','0.5 s'] if not j else [])
        ax.tick_params(length=0,labelsize=11,colors=gray)
        for sp in ax.spines.values():sp.set_visible(False)
        if j==0:ax.set_ylabel('反转间隔',fontproperties=font(12),color=gray)
        for y,p in enumerate([2,1,.5]):
            for x,h in enumerate([5,10,20]):
                r=table.loc[(p,h)];color=cmap(scale(r.edge)) if r.eligible else '#e5e8eb'
                ax.add_patch(Rectangle((x,y),1,1,facecolor=color,edgecolor='white',linewidth=2))
                if ((c.period==p)&(c.hz==h)&(c.cap==cap)).any():
                    ax.add_patch(Rectangle((x+.04,y+.04),.92,.92,facecolor='none',edgecolor=ink,linewidth=1.7))
                fg='white' if r.eligible and np.dot(color[:3],[.3,.6,.1])<.53 else ink
                ax.text(x+.5,y+.61,f'{r.edge:+.2f}',size=13,weight='bold',ha='center',va='center',color=fg)
                ax.text(x+.5,y+.28,short(r.best)+(' *' if r.supplement else ''),size=10,ha='center',va='center',color=fg)
    note(.04,.479,'绿色为 BA 更准，棕色为对手更准。格内标明最强对手。* 为降增益补测，灰格为超限或失跟。描边为主复验。',12,gray)
    note(.04,.416,'独立复验  |  对每个对手的平均优势及配对 95% 区间（mm）',16)
    lim=max(.4,np.max(np.abs(pd.concat([d,s])[['lo','hi']].values)))*1.13
    for i,r in enumerate(c.itertuples()):
        ax=fig.add_axes([.104+.472*i,.103,.372,.234]);ax.axvline(0,c=gray,linewidth=1)
        ax.set_title(f'{r.period:g} s   /   {r.hz} Hz   /   jerk {r.cap}       同时胜出 {r.joint_wins}/10',fontproperties=font(13),color=ink,pad=9)
        for a,y,col,mrk in [(d,.11,teal,'o'),(s,-.11,'#8f609f','s')]:
            b=a[(a.period==r.period)&(a.hz==r.hz)&(a.cap==r.cap)].set_index('model').loc[['FNA','IIR2_scaled','SNA','EMA']]
            ax.errorbar(b.edge,np.arange(4)+y,xerr=[b.edge-b.lo,b.hi-b.edge],fmt=mrk,color=col,capsize=3,lw=1.8,ms=5)
        ax.set_yticks(range(4),['FNA','IIR2','SNA','EMA'])
        ax.set_ylim(-.5,3.5);ax.set_xlim(-lim,lim)
        ax.tick_params(colors=gray,length=0,pad=5)
        for sp in ax.spines.values():sp.set_visible(False)
        ax.grid(axis='x',alpha=.25)
    note(.105,.025,'●  主选参',12,teal);note(.23,.025,'■  排除开发组误定位后重新选参',12,'#8f609f')
    note(.55,.025,'复验为 10 对初态，同时胜出要求同一初态赢过全部四个对手。',11,gray)
    fig.savefig('joint.png',dpi=170);fig.savefig('preview.png',dpi=80)
if __name__=='__main__':draw()
