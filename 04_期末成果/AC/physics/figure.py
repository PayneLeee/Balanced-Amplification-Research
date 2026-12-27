import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
def font(size):
    p=Path('/System/Library/Fonts/Supplemental/Songti.ttc')
    return FontProperties(fname=p,size=size) if p.exists() else FontProperties(family='Noto Sans CJK SC',size=size)
ink='#163650';gray='#4e6778';teal='#007871';warm='#b84923';violet='#7657ab'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ced9df','xtick.color':gray,'ytick.color':gray,'font.size':11,'axes.unicode_minus':False})
def figure():
    p=pd.read_csv('contrasts.csv').query('field=="rmse" and subset=="all" and both_feasible==True').copy()
    m=pd.read_csv('means.csv')
    p=p[~((p.study=='J')&(p.level.isin(m[m.study=='G'].level)))]
    fig,axs=plt.subplots(1,3,figsize=(15.4,5.6))
    fig.subplots_adjust(left=.053,right=.98,top=.70,bottom=.24,wspace=.26)
    def title(x,y,s,c=ink,size=13):
        fig.text(x,y,s,color=c,fontproperties=font(size))
    title(.025,.89,'BA 在什么条件下能降低机械臂跟踪误差？',size=23)
    title(.026,.823,'对照模型的全程 RMSE 减去 BA 的全程 RMSE（mm）   /   正值表示 BA 更准，误差线为配对 95% 区间',gray,13)
    def series(ax,study,q,model,levels,color,ofs=0,marker='o'):
        a=p[(p.study.isin(study)) & (p.q==q)&(p.control==model)].set_index('level')
        assert a.index.is_unique
        a=a.reindex(levels)
        ax.errorbar(np.arange(len(levels))+ofs,a['mean'],yerr=[a['mean']-a.lo,a.hi-a['mean']],color=color,marker=marker,lw=1.9,ms=6,capsize=3,elinewidth=1.1)
    for ax,xs,sub,xlabel in zip(axs,[[3,2,1,.5],[2,5,10,20],[12,15,20,25,30]],['A   目标反转间隔  ·  干净浮点','B   速度前馈更新  ·  对比 IIR2','C   末端平滑度预算  ·  微震浮点'],['相邻反转的时间间隔（秒）','更新频率（Hz）','jerk 上限（m/s³）']):
        ax.set_title(sub,loc='left',fontproperties=font(15),color=ink,pad=14)
        ax.grid(axis='y',color='#e5ebef',zorder=0)
        ax.axhline(0,color='#556d7b',lw=1)
        ax.set_xticks(range(len(xs)),xs);ax.tick_params(length=0,pad=6)
        ax.set_xlim(-.36,len(xs)-.64)
        ax.set_xlabel(xlabel,color=gray,fontproperties=font(12),labelpad=7)
    for j,(model,color,mark) in enumerate([('IIR2_scaled',teal,'o'),('FNA',warm,'s')]):
        series(axs[0],['F'],'Q2',model,[3,2,1,.5],color,(j-.5)*.07,mark)
    for j,(q,color,mark) in enumerate([('Q2',teal,'o'),('Q4',violet,'s')]):
        series(axs[1],['C'],q,'IIR2_scaled',[2,5,10,20],color,(j-.5)*.07,mark)
    for j,(model,color,mark) in enumerate([('IIR2_scaled',teal,'o'),('FNA',warm,'s'),('EMA',violet,'^')]):
        series(axs[2],['J','G'],'Q3',model,[12,15,20,25,30],color,(j-1)*.09,mark)
    title(.053,.084,'●  IIR2',teal);title(.128,.084,'■  FNA',warm)
    title(.384,.084,'●  干净浮点',teal);title(.485,.084,'■  微震脉冲',violet)
    title(.711,.084,'●  IIR2',teal);title(.788,.084,'■  FNA',warm);title(.869,.084,'▲  EMA',violet)
    title(.053,.02,'4 秒档另列为视觉失跟压力测试。每点 10 组配对初态。图 C 仅列满足预算的比较，原参数超限的档位统一降低 10% 增益后复测。',gray,11)
    fig.savefig('physics.png',dpi=180)
    fig.savefig('preview.png',dpi=82)
if __name__=='__main__':figure()
