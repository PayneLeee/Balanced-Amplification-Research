from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ft=lambda n:FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc',size=n)
ink='#122d40';slate='#486478';green='#006e64';clay='#a84420';blue='#395a95'
colors=dict(BA=green,IIR2=clay,FNA=blue,EMA='#81548a',SNA='#738240')
def txt(x,y,s,n,col=ink,align='left'):
    fig.text(x,y,s,fontproperties=ft(n),color=col,ha=align)
def save(s):
    fig.savefig(s+'.png',dpi=170)
    fig.savefig('/tmp/ba_supp_'+s+'.png',dpi=76)
    plt.close(fig)
def clean(ax):
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#dfe6e7',lw=.7);ax.set_axisbelow(True)
    ax.tick_params(labelsize=11,colors=slate,length=0,pad=7)
if __name__=='__main__':
    fig=plt.figure(figsize=(12.6,6.6))
    txt(.046,.895,'调节滤波参数后，BA 和二阶低通可以达到相近的响应速度',22)
    txt(.046,.819,'点越靠左下越好。实心大点为开发集选定的工作点，小点为各模型在评价集上的非支配参数。',14,slate)
    front=pd.read_csv('A_front.csv');sel=pd.read_csv('A_summary.csv')
    for i,(read,title) in enumerate([('float','浮点读出'),('spike','有限脉冲读出')]):
        ax=fig.add_axes([.08+i*.483,.255,.38,.409]);clean(ax)
        txt(.075+i*.483,.706,title+'   /   确认延迟（ms）',15)
        for m,c in colors.items():
            d=front[(front.read==read)&(front.model==m)&front.damping.isin([0,.85])].sort_values(['err','lag'])
            q=d[d.lag<d.lag.cummin().shift(fill_value=np.inf)]
            q.to_csv('front_'+read+'_'+m+'.csv',index=False)
            ax.plot(q.err,q.lag,color=c,marker='o',ms=3,lw=1.3,alpha=.78)
            t=sel[(sel.read==read)&(sel.choice==m)&(sel.factor==1.05)].iloc[0]
            ax.scatter([t.err],[t.lag],color=c,s=90,zorder=4,edgecolor='white',lw=.8)
        ax.axvline(t.budget,color=slate,ls='--',lw=1)
        ax.set_xlim((.143,.228) if i==0 else (.209,.338));ax.set_ylim(45,315)
        ax.set_xlabel('稳定段位移 RMSE（像素 / 帧）',fontproperties=ft(12),color=slate,labelpad=6)
    for i,(m,c) in enumerate(colors.items()):txt(.45+i*.10,.772,'● '+m,13,c)
    txt(.046,.093,'虚线为各读出方式的主误差上限。每个模型扫描 13 组时间参数，IIR2 阻尼固定为 0.85。仅展示低误差区域。',12,slate)
    txt(.046,.039,'12 个评价初态，每个初态含 2 档速度和 4 种视觉条件。两种读出的误差上限不同，延迟仅在同一面板内比较。',12,slate)
    save('A')
