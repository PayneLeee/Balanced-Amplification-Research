import pandas as pd,numpy as np
from plot import *
from matplotlib.ticker import MaxNLocator
x=pd.read_csv('physical.csv').query('study in ["consistent","extend"]')
v=x.pivot(index='seed',columns='model',values='rmse')
a=v.drop(columns='BA').sub(v.BA,axis=0)
assert (a.min(1)>0).all() and len(a)==28
a['flag']=(~x.groupby('seed').intact.all())
a.to_csv('wins28.csv')
fig,axs=plt.subplots(1,2,figsize=(12.6,4.8),gridspec_kw={'width_ratios':[1.28,1]})
fig.subplots_adjust(left=.062,right=.973,top=.70,bottom=.25,wspace=.24)
def msg(x,y,t,sz,c=ink):fig.text(x,y,t,fontproperties=font(sz),color=c)
msg(.027,.89,'每秒反转、20 Hz 速度更新、jerk 上限 25   |   BA 在 28 个初态上均排第一',19)
msg(.027,.805,'每个点代表一个初态。纵轴为对手减 BA 的全程水平误差（mm）。右图放大与最接近的对手 EMA 的差距。',12,gray)
ii=np.arange(len(a))
for ax,ms in zip(axs,[['FNA','SNA','IIR2_scaled'],['EMA']]):
    ax.axvline(9.5,ls='--',lw=1,c='#9caebc');ax.axhline(0,color=gray,lw=1)
    ax.grid(axis='y',c='#e0e7e9')
    for m in ms:
        color={'EMA':teal,'FNA':'#b5542a','SNA':'#7256a3','IIR2_scaled':'#216b94'}[m]
        shifts={'EMA':0,'FNA':-.22,'SNA':0,'IIR2_scaled':.22}
        ax.scatter(ii+shifts[m],a[m],s=24,marker={'FNA':'s','EMA':'o','SNA':'^','IIR2_scaled':'o'}[m],color=color,edgecolor='white',linewidth=.35,zorder=4,label=short(m))
    for j in ii[a.flag]:ax.axvspan(j-.46,j+.46,color='#f8e3ce',lw=0,zorder=0)
    ax.set_xlim(-.7,27.7)
    ax.set_xticks([4.5,18.5],['补测复核 10 个初态','追加验证 18 个初态'],fontproperties=font(11))
    ax.tick_params(axis='both',length=0,pad=8,colors=gray)
    ax.spines[['top','right','bottom','left']].set_visible(False)
    ax.set_ylim(-.01 if len(ms)==1 else -.06, .32 if len(ms)==1 else 2.04)
    ax.legend(loc='upper center',ncol=3,frameon=False,fontsize=10,handletextpad=.2,columnspacing=.7)
msg(.04,.075,'浅橙列标出四个初态，五种模型都出现位置更新拒绝率超过 5% 的情况。剔除这些初态后，BA 仍在 24/24 个初态上同时胜出。',11,gray)
fig.savefig('wins28.png',dpi=175)
fig.savefig('wins28_small.png',dpi=86)
