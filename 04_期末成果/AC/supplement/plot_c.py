import charts as x
from charts import *
def plot():
    x.fig=fig=plt.figure(figsize=(12.9,7.1))
    d=pd.read_csv('C_test.csv').query('subset=="all"')
    txt(.04,.903,'新轨迹上的实际差距，能否从反转时段占比预测？',23)
    txt(.04,.827,'对照减 BA 的全程均方误差（mm²）。正值代表 BA 更准。圆点是实测值，短横线是预测，竖线为配对 95% 区间。',13,slate)
    order=['rapid','sparse','variable']
    low=min(0,d.lo.min(),d.pred.min());high=max(0,d.hi.max(),d.pred.max())
    for i,c in enumerate(['common','BA']):
        left=.086+i*.48
        ax=fig.add_axes([left,.247,.395,.43]);clean(ax)
        txt(left+.195,.72,'公共参数  1.40 / 4.20' if not i else 'BA 来源参数  1.35 / 5.535',15,ink,'center')
        ax.axhline(0,color=ink,lw=.9)
        for j,m in enumerate(['FNA','EMA','IIR2']):
            y=d[(d.controller==c)&(d.model==m)].set_index('profile').loc[order]
            z=np.arange(3)+.22*(j-1)
            ax.vlines(z,y.lo,y.hi,color=colors[m],lw=1.5)
            ax.scatter(z,y.actual,s=58,c=colors[m],edgecolors='white',linewidth=.5)
            ax.scatter(z,y.pred,marker='_',s=240,c=colors[m],linewidths=2.6)
            if i==0:txt(.335+j*.13,.775,'● '+m,13,colors[m])
        ax.set_xlim(-.5,2.5);ax.set_ylim(low*1.12,high*1.12)
        ax.set_xticks(range(3),['密集折返','稀疏折返','变速折返'],fontproperties=ft(13))
    txt(.04,.113,'预测使用 B 的分段误差和新指令中反转后半秒的覆盖比例。每类轨迹使用 12 个配对初态，含触发质量标记的回合。',12,slate)
    txt(.04,.052,'不同轨迹、参数和对照重复使用相同初态。区间按初态配对重采样，未校正多重比较。指标为分组均方误差之差。',12,slate)
    save('C')
if __name__=='__main__':plot()
