import charts as x
from charts import *
def plot():
    x.fig=fig=plt.figure(figsize=(13,7))
    b=pd.read_csv('B_rmse.csv',index_col=0).T
    j=pd.read_csv('B_jerk.csv',index_col=0).T
    txt(.04,.90,'把控制参数固定在同一列，再比较五种感知模型',23)
    txt(.04,.827,'水平跟踪 RMSE（mm）越低越好。每列使用同一套控制参数，深绿为该列最低，方框标出原来的配对。',14,slate)
    ax=fig.add_axes([.038,.208,.924,.568]);ax.axis('off');ax.set_xlim(-1.04,6);ax.set_ylim(0,6.43)
    a=pd.read_csv('B_raw.csv').groupby('controller')[['kp','kv']].mean()
    for i,m in enumerate(b.index):
        y=4-i;ax.text(-.18,y+.5,m,ha='right',va='center',color=ink,size=14,weight='bold')
        for k,c in enumerate(b.columns):
            if i==0:
                ax.text(k+.5,6,'公共参数' if c=='common' else c+' 参数',ha='center',va='center',fontproperties=ft(14),color=ink)
                ax.text(k+.5,5.48,f"{a.loc[c,'kp']:.2f} / {a.loc[c,'kv']:.3f}",ha='center',va='center',fontsize=11,color=slate)
            win=b[c].idxmin()==m;flag=j.loc[m,c]>25
            rect=plt.Rectangle((k+.027,y+.045),.946,.91,facecolor=green if win else '#f7e9e2' if flag else '#e8f0f3',edgecolor=ink if c==m else 'none',lw=1.9)
            ax.add_patch(rect)
            ax.text(k+.5,y+.5,f'{b.loc[m,c]:.2f}'+(' *' if flag else ''),va='center',ha='center',fontsize=15,color='white' if win else clay if flag else ink,weight='bold' if win else 'normal')
    txt(.04,.128,'列名指控制参数的来源，数字为位置反馈增益 / 速度前馈增益。* 表示该组合组均 jerk 超过原 25 m/s³ 上限。',13,slate)
    txt(.04,.061,'每秒反转一次，微震浮点输入，速度前馈 20 Hz。12 个配对初态全部纳入。每个格子均重新执行 MuJoCo 仿真。',12,slate)
    save('B')
if __name__=='__main__':plot()
