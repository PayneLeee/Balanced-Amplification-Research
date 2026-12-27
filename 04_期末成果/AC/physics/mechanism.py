from figure import *
fig,ax=plt.subplots(figsize=(12.0,5.4))
fig.subplots_adjust(left=.29,right=.87,top=.72,bottom=.20)
data=pd.read_csv('components.csv')
rows=[('C','Q4',2,'IIR2_scaled','2 Hz 速度更新，对比 IIR2'),('C','Q4',20,'IIR2_scaled','20 Hz 速度更新，对比 IIR2'),('X','Q3',20,'FNA','每 2 秒反转，预算 20，对比 FNA')]
def caption(x,y,s,size=13,c=ink):
    fig.text(x,y,s,color=c,fontproperties=font(size))
caption(.035,.89,'反转后追得更准，为什么全程不一定更准？',21)
caption(.035,.81,'将全程均方误差之差拆成两部分。向右表示 BA 在这段时间减少了误差，向左表示增加了误差。',13,gray)
ax.axvline(0,color=gray,lw=1.0)
for i,(study,q,level,control,label) in enumerate(rows):
    r=data.query('study==@study and q==@q and level==@level and control==@control').iloc[0]
    y=2-i
    ax.text(-.025,y+.09,label,transform=ax.get_yaxis_transform(),fontproperties=font(13),color=ink,ha='right',va='center')
    ax.text(-.025,y-.2,'微震脉冲' if q=='Q4' else '微震浮点',transform=ax.get_yaxis_transform(),fontproperties=font(11),color=gray,ha='right',va='center')
    for val,ofs,c in [(r.during,.17,teal),(r.other,-.17,warm)]:
        ax.barh(y+ofs,val,height=.26,color=c)
        ax.text(val+(2 if val>=0 else -2),y+ofs,f'{val:+.1f}',ha='left' if val>=0 else 'right',va='center',color=c,fontsize=11)
    ax.text(1.03,y,f'{r.total:+.1f}',transform=ax.get_yaxis_transform(),color=ink,weight='bold',va='center',fontsize=13)
ax.text(1.025,1.035,'合计',transform=ax.transAxes,fontproperties=font(12),color=ink)
ax.set_xlim(-71,118);ax.set_ylim(-.5,2.5);ax.set_yticks([]);ax.set_xticks(range(-60,101,20));ax.tick_params(length=0)
ax.grid(axis='x',color='#ebeff2');ax.set_axisbelow(True)
caption(.037,.067,'■  反转后 0.5 秒',12,teal)
caption(.23,.067,'■  其余时段',12,warm)
caption(.41,.067,'单位为 mm²，两段均除以全程帧数。每行 10 对初态，含失跟回合。',11,gray)
fig.savefig('mechanism.png',dpi=180)
fig.savefig('mechanism_small.png',dpi=85)
