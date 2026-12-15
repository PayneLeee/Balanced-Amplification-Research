"""重建课程报告的四幅统计图，纯 CPU。优先使用中文字体，输出嵌字 PDF 和 PNG。"""
from analyze import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font=next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','Noto Sans SC','PingFang SC','SimHei','WenQuanYi Zen Hei') if f in {a.name for a in font_manager.fontManager.ttflist}),None)
if not font:raise RuntimeError('请先安装 Noto Sans CJK SC 等中文字体')
navy='#153851';o='#B7461D';teal='#087E80';grey='#657585';violet='#72588D'
mpl.rcParams.update({'font.family':font,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#93A6AE','axes.labelcolor':navy,'text.color':navy,'axes.titlecolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.unicode_minus':False,'font.size':11,'pdf.fonttype':42,'xtick.major.size':0,'ytick.major.size':0})
def grid(a,b):
    fig,axes=plt.subplots(1,2,figsize=(10,3.32))
    fig.subplots_adjust(left=.06,right=.985,bottom=.23,top=.84,wspace=.25)
    for ax,label in zip(axes,[a,b]):
        ax.set_title(label,loc='left',fontweight='bold',pad=12,fontsize=13)
        ax.grid(axis='y',color='#DDE6EB',lw=.8);ax.set_axisbelow(True)
    return fig,*axes
def export(fig,n):
    for ext in ['png','pdf']:fig.savefig(root/'paper'/('fig'+str(n)+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.1)
    plt.close(fig)
def leg(ax,n=2):
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=n,frameon=False,fontsize=10,handlelength=1.55,columnspacing=1.15)
def bar(ax,names,values,colors,top,fmt='%.1f'):
    r=ax.bar(names,values,width=.57,color=colors)
    ax.bar_label(r,padding=4,fmt=fmt,fontsize=11);ax.set_ylim(0,top)
def grouped(ax,labs,A,B,labels,maximum):
    x=np.arange(len(labs))
    for z,v,lab,c in zip([-.19,.19],[A,B],labels,[navy,o]):
        r=ax.bar(x+z,v,width=.35,color=c,label=lab)
        ax.bar_label(r,padding=2,fmt='%g',fontsize=10)
    ax.set_xticks(x,labs);ax.set_ylim(0,maximum);leg(ax)
def figures():
    fig,a,b=grid('A    反转后的方向响应（稳态归一化）','B    2 Hz 与 4 Hz 的相位滞后（度）')
    x=list(csv.DictReader((out/'step.csv').open(encoding='utf-8-sig')))
    a.axhline(0,color=grey,linewidth=1)
    for name,key,z,c,l in [('BA','BA',1,o,'-'),('BA 去零点','BA',0,teal,'--'),('IIR2','IIR2',0,navy,'-'),('IIR2 加零点','IIR2',1,violet,':')]:
        y=[float(r['value']) for r in x if r['poles']==key and int(r['zero'])==z]
        a.plot(range(301),y[:301],label=name,color=c,lw=2.3,ls=l)
    a.set_xlim(0,300);a.set_xticks([0,75,150,225,300],['0','75','150','225','300 ms']);leg(a)
    x=list(csv.DictReader((out/'ablation.csv').open(encoding='utf-8-sig')))
    grouped(b,['BA 极点\n2 Hz','BA 极点\n4 Hz','IIR2 极点\n2 Hz','IIR2 极点\n4 Hz'],*[[round(-float(r['phase_deg']),1) for r in x if r['Hz'] in ['2','4'] and r['zero']==str(z)] for z in (0,1)],['无零点','有零点'],150)
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=2,frameon=False,fontsize=10)
    export(fig,1)
    fig,a,b=grid('A    干净画面的平均检测延迟（ms）','B    混合扰动下的实际误报（次/分）')
    D={(r['regime'],r['model'],r['speed']):r for r in read('tables/Table3*offline*.csv') if r['mode']=='cross_regime' and r['target_far_per_min']=='0.5'}
    mods=['BA','IIR2','EMA','SNA']
    grouped(a,mods,*[[round(float(D['clean',m,v]['latency_ms']),1) for m in mods] for v in ['0.03','0.09']],['低速 0.03 m/s','高速 0.09 m/s'],300)
    bar(b,mods,[float(D['mixed20',m,'pooled']['far_per_min']) for m in mods],[o,navy,teal,grey],10,'%.2f')
    b.axhline(.5,ls='--',color=grey,label='开发集目标 0.5 次/分');leg(b,1);export(fig,2)
    fig,a,b=grid('A    离散触发的成功次数（每档 20 次）','B    高速连续前馈的过冲差（mm）')
    D=list(csv.DictReader((out/'triggers.csv').open(encoding='utf-8-sig')))
    grouped(a,['固定','BA','IIR2','EMA','真值'],[int(r['low']) for r in D],[int(r['high']) for r in D],['低速','高速'],22)
    R=[r for r in read('tables/Table5*paired*.json')['clean'] if r['first']=='BA-FF' and r['speed']==.09]
    b.axvline(0,ls='--',color=grey);b.spines['bottom'].set_visible(True)
    for i,r in enumerate(R):
        v=r['metrics']['wrong_way_overshoot_mm'];lo,hi=v['ci95'];w=v['difference']
        b.plot([lo,hi],[i,i],color=navy,lw=2);b.scatter(w,i,c=o,s=40,zorder=3)
        b.text(2.3,i,'%.2f'%w,ha='right',va='center',color=o,fontsize=10)
    b.set_yticks(range(len(R)),['无前馈','IIR2','EMA','SNA','Raw']);b.set_ylim(4.5,-.5);b.set_xlim(-6.1,2.45);b.set_xlabel('BA 减对照，线段为配对均值差的 95% 区间',labelpad=10,fontsize=10)
    export(fig,3)
    D={(r['condition'][:3].strip('_'),r['model']):r for r in read('tables/Table6*groups.csv')}
    fig,a,b=grid('A    干净脉冲读出下的反转误差（mm）','B    干净脉冲读出下的末端 jerk（m/s³）')
    names=['IIR2','IIR2 × G','BA','FNA']
    for ax,k,top in [(a,'post_rev_rmse_mm',27),(b,'eef_jerk_mps3',40)]:
        bar(ax,names,[float(D['Q1a',m][k]) for m in ['IIR2','IIR2_scaled','BA','FNA']],[grey,navy,o,teal],top,'%.2f')
    export(fig,4)
if __name__=='__main__':figures()
