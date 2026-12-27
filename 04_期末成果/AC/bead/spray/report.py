"""Build the offline presentation from final paired tables, frame grabs and three local movies."""
from pathlib import Path
import base64, os, shutil, json, pandas as pd, numpy as np
out=Path(os.getenv('SPRAY_OUT','../../../output/BA工业喷涂验证'))
path=Path('results')
d=pd.read_csv(path/'repl_mean.csv')
f=pd.read_csv(path/'means.csv')
s=pd.read_csv(path/'robust_summary.csv')
pairs=pd.read_csv(path/'repl_paired.csv')
t=pd.read_csv(path/'replicate.csv')
names={'BA16':'16 方向 BA','BA4':'四状态 BA','LP':'二阶低通','EMA':'指数平滑 EMA','Encoder':'输送链编码器','Rigid':'分离自转后用四状态 BA','Contour':'跟踪轮廓中心 + 四状态 BA','Pos':'仅用位置纠偏','G_EMA':'方向分歧大时减弱 EMA 补偿','Energy':'平均运动 + 方向输入总量','Open':'取消响应上限','BA512':'512 方向 BA','MeanSat':'只用平均运动驱动饱和回路','Range':'另调 BA 的响应上限'}
mains=['EMA','LP','BA4','BA16']
modes={'line':'进站起转','continuous':'持续自转','start':'输送起步','index':'停线自转'}
def blob(p,t):return 'data:'+t+';base64,'+base64.b64encode(Path(p).read_bytes()).decode()
def movie(i,frame,title):
    return '<figure><video id="m%d" controls muted playsinline preload="metadata" aria-label="%s" poster="%s" src="%s"></video><figcaption>%s</figcaption></figure>'%(i,title,blob('media/preview'+frame+'.jpg','image/jpeg'),blob(next(out.glob('0%d_*.mp4'%i)),'video/mp4'),title)
def table(h,body,cl=''):
    return '<div class="scroll"><table class="'+cl+'"><thead><tr>'+''.join('<th>'+k+'</th>'for k in h)+'</tr></thead><tbody>'+body+'</tbody></table></div>'
def row(cols,mark=False):
    return ('<tr class="hi">' if mark else '<tr>')+''.join('<td>'+str(c)+'</td>'for c in cols)+'</tr>'
def result(a,sel,prec=2):
    a=a.set_index('name')
    return table(['方法','膜厚误差 ↓','达标面积 ↑','急动度 ↓'],''.join(row([names[m],f'{a.loc[m,"rmse"]:.{prec}f}%',f'{a.loc[m,"ok20"]:.2f}%',f'{a.loc[m,"jerk"]:.2f}'],m=='BA16') for m in sel))
choices=[d[d.pattern==g] for g in ('cluster','spread')]+[s[s.pattern=='spread_new'],d[d.pattern=='bolts']]
options=[result(q,mains,3) for q in choices]
primary=choices[0]
pairsbody=''
for name in mains[:3]:
    p=pairs[(pairs.pattern=='cluster')&(pairs.control==name)].set_index('metric')
    r=p.loc['rmse'];a=p.loc['ok20']
    pairsbody+=row([names[name],f'{r.negative} / 96',f'{-r.BA16_minus_control:.3f} [{-r.hi:.3f}, {-r.lo:.3f}]',f'{a.BA16_minus_control:.2f} [{a.lo:.2f}, {a.hi:.2f}]'])
pairo=table(['对照','BA 膜厚误差更小','误差降低 · 百分点','达标面积增加 · 百分点'],pairsbody)
allrows=''
for key,g in f[f.rule=='equal'].groupby(['mode','rpm','plugin','az']):
    k,r,p,a=key; z=g.set_index('name').rmse
    sel=(key==('line',20,'sector',90))
    allrows+=row([modes[k]+' · '+str(r)+' 转',('集中' if p=='sector' else '随机')+' / '+('侧面' if a==0 else '前缘')]+[f'{z[n]:.3f}' for n in mains+['Contour','Encoder']],sel)
allt=table(['输送 / 分钟','刻点 / 落枪','EMA','二阶低通','四状态','16 方向','轮廓 + 四状态','编码器'],allrows)
curve=''
for i in (10,15,20,25,30):
    a=primary.set_index('name')['ok'+str(i)]
    curve+=row(['±'+str(i)+'%']+[f'{a[m]:.2f}%' for m in mains]+[f'{a.BA16-a.LP:+.2f}'],i==20)
tol=table(['膜厚容差','EMA','二阶低通','四状态 BA','16 方向 BA','相比二阶 · 百分点'],curve)
fx=f.query('mode=="line" and rpm==20 and plugin=="sector" and az==90 and rule=="fixed"')
sums={'FIX':result(fx,mains),'ALL':allt,'STATS':pairo,'CONTROL':result(primary,['BA16','G_EMA','Contour','Rigid','Encoder','Pos'],3),'ABLATE':result(primary,['Open','MeanSat','BA16','Energy','BA512','Range'],3),'TOL':tol,'CHOICES':''.join(f'<div id="case{i}" class="case"'+(' hidden' if i else '')+'>'+val+'</div>' for i,val in enumerate(options))}
for i,img,caption in [(1,'00_47','先看机械臂，再看喷完的内缘。蓝色越窄，低于目标厚度八成的面积越小。'),(2,'11_90','同一工件，同一套 BA。第二段只把喷枪从工件侧面移到前缘。'),(3,'20_47','白箭头表示圆心的真实位移，红箭头表示相机所见各点位移的平均值。')]:
    sums['VID'+str(i)]=movie(i,img,caption)
html=Path('template.html').read_text()
for k,v in sums.items():html=html.replace('@'+k+'@',v)
(out/'喷涂质量与平衡放大.html').write_text(html)
shutil.copyfile('media/preview02_90.jpg',out/'一页结论.jpg')
# Human-readable combined tables, covering all tests and robustness checks.
d=d.assign(mode='line',rpm=20,az=90,plugin=d.pattern,rule='复核 · 集中刻点参数',batch='独立复核')
s=s.assign(mode='line',rpm=20,az=90,plugin=s.pattern,rule='补充敏感性检验',batch='独立复核',n=96)
f=f.assign(batch='初测')
joined=pd.concat([d,f,s],ignore_index=True)
joined['method']=joined.name.map(lambda n:names.get(n.removesuffix('_original'),n)+(' · 初测参数' if n.endswith('_original') else ''))
joined['mode']=joined['mode'].map(modes)
joined['az']=joined.az.map({0:'侧面',90:'前缘'})
joined['plugin']=joined.plugin.replace({'image':'随机分布','sector':'集中打码','cluster':'集中打码','spread':'分散刻点','bolts':'仅外圈八孔','spread_new':'分散后重新调参','sigma9.0':'集中 · 喷斑σ 9','sigma10.5':'集中 · 喷斑σ 10.5','sigma12.0':'集中 · 喷斑σ 12'})
joined['rule']=joined.rule.replace({'equal':'同预算 1.2','fixed':'固定参数','same':'沿用16方向参数','loose':'宽松预算 1.5','tight':'较紧预算 1.1','free':'放宽至 100'})
col={'batch':'批次','mode':'工况','rpm':'转/分','az':'落枪方位','plugin':'视觉或喷斑配置','rule':'调参方式','method':'方法','name':'代码名称','n':'配对工件数','rmse':'膜厚相对均方根误差/%','ok20':'上下20%达标面积/%','jerk':'喷嘴急动度/(m/s³)','eff':'带内材料占比/%','track':'跟踪误差/mm','radial':'径向误差/mm','low':'偏薄面积/%','high':'偏厚面积/%','cv':'膜厚变异系数/%','sat':'触发饱和帧占比/%','ok10':'上下10%达标面积/%','ok15':'上下15%达标面积/%','ok25':'上下25%达标面积/%','ok30':'上下30%达标面积/%'}
joined[list(col)].rename(columns=col).to_csv(out/'逐工况对照.csv',index=False,float_format='%.6f',encoding='utf-8-sig')
print(len(joined),'conditions × methods')
