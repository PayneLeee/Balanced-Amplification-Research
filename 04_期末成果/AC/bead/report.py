from pathlib import Path
import pandas as pd, numpy as np, json, base64
O=Path('../../output/BA动态涂胶');R=Path('results')
def b64(f):return base64.b64encode(Path(f).read_bytes()).decode()
D,T,H,V=[pd.read_csv(R/(f+'.csv')) for f in ['summary','time_summary','high_summary','reverse_summary']]
M=['EMA','BA','IIR2']
zh={'EMA':'EMA','BA':'BA','IIR2':'二阶低通','Pos':'仅位置反馈'}
out=[]
def row(t,name,d,j='jerk'):
 vals=d.set_index('model')
 best=vals.loc[M].cover.idxmax()
 s='<tr><td>'+name+'</td>'
 for m in M:
    r=vals.loc[m]
    s+=('<td class="best">' if m==best else '<td>')+f'{r.cover:.2f}%</td>'
    out.append(dict(组别=t,设置=name,方法=zh[m],带内长度占比百分数=r.cover,带内长度毫米=1.8*r.cover,平均横向均方根毫米=r.rmse,平均最长越界毫米=r.longest,急动度20Hz=r.jerk,急动度500Hz=r.jerk500,补偿倍率=r.gain))
 return s+f'<td>{zh[best]}</td></tr>'
def table(t,rows):
 return '<div class="scroll"><table><thead><tr><th>对照条件</th><th>EMA</th><th>BA</th><th>二阶低通</th><th>最高</th></tr></thead><tbody>'+''.join(row(t,*q) for q in rows)+'</tbody></table></div>'
pick=lambda a,x:a[a.phase==x]
basic=table('第一批',[('同一控制参数',pick(D,'fixed')),('平稳度相近',pick(D,'b10')),('慢漂移',pick(D,'drift')),('间歇纠偏',pick(D,'adjust')),('相机抖动加倍',pick(D,'noisy')),('直接把位置延后，沿用原补偿',pick(D,'delay'))])
rev=table('第二批',[(a,pick(V,b)) for a,b in [('重复主档','b10'),('开发偏差 1.05 mm','r105'),('开发偏差 1.10 mm','r110'),('开发偏差 1.20 mm','r120')]])
timing=table('第三批',[(n,T[(T['mode']==m)&(T.selection==s)&(T.budget==.9)]) for n,m,s in [('位置与运动同步','sync','frozen'),('仅位置慢一帧','async','frozen'),('两者都慢一帧','both','frozen'),('仅位置慢一帧，重调 7 档','async','tuned')]])
full=table('第四批',[(n,H[(H.grid==25)&(H.budget==b)]) for n,b in [('按 20 Hz 设平稳要求',.9),('按 500 Hz 设平稳要求',12)]])
tall=table('第三批补充',[(('沿用原参数' if s=='frozen' else '重调 7 档')+f' · {b:.2f}',T[(T['mode']=='async')&(T.selection==s)&(T.budget==b)]) for s in ('frozen','tuned') for b in [.8,.85,.9,.95,1.,1.1]])
hall=table('第四批补充',[(f'重调 7 档 · {b:.1f}',H[(H.grid==7)&(H.budget==b)]) for b in [10.5,11,11.5,12,12.5,13,13.5]])
B=table('第一批补充',[(f'开发平稳度 · {b/10:.1f}',pick(D,'b%02d'%b)) for b in range(8,13)])
pd.DataFrame(out).to_csv(O/'动态涂胶_结果速查.csv',index=False,encoding='utf-8-sig',float_format='%.6f')
def vid(i,file,poster,caption):
 return f'<figure><video id="m{i}" playsinline muted controls preload="none" poster="data:image/jpeg;base64,{b64("clips/"+poster+".jpg")}" src="data:video/mp4;base64,{b64(O/("动态涂胶_"+file+".mp4"))}"></video><figcaption>{caption}</figcaption></figure>'
def keytable():
 s='<div class="scroll"><table><thead><tr><th>方法</th><th>带内占比 ↑</th><th>带内长度 ↑</th><th>横向偏差 ↓</th><th>最长越界段 ↓</th><th>急动度 ↓</th></tr></thead><tbody>'
 for m in ['BA','IIR2','EMA']:
    a=H[(H.grid==25)&(H.budget==12)&(H.model==m)].iloc[0]
    s+=f'<tr><td>{zh[m]}</td><td>{a.cover:.2f}%</td><td>{1.8*a.cover:.2f} mm</td><td>{a.rmse:.3f} mm</td><td>{a.longest:.2f} mm</td><td>{a.jerk500:.3f}</td></tr>'
 return s+'</tbody></table></div>'
rows=[]
r0=pd.read_csv('results/high_test.csv')
for seed in range(4000,4064):
 ar=[]
 for m in M:
    z=np.load('out/high/%d_%s.npz'%(seed,m));tip=z['tip'][500:]*1000
    e=np.interp(400+(np.arange(1800)+.5)*.1,tip[:,0],tip[:,1]-z['board_y'][500:]*1000)
    r=r0[(r0.seed==seed)&(r0.grid==25)&(r0.budget==12)&(r0.model==m)].iloc[0]
    assert abs(r.cover-(abs(e)<=1.5).mean()*100)<1e-7
    ar.append([round(r.cover,5),np.rint(e[::3]*1000).astype(int).tolist()])
 rows.append(ar)
html=Path('template.html').read_text()
for key,value in dict(main=keytable(),basic=basic,rev=rev,timing=timing,full=full,high=hall,tall=tall,B=B,rows=json.dumps(rows,separators=(',',':')),
wide=b64('clips/wide/0085.jpg'),v1=vid(1,'仿真对照','layout0','示例 1024　·　0–6 秒看任务，6–18 秒看补偿力度，18–30 秒比较三种方法。每段下方另列 64 条轨迹的平均值。'),
v2=vid(2,'位置延迟与调参','timing1','示例 3038　·　前 12 秒沿用原滤波参数，后 12 秒给每种方法同样的调参机会。两段都允许调节补偿力度。'),
v3=vid(3,'重调后的三种方法','rate0','示例 4049　·　每个画面从同一条轨迹开始。0–6 秒看工件，6–18 秒按相机帧率设置平稳要求，18–30 秒按仿真步长设置。')).items():
 html=html.replace('@@'+key+'@@',value)
assert '@@' not in html
(O/'移动工件涂胶_实验报告.html').write_text(html)
