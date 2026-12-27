from pathlib import Path
import numpy as np, pandas as pd, json, base64
from html import escape
R=Path(__file__).resolve().parent
D=R/'data'; G=R.parent/'sat_glue'
O=R.parents[2]/'output'/'BA方向群体与机器人行为'
O.mkdir(exist_ok=True,parents=True)
s=pd.read_csv(D/'summary.csv').set_index(['kind','rule','name'])
p=pd.read_csv(D/'paired.csv').set_index(['kind','rule','versus','metric'])
g=pd.read_csv(G/'results/summary.csv').set_index(['case','mode','model'])
h=pd.read_csv(G/'results/paired.csv').set_index(['case','mode','contrast','metric'])
f=pd.read_csv(G/'results/sensor_stats.csv').set_index('case')
extra=pd.read_csv(D/'extra_summary.csv').set_index('model')
v=pd.read_csv(D/'verify_mean.csv').set_index('method')
q=pd.read_csv(D/'verify_delta.csv').set_index(['versus','metric'])
names=['EMA','IIR2','BA4','BA16']; nam=['EMA','二阶低通','四状态 BA','16 方向 BA']
sp=['normal','fast','strong','turn','index'];gl=['normal','speed','gain4','turn','local']
sz=['正常平移','主运动幅度 ×2','输入强度 ×2','主运动频率 ×2','平移中间歇自转']
gz=['正常横移','横移速度 ×2','输入强度 ×4','主运动频率 ×2','局部误配']
def t(head,rows,hot=[],cs=''):
 fmt=lambda x:f'{x:.3f}' if isinstance(x,(np.floating,float)) else str(x)
 h='<tr>'+''.join('<th>'+str(c)+'</th>' for c in head)+'</tr>'
 b=''.join('<tr'+(' class="hot"' if i in hot else '')+'>'+''.join('<td>'+fmt(c)+'</td>' for c in row)+'</tr>' for i,row in enumerate(rows))
 return '<div class="tbl '+cs+'"><table><thead>'+h+'</thead><tbody>'+b+'</tbody></table></div>'
def pct(x):return f'{x:.1f}%'
def ci(a,neg=False):return f'{-a.lo if neg else a.hi:.3f}'.join([f'[{-a.hi if neg else a.lo:.3f}, ',']'])
def spin(k):return s.loc['index','tuned',k]
def video(n,poster):
 def uri(a,m):return 'data:'+m+';base64,'+base64.b64encode(a.read_bytes()).decode()
 vfile=next(O.glob('0'+str(n)+'_*.mp4'));im=R/('check'+poster+'.jpg')
 return f'<video id="m{n}" controls muted loop playsinline preload="metadata" aria-label="{vfile.stem[3:]}" poster="{uri(im,"image/jpeg")}" src="{uri(vfile,"video/mp4")}"></video>'
def data():
 a=np.load(R/'raw/8636_BA16.npz');b=np.load(R/'raw/8636_Open.npz')
 # Actual measured motion and ground truth in mm, including 50 ms preceding the start
 dis=np.diff(a['obs'],axis=0)[19:]*1000
 r=np.diff(a['center'][::25],axis=0)[19:]*1000
 old=(a['obs'][19:-1]-a['center'][::25][19:-1,None,:])*1000
 u={n:z.round(5).tolist() for n,z in [('points',old),('d',dis),('r',r),('y',a['disp'][20:]*1000),('z',b['disp'][20:]*1000),('s',a['counts'][20:,1]*100/1280)]}
 return json.dumps(u,separators=(',',':'))
def toggle(title,txt):return '<details><summary>'+title+'</summary>'+txt+'</details>'
def overview(rule):
 rows=[]
 for m,nd in zip(names,nam):
    b=s.loc['index',rule,m]
    if m!='BA16':
        a=p.loc['index',rule,m,'rmse']
        dx=f'{-a["diff"]:.3f} {ci(a,True)}'
        win=f'{a.nneg:.0f} / 64'
    else:dx='参照';win='—'
    rows.append([nd,b.rmse,pct(b.in2),f'{b.jerk500:.2f}',dx,win])
 return t(['运动估计','偏差 mm ↓','圈内时间 ↑','急动度 ↓','BA 少偏多少 mm [区间]','BA 胜出'],rows,[3])
def bycase(kind='spin',mode='cap',what='rmse'):
 rows=[];glue=kind=='glue'
 for i,(k,label) in enumerate(zip(gl if glue else sp,gz if glue else sz)):
    rule=mode if glue or mode=='fixed' else ('tuned' if k=='index' else 'matched')
    d=g if glue else s
    cell=lambda m:d.loc[k,rule,m][what]
    fmt=pct if what=='cover' else (lambda m:f'{m:.3f}')
    sat=f.loc[k,'cap_pct'] if glue else s.loc[k,rule,'BA16']['sat']
    cols=[fmt(cell(n)) for n in names]
    a=h.loc[k,mode,'BA16-BA4',what] if glue else p.loc[k,rule,'BA4',what]
    rows.append([label]+cols+[pct(sat),f'{a["diff"]:+.3f} {ci(a)}'])
 return t(['工况']+nam+['触顶帧','16 方向减四状态 [区间]'],rows,[4])
def complete(kind):
 glue=kind=='glue';d=g if glue else s;rows=[]
 for i,(k,label) in enumerate(zip(gl if glue else sp,gz if glue else sz)):
    rule='cap' if glue else ('tuned' if k=='index' else 'matched')
    get=lambda m: d.loc[k,rule,m]
    b=get('BA16');r=get('BA512')
    rows.append([label]+[f'{get(n).jerk500:.2f}' for n in names]+[r.rmse,f'{(b.rmse-r.rmse):+.5f}'])
 return t(['工况']+nam+['512 方向偏差','16 减 512'],rows)
def ablate():
 rows=[]
 for n,label in [('same4','四状态线性'),('Open','16 方向，取消上限'),('sameMean','先平均，再分方向并饱和'),('sameE','均值与总强度，保留饱和'),('BA16','原始 16 方向，保留饱和'),('BA512','512 方向，保留饱和')]:
    a=spin(n);rows.append([label,a.rmse,f'{a.jerk500:.2f}',f'{a.jerk20:.2f}',f'{a.tip_vs_BA16:.4f}'])
 return t(['干预方式','偏差 mm','急动度 500 Hz','急动度 20 Hz','距原轨迹 mm'],rows,[4])
def validation():
 rows=[]
 for n,l in [('EMA','EMA'),('IIR2','原二阶低通'),('IIRwide','扩大搜索的二阶低通'),('BA4','四状态 BA'),('AxisTune','四状态，分轴限幅'),('BA16','16 方向 BA'),('VarEMA','按分歧降权 + EMA'),('VarIIR2','按分歧降权 + 二阶低通'),('VarGate','按分歧降权 + 四状态 BA'),('Dpos','圆心位置差分 + 四状态 BA'),('Rigid','刚体拟合 + 四状态 BA')]:
    a=v.loc[n];dx='参照' if n=='BA16' else ci(q.loc[n,'rmse'])
    rows.append([l,a.rmse,pct(a.in2),f'{a.jerk500:.2f}',dx])
 return t(['方法','偏差 mm','圈内时间','急动度','相对 BA 的差值区间 mm'],rows,[5])
def methods():
 rows=[]
 for n,l in [('BA16','16 方向 BA'),('BA4','四状态 BA'),('Axis10','四状态，分轴上限 ±10'),('AxisTune','四状态，开发集选 ±5'),('After','四状态，输出向量限幅'),('Clip','四状态，输入向量限幅'),('RingMean','只保留均值，再经过饱和回路'),('Energy','保留均值和总强度，再经过饱和回路'),('VarGate','按分歧降权 + 四状态 BA'),('VarEMA','按分歧降权 + EMA'),('VarIIR2','按分歧降权 + 二阶低通'),('Dpos','圆心位置差分 + 四状态 BA'),('Rigid','刚体拟合 + 四状态 BA')]:
    a=extra.loc[n] if n in extra.index else spin(n)
    rows.append([l,a.rmse,pct(a.in2),f'{a.jerk500:.2f}'])
 return t(['各自用开发集选参数','偏差 mm','圈内时间','急动度'],rows,[0])
def inter():
 rows=[]
 for n,l in [('raw','所有原始方向'),('avg','只保留均值'),('sum','再补回总强度'),('rot','额外的方向分布旋转 90°')]:
    off,on=[v.loc[n+w] for w in ['Off','On']]
    b='参照' if n=='raw' else ci(q.loc[n+'_interaction','rmse'])
    rows.append([l,f'{off.rmse:.4f}',f'{on.rmse:.4f}',f'{off.jerk500:.2f}',f'{on.jerk500:.2f}',b])
 return t(['输入保留什么','关上限 mm','开上限 mm','关上限急动度','开上限急动度','交互区间 mm'],rows,[0])
def robustness():
 out=[]
 for k,l in [('tight','1.1 倍'),('tuned','1.2 倍'),('loose','1.5 倍'),('unrestricted','放开预算')]:
    out.append([l]+[s.loc['index',k,n].rmse for n in names]+[f'{min(s.loc["index",k,n].jerk500 for n in names):.2f} – {max(s.loc["index",k,n].jerk500 for n in names):.2f}'])
 z=t(['开发集上限']+nam+['留出急动度范围'],out,[1])
 z+='<p>固定主实验控制参数，将回路上限从 5 改到 20。阈值越高，触顶越少，探头的急动度也越大。</p>'
 z+=t(['上限','触顶帧','偏差 mm','急动度'],[[k,pct(a.sat),a.rmse,f'{a.jerk500:.2f}'] for k in [5,7.5,10,15,20] for a in [s.loc['index',f'cap{k}','BA16']]],[2])
 zz=[]
 for k,l in [('grid_16_0.05','噪声减半'),('grid_16_0.2','噪声加倍'),('grid_8_0.1','8 个标记'),('grid_32_0.1','32 个标记'),('index90','每次转 90°'),('index180','每次转 180°'),('index360','每次转 360°'),('balancedindex','标记成对对称'),('const','持续匀速旋转')]:
    zz.append([l]+[s.loc[k,'transfer',n].rmse for n in names]+[f'{s.loc[k,"transfer","BA16"].jerk500:.2f}'])
 z+='<p>以下直接迁移主实验的参数，不再匹配平稳度。持续自转时，16 方向版长期压低补偿，偏差最大，急动度最低。这个结果限定了应用范围。</p>'+t(['迁移条件']+nam+['16 方向急动度'],zz)
 return z
if __name__=='__main__':
 kw=dict(figure=base64.b64encode((O/'圆盘对心_64条配对结果.png').read_bytes()).decode(),hero=base64.b64encode((R/'clips/wide/0025.jpg').read_bytes()).decode(),intro=video(1,'01'),abvideo=video(2,'10'),glue=video(3,'22'),raw=data(),primary=overview('tuned'),fixed=overview('fixed'),modes=bycase(),modefix=bycase(mode='fixed'),complete=complete('spin'),ab=ablate(),val=validation(),alts=methods(),inter=inter(),robust=robustness(),gcov=bycase('glue',what='cover'),grms=bycase('glue'),gfix=bycase('glue','fixed',what='cover'),gstat=complete('glue'))
 template=(R/'page.html').read_text()
 for key,val in kw.items():
    assert '@'+key+'@' in template,key
    template=template.replace('@'+key+'@',val)
 (O/'方向群体与机器人行为.html').write_text(template)
