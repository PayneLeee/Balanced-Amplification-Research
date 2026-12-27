from mechanism.cross import *
import json,base64
res,z=make()
m=res.iloc[:11].reset_index(drop=True)
labels=['工件平移','平移幅度加倍','平移主频加倍','间歇自转','持续自转','正常横摆','横摆幅度加倍','横摆主频加倍','人为局部误配','刻点集中','刻点分散']
notes=['没有触及上限，两个 BA 的输出一样。放宽 BA 的最短时间常数后，三者的误差都约为 0.834 毫米。','真实运动变快时，饱和会削弱有用的位移信号。','转向更频繁，16 方向版也没有稳定优势。','间歇自转时，16 方向版在 64 件中全部好于四状态版，误差平均少 0.602 毫米。','持续自转时，16 方向版每帧都至少触顶一次，误差反而比四状态版大 0.263 毫米。','两种 BA 的误差仅差 0.002 毫米，四状态版比 EMA 低 11.5%。','真实横摆放大时，四状态略优于 16 方向。','两版 BA 和 EMA 的误差相近。','在局部光流中人为注入错误，16 方向版比四状态版误差低 10.6%，二阶低通更准。','四状态与 EMA 几乎相同。16 方向版在 96 件中的 90 件优于四状态，膜厚误差相对降低 5.6%。','各自重调后，16 方向和四状态的膜厚误差只差 0.005 个百分点，配对区间覆盖零。']
def data(i):
    row=m.loc[i];d=z[z['工况']==row['工况']]
    def diff(l,r):
        p=d[(d['方法A']==l)&(d['方法B']==r)].iloc[0]
        fmt=lambda v:('%.3f'%v if abs(v)>=5.e-4 else '0.000')
        return '　'.join([fmt(p['A减B']),'['+fmt(p['下界95%'])+', '+fmt(p['上界95%'])+']'])
    return dict(task=row['工况'],n=int(row['样本数']),note=notes[i],four=diff('BA4','EMA'),six=diff('BA16','BA4'),unit=row['单位'],v=[float(row[n]) for n in ('EMA','BA4','BA16','IIR2')])
db=[data(i) for i in range(11)]
c=pd.read_csv(D/'traces.csv.gz').query('seed==19253')
lines={n:c[n+'_r'].round(5).tolist() for n in ['BA16','BA4_tuned','Open','reduced','DevExtra']}
def img(k):
    return 'data:image/png;base64,'+base64.b64encode((S/'media'/(k+'_090.png')).read_bytes()).decode()
html="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>四状态保留了什么？跨任务复核</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#15191c;background:#f6f6f3;font:17px/1.75 "Helvetica Neue",Arial,"PingFang SC","Noto Sans SC",sans-serif;font-variant-numeric:tabular-nums}header{background:#101216;color:#fff;padding:44px 0 34px}section,main{max-width:1010px;margin:auto;padding-inline:26px}h1,h2{line-height:1.25;margin:10px 0 18px}h1{font-size:clamp(31px,4.3vw,49px)}h2{font-size:clamp(24px,3vw,33px)}p{margin:10px 0 14px}header p{color:#d4d9de;font-size:19px;max-width:900px}label{display:block;margin-bottom:10px;color:#992a22;font-weight:650;font-size:15px}header label{color:#ff9289}.part{padding:39px 0;border-bottom:1px solid #cdd1d3}.small{color:#525960;font-size:15px}button{font:inherit;cursor:pointer;border:1px solid #c7cbcd;background:white;color:#252a2d;font-size:15px;padding:7px 11px;border-radius:4px;margin:2px 3px 2px 0}button[aria-pressed=true]{background:#171c20;border-color:#171c20;color:white}.bar{display:grid;grid-template-columns:125px 1fr 105px;align-items:center;min-height:40px}.bar b{text-align:right;font-size:19px}.bar i{display:block;background:#828990;height:15px}.bar.mark{color:#a42a23;font-weight:bold}.bar.mark i{background:#af2c29}.bars{margin:14px 0 12px}h3{margin:25px 0 5px;font-size:20px}#note,.key{border-left:4px solid #b32d25;padding-left:16px;font-weight:600;font-size:19px}.row{margin-block:4px}.row span{display:inline-block;width:54px;font-size:14px;font-weight:bold;color:#535961}.panel{background:#fff;padding:18px 22px 14px;margin-top:13px;border:1px solid #e3e5e5}.panel h3{margin:0}.panel p{margin:11px 0}.wide{max-width:100%;overflow:auto}table{width:100%;font-size:15px;white-space:nowrap;border-spacing:0}th,td{padding:8px 13px;border-bottom:1px solid #e3e5e6;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#e6e8e9}tbody{background:white}.hot{color:#a32921;font-weight:bold}details{margin-top:17px}summary{cursor:pointer;font-weight:650}svg{width:100%;display:block}figure{margin:18px 0}figure>div{display:flex;align-items:center;justify-content:space-between;gap:19px}figure section{width:50%;padding:0;margin:0;font-weight:600}figure img{display:block;width:100%;height:auto;margin-top:6px;image-rendering:auto}.alt{background:#15191c;color:white;padding:16px 18px}section em{font-style:normal;color:#ff8f86}footer{padding:25px 0 45px}a{color:#a32b25} @media(max-width:630px){main,section{padding-inline:16px}body{font-size:16px}header{padding:26px 0 19px}header p{font-size:17px}.part{padding:27px 0}.panel{padding:13px}.bar{grid-template-columns:95px 1fr 82px;font-size:14px}.bar b{font-size:16px}.row span{display:block}button{font-size:14px;padding:5px 9px}#note,.key{font-size:17px}.small,figure{font-size:14px}.alt{padding:12px}figure>div{gap:10px}.panel h3{font-size:18px}}</style></head><body>
<header><section><label>神经与认知计算　 /　 跨任务复核</label><h1>四状态版保留了哪些 BA 特性？</h1><p>四状态 BA 保留了原回路在线性范围内的运动估计。16 方向版多做了一步，先限制各方向的强响应，再把它们合成位移。这一步既可能压住干扰，也可能削弱真实运动。</p></section></header>
<main><div class="part"><label>01　/　同一工况内比较</label><h2>四状态 BA 和 EMA 究竟差多少？</h2>
<p>在集中刻点的喷涂任务中，两者几乎相同。换成正常横摆涂胶，四状态 BA 的胶线偏差比 EMA 低 11.5%。选择一项工况，查看配对结果。</p>
<div id="choices"></div><div class="panel"><h3 id="name"></h3><div class="bars" id="bars"></div><p id="note"></p><div id="diff" class="small"></div></div>
<p class="small">数值越小越好，条形从零开始，量程随工况变化。对心和涂胶分别看探头到圆心的距离、胶线横向偏差，单位为毫米。喷涂看相对目标膜厚的均方根误差，单位为百分比。括号为逐项配对 95% 区间。差值小于零表示前者误差更小。</p>
<details><summary>一览全部 11 种工况</summary><div class="wide"><table><thead><tr><th>任务</th><th>单位</th><th>EMA</th><th>四状态 BA</th><th>16 方向 BA</th><th>二阶低通</th></tr></thead><tbody id="all"></tbody></table></div></details>
</div>
<div class="part"><label>02　/　喷涂机制</label><h2>喷枪少跟着刻点晃，薄区就变小了</h2>
<p>喷枪要跟随工件的圆心。刻点集中在一侧时，它们的平均位置却会随着工件自转绕圈。喷枪如果照着这个平均位置走，喷点就会周期性地向环带内外摆动。</p>
<figure class="alt"><div><section>四状态 BA<img src="FOURIMAGE" alt="四状态 BA 的涂层展开图"></section><section><em>16 方向 BA</em><img src="SIXIMAGE" alt="16 方向 BA 的涂层展开图"></section></div><div class="small" style="color:#e2e5e8;margin-top:8px">把同一件工件的涂层沿圆周展开。上侧是外缘，下侧是内缘，蓝色是低于目标厚度八成的薄区。</div></figure>
<p>96 件工件分别调参后，喷点随自转每圈摆动一次的平均幅度从 <b>1.29 毫米降到 0.89 毫米</b>。这项变化占径向均方误差降幅的约 70%。它是误差分解的结果，不能直接解读为膜厚改善中有 70% 来自某个原因。</p>
<div class="panel"><h3>喷点偏离目标半径多少？</h3><div class="small">第 19253 号工件　 /　 红线为完整的 16 方向 BA，灰线为所选对照</div><div id="tog"></div><svg viewBox="0 0 810 260" id="plot" role="img" aria-label="工件自转一圈时喷点径向误差的实测曲线"></svg><p id="pnote" class="small"></p></div>
<p class="small">曲线是模拟开喷后 60 个相机时刻的喷点位置。统计使用完整 500 Hz 轨迹，逐件提取每圈一次的正弦和余弦分量。单件薄区和轨迹用于解释现象，批次均值见下表。</p>
<h3>固定回路参数，改变一次计算</h3>
<div class="wide"><table><thead><tr><th>同一批 96 件</th><th>膜厚误差</th><th>达标面积</th></tr></thead><tbody>
<tr><td>四状态 BA，沿用 16 方向的参数</td><td>10.025%</td><td>93.69%</td></tr>
<tr><td>16 方向，取消响应上限</td><td>10.025%</td><td>93.69%</td></tr>
<tr><td>先取平均，再送入饱和回路</td><td>9.311%</td><td>95.34%</td></tr>
<tr class="hot"><td>保留各方向的输入和饱和</td><td>8.649%</td><td>98.07%</td></tr>
<tr><td>保留平均运动和总强度，重建方向输入</td><td>8.635%</td><td>98.24%</td></tr>
<tr><td>用开发集同一时刻的平均附加量重建输入</td><td>8.632%</td><td>98.40%</td></tr>
<tr><td>五状态，保留逐方向饱和</td><td>8.649%</td><td>98.07%</td></tr></tbody></table></div>
<p>这一组固定时间常数 0.60 秒、补偿系数 1.30。四状态 BA 换回适合自己的参数后是 9.160%。反过来，两版都使用四状态的时间常数 0.70 秒、补偿系数 1.15 时，16 方向为 9.159%，四状态为 9.160%。同参数比较的结果也会随参数选择而变。</p>
<p class="key">同样的饱和回路，用预先标定的输入补偿曲线也能复现收益。这个工况下，精细的方向分布和逐件实时测得的总强度都没有显示出独立优势。</p>
<details><summary>为什么五个数就可以复现 32 个状态？</summary><p>16 个方向各有一份兴奋活动 E 和一份抑制活动 I。这个模型使用常数加余弦的连接，下一步反馈只需要知道 E − 1.05 I 的平均值、横向投影和纵向投影。再保留 E 的横纵投影读出位移，一共五个数。</p><p>它仍逐方向计算输入、兴奋和抑制的上下限，只减少跨时刻保存的状态。96 件 × 85 帧中，简化后的位移和原回路在单个坐标上的最大差值约为 1.02 × 10⁻¹⁴ 毫米/帧。五状态等价针对当前连接和位移输出，单个方向神经元的全部历史活动仍未保存。</p><p>四状态版对横纵两轴各存兴奋和抑制。单个方向的响应未触及上下限时，线性叠加允许先合成再更新。在这个喷涂工况中，移除上限的 16 方向版仍保留下限整流，逐帧输出与同参数四状态版的最大差约为 2.26 × 10⁻¹⁴ 毫米/帧。</p></details>
</div>
<div class="part"><label>03　/　如何理解优势</label><h2>先看强运动来自哪里</h2>
<p><b>短时自转干扰。</b> 在新对心实验里，16 方向 BA 有 16.3% 的帧至少有一处触及上限，64 条轨迹全部比四状态版误差小。换成持续自转，所有帧都触顶，四状态版反而更准。两类自转的转速和时间模式也有差异，因此无法单独归因于持续时间。</p>
<p><b>普通运动与真实加速。</b> 正常横摆涂胶时，BA 的两种实现表现接近。真实横摆幅度加倍时，16 方向版会压缩需要跟随的运动，胶线达标长度比例为 28.79%，四状态为 34.67%。</p>
<p><b>更直接的工程办法。</b> 先前另一批 64 次间歇自转验证中，局部点运动分歧大时主动减小补偿，EMA 的偏差为 1.781 毫米，优于同批 16 方向 BA 的 1.942 毫米。喷涂中跟踪轮廓中心再用四状态也能达到 8.125% 的膜厚误差。</p>
<details open><summary>实验范围与数据来源</summary>
<p class="small">对心、涂胶各自使用 16 个开发种子选参，分别在 64 个新种子上进行配对 MuJoCo 回放，共新增 2,304 条主比较记录。每个工况对每个方法调节时间响应与运动补偿，二阶低通还可调阻尼。各方法在同一任务和工况下遵守相同的开发急动度上限。测试时记录实际急动度，不要求数值完全相等。涂胶开发采用平面近似选参，另用完整机械臂重放 256 条开发记录。二阶低通的最优阻尼多次落在搜索下界，排名限于所测范围。</p>
<p class="small">喷涂沿用已有 96 件复核工件，本轮对其补跑机制消融，没有增加独立工件。总强度重建组先编码平均位移，再为各方向加入相同的值，使总输入恢复到原值。模板组用 16 件开发工件在各个时刻的平均附加值替代这个实时值，利用了各件共享的工序时间。上述诊断属于事后分析。配对差以整件或整条轨迹为单位，重抽 20,000 次，逐项 95% 区间未作多重校正。不同工况共享种子，不合并计算样本量。</p></details></div>
<footer class="small">同目录数据　 <a href="跨任务均值.csv">工况均值</a>　 <a href="配对差异.csv">配对区间</a>　 <a href="跨任务复核_代码与数据.zip">代码与逐件结果</a></footer>
</main>
<script>
const db=DATADICT, lines=CURVES, labels=LABELS, $=id=>document.getElementById(id);
let methods=['EMA','四状态 BA','16 方向 BA','二阶低通'];
for (let [name,i,k] of [['对心',0,5],['涂胶',5,9],['喷涂',9,11]]){
 let row=document.createElement('div');row.className='row';row.innerHTML='<span>'+name+'</span>'; $('choices').appendChild(row);
 for(let j=i;j<k;j++){let b=document.createElement('button');b.textContent=labels[j];b.onclick=()=>show(j);row.appendChild(b)}
}
function show(i){
 let d=db[i];$('name').textContent=d.task+'　·　'+d.n+' 对';$('note').textContent=d.note;
 $('bars').innerHTML=d.v.map((v,j)=>'<div class="bar '+(j==2?'mark':'')+'"><span>'+methods[j]+'</span><i style="width:'+100*v/Math.max(...d.v)+'%"></i><b>'+v.toFixed(3)+' '+d.unit+'</b></div>').join('');
 $('diff').innerHTML='四状态 − EMA　'+d.four+'<br>16 方向 − 四状态　'+d.six+'　'+(d.unit=='%'?'百分点':'毫米');
 document.querySelectorAll('#choices button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
}
$('all').innerHTML=db.map(d=>'<tr><td>'+d.task+'</td><td>'+d.unit+'</td>'+d.v.map(v=>'<td>'+v.toFixed(3)+'</td>').join('')+'</tr>').join('');
show(3)
let opts=['BA4_tuned','Open','reduced','DevExtra'],hint=['两版各自调参。红线的起伏更小，整圈径向偏差也更小。','只去掉响应上限，其余参数不变。这件工件上喷点向外偏移更明显。','曲线完全重合。五状态和 32 状态保留相同的逐方向饱和计算。','使用开发集固定的补偿曲线，本件结果接近原回路。它利用了已知的工序时序。'];
['四状态 · 各自调参','16 方向 · 取消上限','五状态 · 保留上限','开发集模板'].forEach((s,i)=>{let b=document.createElement('button');b.textContent=s;b.onclick=()=>plot(i);$('tog').appendChild(b)});
function plot(i){
 document.querySelectorAll('#tog button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j)); $('pnote').textContent=hint[i];
 const x=j=>60+12*j,y=v=>136-29*v;
 let a='<g font-size="17" fill="#41484d" font-family="Arial, sans-serif">';
 for(let k of [-3,-2,-1,0,1,2,3,4])a+='<path d="M60 '+y(k)+'H780" stroke="'+(k?'#e7e8e9':'#85888a')+'"/><text x="45" y="'+(y(k)+5)+'" text-anchor="end">'+k+'</text>';
 for(let k=0;k<=3;k++)a+='<text text-anchor="middle" x="'+x(k*20)+'" y="250">'+k+' s</text>';
 a+='<text x="15" y="15">mm</text></g>';
 function path(n,col,w){a+='<polyline points="'+lines[n].map((v,j)=>x(j)+','+y(v)).join(' ')+'" fill="none" stroke="'+col+'" stroke-width="'+w+'" stroke-linejoin="round"/>'}
 path(opts[i],'#7a8084',5);path('BA16','#af2c29',3.7);$('plot').innerHTML=a;
}
plot(0)
</script></body></html>"""
for k,v in [('DATADICT',json.dumps(db,ensure_ascii=False)),('CURVES',json.dumps(lines)),('LABELS',json.dumps(labels,ensure_ascii=False)),('FOURIMAGE',img('four')),('SIXIMAGE',img('code'))]:html=html.replace(k,v)
print({k:(min(v),max(v))for k,v in lines.items()})
(Pout/'四状态BA保留了什么.html').write_text(html)
