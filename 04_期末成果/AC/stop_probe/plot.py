from pathlib import Path
import csv,json
D=Path(__file__).resolve().parent
data={}
for m,n,t,x,v in list(csv.reader((D/'series.csv').open()))[1:]:
    data.setdefault(n,{}).setdefault(m,[]).append(float(v))
page="""<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>目标已停，估计器还在动吗？</title>
<style>*{box-sizing:border-box}body{background:#f4f5f0;color:#123538;font:16px/1.7 system-ui;margin:0}main{margin:auto;width:min(960px,94%);padding:32px 0}h1{line-height:1.22;font-size:clamp(24px,4vw,39px);margin:10px 0}small{color:#43706b;letter-spacing:.06em}section{margin:18px 0;background:white;padding:clamp(12px,2.5vw,26px);border-radius:16px;border:1px solid #dee5e0}button{border:1px solid #c6d9d4;border-radius:7px;background:#fff;color:inherit;padding:7px 12px;cursor:pointer;font:inherit}button[aria-pressed=true]{background:#114443;color:white}#choice,#legend{display:flex;gap:7px;flex-wrap:wrap;margin:10px 0}#legend{font-size:14px;font-weight:650;gap:12px}label{cursor:pointer}input{accent-color:currentColor}svg{width:100%;display:block}table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums;font-size:clamp(12px,1.8vw,16px)}td,th{border-bottom:1px solid #e3e8e5;padding:7px 3px}td:first-child,th:first-child{text-align:left;font-weight:700}p{margin:.65em 0}.dim{font-size:14px;color:#476361}.note{border-left:4px solid #008472;padding:0 14px}h2{font-size:19px;margin:0 0 10px}</style>
<main><small>BA　/　单轴速度估计　·　探索性诊断</small><h1>目标已停，估计器还在动吗？</h1>
<p>输入保持每帧移动 1 像素，随后立即静止。下图的零时刻是第一帧静止观测，负值表示估计器误判目标向反方向移动。</p>
<section><b>停止前的运动时长</b><div id="choice"></div><div id="legend"></div><div style="overflow:auto"><svg viewBox="0 0 840 375" style="min-width:535px" id="plot" role="img" aria-label="六种估计器输出随时间的变化，横轴为相对停止的毫秒数"></svg></div>
<div class="dim">虚线为真实输入。勾选模型可叠加比较，窄屏可左右滑动。图中仅显示停止前 300 ms 和停止后 1 s。</div></section>
<section><h2>停后误差有多大？</h2><table><thead><tr><th>模型</th><th>最后运动帧<br>估计值</th><th>静止首帧<br>估计值</th><th>最大反向<br>误报</th><th>残余运动<br>绝对值之和</th></tr></thead><tbody id="rows"></tbody></table><p class="dim">前两项为像素/帧。反向误报取停后最大负向幅度占输入速度的比例。最后一列对停后 100 帧逐帧取绝对值再求和，单位为像素，衡量估计器残留输出，不能直接换算成机械臂位移。</p></section>
<p class="note"><b>怎么解读</b>　在这六种时长下，BA 没有报出反向运动，二阶低通也能做到。预测方法的反向输出会抵消先前的正向误差，是否有害取决于控制器是否将它当成新事件。</p>
<p class="dim">复用原有视觉反转实验参数，采样率 20 Hz，工程版 BA 时间常数 72 ms。各模型先接收 200 帧零输入，再沿单轴匀速运动，停止后继续输入零。无传感器噪声、无机械臂闭环，未针对停顿调参。这里只比较固定参数的响应，不能判断最优性能或任务成功率。</p></main>
<script>
const data=DATA, colors={BA4:'#008573',KF:'#d34b22',AB:'#794bbc',EMA:'#717983',Euro:'#b07900',IIR2:'#1261ad'}, names={BA4:'BA',KF:'Kalman',AB:'α-β',EMA:'EMA',Euro:'One Euro',IIR2:'二阶低通'}, keys=Object.keys(colors), $=id=>document.getElementById(id);
let n=20;
for(let k of Object.keys(data)){let b=document.createElement('button');b.textContent=(k*50)+' ms';b.value=k;b.onclick=()=>{n=+k;draw()};$('choice').append(b)}
for(let m of keys){let label=document.createElement('label');label.style.color=colors[m];label.innerHTML='<input id="'+m+'" type="checkbox" '+(['BA4','AB','KF','IIR2'].includes(m)?'checked':'')+'>'+names[m];label.onchange=draw;$('legend').append(label)}
function draw(){
for(let b of $('choice').children)b.setAttribute('aria-pressed',+b.value===n)
let x=t=>55+(t+6)*29,y=v=>284-193*v;
let s='<rect x="55" width="754" y="284" height="48" fill="#fff1e9"/><g font-size="14" fill="#456565">';
for(let t=-6;t<=20;t+=2)s+='<text text-anchor="middle" x="'+x(t)+'" y="352">'+t*50+'</text>';
for(let v of [-.2,0,.2,.4,.6,.8,1,1.2])s+='<text x="8" y="'+(y(v)+4)+'">'+v.toFixed(1)+'</text><path stroke="'+(v===0?'#8b9b94':'#e4e9e6')+'" d="M55 '+y(v)+' h754"/>';
s+='<text x="10" y="22">像素/帧</text><text x="240" y="22">停下 ↓</text><text x="818" y="352">ms</text><path d="M229 27V333" stroke="#879e98" stroke-dasharray="4 4"/><path d="M55 '+(n>6?91:284)+' H'+x(Math.max(-6,-n))+' V91 H229 V284 H809" stroke="#142827" stroke-width="2" stroke-dasharray="6 5" fill="none"/></g>';
let rows='';
for(let m of keys){let a=data[n][m],z=a.slice(n);rows+='<tr><td style="color:'+colors[m]+'">'+names[m]+'</td><td>'+a[n-1].toFixed(3)+'</td><td>'+a[n].toFixed(3)+'</td><td>'+Math.max(0,-100*Math.min(...z)).toFixed(1)+'%</td><td>'+z.reduce((r,v)=>r+Math.abs(v),0).toFixed(3)+'</td></tr>';
if(!$(m).checked)continue;
let p=[];for(let t=-6;t<=20;t++)p.push(x(t)+','+y(a[n+t]??0));s+='<polyline points="'+p.join(' ')+'" stroke="'+colors[m]+'" stroke-width="'+(m==='BA4'?3.7:2.4)+'" fill="none"/>'}
$('plot').innerHTML=s;$('rows').innerHTML=rows}
draw()</script></html>"""
assert len(data)==6 and all(len(a)==6 and all(len(b)==int(k)+100 for b in a.values()) for k,a in data.items())
(D.parents[1]/'output'/'急停响应_六种估计器.html').write_text(page.replace('DATA',json.dumps(data)))
