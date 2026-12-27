const {createCanvas,loadImage,GlobalFonts}=require('@napi-rs/canvas'),fs=require('fs'),{spawn}=require('child_process'),{once}=require('events')
GlobalFonts.registerFromPath('../../tmp/ba_talk/pf.ttc','PingFang SC')
GlobalFonts.registerFromPath('/System/Library/Fonts/STHeiti Medium.ttc','HeitiSC')
for(let s of ['Arial','Arial Bold'])GlobalFonts.registerFromPath('/System/Library/Fonts/Supplemental/'+s+'.ttf','Arial')
const W=1920,H=1080,cv=createCanvas(W,H),c=cv.getContext('2d'),d=require('./clips/rate/data.json'),dir='../../output/BA动态涂胶/'
const red='#ff7166',white='#fcfcfc',gray='#c6cace',black='#090b0d',mute='#9ba1a7'
function txt(x,y,s,n=30,col=white,b=500,a='left',max=1900){
 c.fillStyle=col;c.textAlign=a;c.textBaseline='middle';c.font=b+' '+n+'px "Arial","PingFang SC","HeitiSC"'
 if(c.measureText(s).width>max+1)throw Error('overfull '+s+' '+c.measureText(s).width+' > '+max)
 c.fillText(s,x,y)
}
function rect(x,y,w,h,col){c.fillStyle=col;c.fillRect(x,y,w,h)}
function line(x,y,X,Y,color,width=1,dash=[]){c.beginPath();c.moveTo(x,y);c.lineTo(X,Y);c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([])}
function dot(x,y,r,color){c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=color;c.fill()}
let cache=new Map()
async function pic(k,n){let f='clips/rate/'+k+'/'+String(n).padStart(4,'0')+'.jpg'
 if(cache.has(f))return cache.get(f);let im=await loadImage(f);cache.set(f,im);if(cache.size>10)cache.delete(cache.keys().next().value);return im}
function polyline(a,x,y,scale,b,idx,col,w){
 c.beginPath();c.strokeStyle=col;c.lineWidth=w;c.lineJoin='round'
 for(let j=0;j<=idx;j++){let X=x+j*scale,Y=y-a[j]*b;if(j===0)c.moveTo(X,Y);else c.lineTo(X,Y)}
 c.stroke();dot(x+idx*scale,y-a[idx]*b,w+2,col)
}
async function intro(n){
 rect(0,0,W,H,'#0b0d0f')
 c.drawImage(await pic('wide',n),330,0,1920,1080)
 let bg=c.createLinearGradient(0,0,1024,0);bg.addColorStop(0,'#0a0c0e');bg.addColorStop(.53,'#0a0c0e');bg.addColorStop(.94,'#0a0c0e00')
 rect(0,0,1024,H,bg)
 rect(80,92,65,6,red);txt(166,95,'机器人动态视觉跟踪    /    MuJoCo 仿真',28,gray)
 txt(77,216,'移动工件上的涂胶',70,white,700,'left',754)
 txt(80,333,'工件横摆，位置晚到一帧。',39)
 txt(80,397,'怎样让胶线留在白带内？',39)
 let x=83,w=580,y=731,j=Math.round(n*3000/180)
 line(x,563,x+52,563,gray,5);txt(x+68,563,'工件横移',28,gray)
 line(x+247,563,x+299,563,red,5);txt(x+315,563,'胶嘴横移',28,red)
 for(let v of [-10,0,10]){line(x,y-v*11,x+w,y-v*11,v?'#333639':'#54585c',1.5);txt(x+w+15,y-v*11,(v>0?'+':'')+v,22,mute)}
 polyline(d.y,x,y,w/3000,11,j,gray,5);polyline(d.tip,x,y,w/3000,11,j,red,4)
 txt(x,891,'0 秒',24,mute);txt(x+w,891,'6 秒',24,mute,500,'right')
 txt(79,998,'胶道长 180 毫米，允许胶线中心左右偏离 1.5 毫米。',28,gray)
 txt(1818,998,'BA  /  样本 '+d.seed,26,gray,500,'right')
 txt(x+w,560,'毫米',23,mute,500,'right')
}
const mid=(x,y,t,n,col,b,m)=>txt(x,y,t,n,col,b,'center',m)
function track(k,x,top,w,n){
 const a=d[k].err,j=Math.max(0,Math.round(n/180*1800)-1),b=39, h=b*1.5
 const y=top+119,left=x+65,right=x+w-19,len=right-left
 rect(left,y-h,len,h*2,'#283036')
 for(let v of [1.5,0,-1.5]){
   line(left,y-b*v,right,y-b*v,v===0?'#67717b':'#93999f',1.7,v===0?[5,8]:[])
   txt(left-10,y-b*v,(v>0?'+':'')+v,21,gray,400,'right')
 }
 for(let i of [0,90,180]){let X=left+len*i/180;txt(X,top+248,i+'',21,mute,400,'center')}
 let x2=i=>left+i*len/1799,y2=i=>y-b*a[i]
 c.lineCap='round';c.lineJoin='round'
 polyline(a,left,y,len/1799,b,j,white,4.2)
 c.beginPath();c.strokeStyle=red;c.lineWidth=6
 for(let i=1;i<=j;i++){if(Math.abs(a[i])>1.5){c.moveTo(x2(i-1),y2(i-1));c.lineTo(x2(i),y2(i))}}c.stroke()
 dot(x2(j),y2(j),7,Math.abs(a[j])>1.5?red:white)
}
async function three(which,n,hold){
 const gain=which===1
 const keys=['EMA','BA','IIR2'].map(k=>(gain?'slow_':'fast_')+k)
 const tags=['指数平滑  EMA','平衡放大  BA','二阶低通']
 rect(0,0,W,H,black)
 rect(53,46,8,49,red)
 txt(88,72,gain?'按相机帧率评估平稳度，EMA 领先':'按仿真步长评估平稳度，BA 小幅领先',51,white,700)
 txt(1862,72,'样本 '+d.seed+'    /    '+(n/30).toFixed(1)+' 秒',28,gray,500,'right')
 txt(55,145,gain?'每秒测 20 次。三种方法各试 25 档响应速度，在同一急动度上限内调节补偿，红段表示越界。':'每秒测 500 次，能计入两帧间的动作变化。按新的平稳要求重新调参，只比较同屏的三组。',30,gray)
 for(let i=0;i<3;i++){
   let x=51+i*613,w=592,k=keys[i],a=d[k],cx=x+w/2
   rect(x,196,w,65,'#1a1d21')
   txt(x+20,228,tags[i],32,i===1?red:white,700);txt(x+w-18,228,'急动度  '+(gain?a.jerk:a.jerk500).toFixed(2)+' m/s³',25,gray,500,'right')
   let img=await pic(k,n)
   c.drawImage(img,54,34,756,490,x,261,w,384)
   track(k,x,632,w,n)
   let idx=Math.max(0,n*10-1),val=n===0?'—':a.cover_seq[idx].toFixed(1)+'%'
   mid(cx,929,'本次带内长度占比   '+val,29,white,600)
 }
 rect(0,978,1920,102,'#181b1e')
 if(!hold){
   txt(55,1028,'急动度越低，动作越平稳。纵轴为横向偏差，横轴为涂胶距离，单位均为毫米。',28,gray)
   txt(1860,1028,'灰带内允许偏差  ±1.5 毫米',28,white,500,'right')
 }else{
   txt(55,1028,'64 条轨迹平均',31,red,700)
   for(let i=0;i<3;i++)txt(356+i*337,1028,(['EMA','BA','二阶低通'][i])+'   '+d[keys[i]].avg.cover.toFixed(1)+'%',34,white,700)
   txt(1863,1028,gain?'本组 EMA 留在带内的部分最长。':'本组 BA 留在带内的部分最长。',30,gray,500,'right')
 }
}
async function shot(k,n,hold){if(!k)await intro(n);else await three(k,n,hold)}
;(async()=>{
 if(process.argv[2]==='preview'){
  for(let k=0;k<3;k++){await shot(k,k?180:126,true);fs.writeFileSync('clips/rate'+k+'.jpg',cv.toBuffer('image/jpeg',95))}
  return
 }
 const ff=spawn(process.env.FF,['-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgba','-s','1920x1080','-r','60','-i','pipe:0','-an','-vf','setsar=1','-c:v','libx264','-threads','5','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart','-force_key_frames','0,6,18',dir+'动态涂胶_重调后的三种方法.mp4'],{stdio:['pipe','inherit','inherit']})
 let exit=once(ff,'close')
 for(let k=0;k<3;k++){
  for(let f=0;f<(k?720:360);f++){
   let n=k?Math.min(180,Math.floor(f*3/8)):Math.floor(f/2)
   if(f%(k?1:2)===0 && f<=480)await shot(k,n,f>=480)
   if(!ff.stdin.write(cv.data()))await once(ff.stdin,'drain')
  }
  console.log('done segment',k)
 }
 ff.stdin.end();if((await exit)[0]!==0)throw Error('ffmpeg failed')
})().catch(e=>{console.error(e);process.exit(1)})
