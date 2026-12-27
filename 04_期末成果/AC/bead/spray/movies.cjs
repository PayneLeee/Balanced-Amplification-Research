const {createCanvas,loadImage,GlobalFonts}=require('@napi-rs/canvas'),fs=require('fs'),{spawn}=require('child_process'),{once}=require('events')
GlobalFonts.registerFromPath(process.env.CHINESE_FONT || '../../../tmp/ba_talk/pf.ttc','PingFang SC')
GlobalFonts.registerFromPath('/System/Library/Fonts/STHeiti Medium.ttc','HeitiSC')
for(let s of ['Arial','Arial Bold'])GlobalFonts.registerFromPath('/System/Library/Fonts/Supplemental/'+s+'.ttf','Arial')
const W=1920,H=1080,cv=createCanvas(W,H),c=cv.getContext('2d'),d=require('./media/motion.json'),dir=process.env.SPRAY_OUT||'../../../output/BA工业喷涂验证/'
const short=Number(process.argv[2])===3
const red='#ff7166',white='#fcfcfc',gray='#c6cace',black='#090b0d',mute='#9ba1a7'
function txt(x,y,s,n=30,col=white,b=500,a='left',max=1900){
 c.fillStyle=col;c.textAlign=a;c.textBaseline='middle';c.font=b+' '+n+'px "Arial","PingFang SC","HeitiSC"'
 if(c.measureText(s).width>max+1)throw Error('overfull '+s+' '+c.measureText(s).width+' > '+max)
 c.fillText(s,x,y)
}
function rect(x,y,w,h,col){c.fillStyle=col;c.fillRect(x,y,w,h)}
function line(x,y,X,Y,color,width=1,dash=[]){c.beginPath();c.moveTo(x,y);c.lineTo(X,Y);c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([])}
function dot(x,y,r,color){c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.fillStyle=color;c.fill()}
const alt=require('./media/layout.json'),files=['01_一圈防锈涂层_不同方法.mp4','02_喷枪的位置为何重要.mp4','03_相机看见了什么.mp4','00_课堂展示_工件边走边转.mp4'],ink='#0f1114',pale='#f8e9c8',blue='#4aa1f4',orange='#ee8536',muted='#adb4bb'
const label=(x,y,s,n=30,col=white,b=500,max=1800)=>txt(x,y,s,n,col,b,'center',max)
const cache=new Map()
async function pic(path){if(!cache.has(path))cache.set(path,await loadImage(path));if(cache.size>16)cache.delete(cache.keys().next().value);return cache.get(path)}
const frame=(s,f)=>pic('film/final/'+s+'/'+String(f).padStart(4,'0')+'.jpg')
const media=(s,f)=>pic('media/'+s+'_'+String(f).padStart(3,'0')+'.png')
function circ(x,y,r,col,width=2){c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.strokeStyle=col;c.lineWidth=width;c.stroke()}
function arrow(x,y,X,Y,col,w=4,l=13){if(Math.hypot(X-x,Y-y)<1.)return
 let a=Math.atan2(Y-y,X-x);l=Math.min(l,Math.hypot(X-x,Y-y)*.5)
 line(x,y,X-l*.65*Math.cos(a),Y-l*.65*Math.sin(a),col,w)
 c.beginPath();c.moveTo(X,Y);c.lineTo(X-l*Math.cos(a-.57),Y-l*Math.sin(a-.57));c.lineTo(X-l*Math.cos(a+.57),Y-l*Math.sin(a+.57));c.closePath();c.fillStyle=col;c.fill()}
function top(tag,title,description){
 rect(0,0,W,H,ink);rect(61,38,46,5,red)
 txt(126,41,tag,26,gray,600);txt(1855,41,'神经与认知计算    /    MuJoCo 机器人仿真',25,muted,500,'right')
 txt(60,108,title,52,white,600,'left',1800);txt(62,176,description,31,gray,400,'left',1790)
}
function foot(a,b){
 line(60,918,1860,918,'#42474b',1.5);txt(60,974,a,36,white,600,'left',1800);txt(60,1037,b,27,gray,400,'left',1800)
}
function key(y=876){
 for(let [i,x,s,col] of [[0,639,'偏薄',blue],[1,875,'厚度合格',pale],[2,1151,'偏厚',orange]]){rect(x,y-12,33,23,col);txt(x+49,y,s,28,white)}
}
function clock(f){txt(1854,874,(f/30).toFixed(2)+' / 3.00 s',25,muted,500,'right')}
function crop(im,x,y,w,h,dy=0){let s=Math.max(w/im.width,h/im.height),sw=w/s,sh=h/s;c.drawImage(im,(im.width-sw)/2,(im.height-sh)*.5+dy,sw,sh,x,y,w,h)}
async function processView(f){
 top('01    /    生产任务','工件向前走，喷枪如何均匀喷完一圈？','喷枪只需跟随圆心前进。工件自己转一圈，把要涂的环带依次送到喷枪下。')
 c.drawImage(await frame('newwide',f),54,233,1120,630)
 crop(await frame('newcode',f),1184,233,676,630)
 rect(74,254,286,51,'#070809d9');txt(92,280,'七轴机械臂随线移动',26,white,600)
 rect(1204,254,290,51,'#070809d9');txt(1222,280,'白线之间是目标环带',26,white,600)
 foot('检验喷涂质量，要看工件上各处的涂层厚度。','输送线约 3 米/分，夹具每分钟 20 转，喷涂 3 秒。铜色表示累计沉积，空中喷雾为示意。')
}
async function sideby(f,k){
 let isA=k==1,isB=k==2
 let ids=isA?['lp','code']:isB?['side','front']:['linear','side']
 let vids=isA?['newlp','newcode']:ids
 let headings=isA?['二阶低通',short?'平衡放大 BA · 16 方向':'16 方向 BA']:isB?['侧面落枪','前缘落枪']:['四状态 BA','16 方向 BA']
 if(isA)top(short?'03    /    同一工件，前缘喷涂':'02    /    同一工件，前缘喷涂','刻点集中在一侧时，哪种方法的薄区更小？',short?'左边先取平均再平滑，右边先按方向分别处理，再合成位移。下方把环带展开，上方是外缘，下方是内缘。':'看下方展开的环带。每一列对应圆周上的一个位置，最上方是外缘，最下方是内缘。等喷完再看蓝色。')
 else if(isB)top('02    /    只换喷枪方位','同样落后约 5 毫米，为什么右边喷偏了？','两边都用同一套 16 方向 BA。侧面落枪时，落后主要沿着圆周。前缘落枪时，喷点会直接移向内圈。')
 else top('01    /    固定参数，侧面喷涂','侧面落枪时，16 方向 BA 喷得更均匀','同一工件、同一组控制参数。灰黑色表示还没喷到。两圈喷完后，比较外缘和内缘的蓝色薄区。')
 for(let i=0;i<2;i++){
   let x=60+912*i;label(x+444,242,headings[i],36,i===1&&!isB?red:white,600)
   crop(await frame(vids[i],f),x,281,888,395,24)
   c.drawImage(await media(ids[i],f),x,696,888,139)
 }
 key();clock(f)
 if(isA)foot('两种方法都覆盖了大部分环带。喷完后，右侧内缘的薄区更窄。','独立复核中的第 19253 号工件。图中膜厚由实际喷嘴轨迹积分得到，按目标厚度的 ±20% 判定。')
 else if(isB)foot('固定参数下，侧面喷的平均达标面积为 99.7%，前缘喷为 52.4%。','64 件的平均值。画面为第 17527 号工件，转速 40 转/分。差异来自落枪位置改变了跟踪误差的作用方向。')
 else foot('固定参数下，四状态 BA 平均达标 95.2%，16 方向 BA 达标 99.7%。','64 件的平均值。下方将圆环展开，顶端是外缘。各自按平稳度预算调参后，两种方法的达标面积都超过 99.8%。')
}
async function rings(isB){
 let names=isB?['linear','side','front']:['ema','four','lp','code','enc']
 if(isB)top('03    /    几何效应','换个落枪位置，结论也会变','展开后的环带还原成圆环。薄区沿内外边缘出现时，可以直接看到喷涂半径是否偏离了目标。')
 else top(short?'04    /    同一平稳度上限下分别调参':'03    /    共用平稳度预算','16 方向 BA 减少了薄区，编码器表现更好','蓝色表示膜厚低于目标的 80%。图中是同一件产品，数字为全部 96 件的平均达标面积。')
 let labels=isB?['四状态 BA · 侧面','16 方向 BA · 侧面','16 方向 BA · 前缘']:['指数平滑 EMA','四状态 BA','二阶低通','16 方向 BA','输送链编码器']
 let scores=isB?['95.2%','99.7%','52.4%']:['96.54%','96.63%','96.38%','98.07%','100.00%']
 for(let [i,n] of names.entries()){
    let step=1800/names.length,x=60+step*(i+.5),wid=isB?406:328
    label(x,282,labels[i],isB?35:32,n=='code'?red:white,600,step-6)
    c.drawImage(await pic('media/'+n+'_ring.png'),x-wid/2,552-wid/2,wid,wid)
    label(x,550,scores[i],isB?47:38,n=='code'?red:white,600)
 }
 key(829)
 if(isB)foot('决定涂层质量的关键，是喷点离环带中心线有多远。','同一组控制参数，64 件的平均达标面积。示例为第 17527 号工件。改变喷枪位置前应重新标定运动补偿。')
 else foot('与二阶低通相比，16 方向 BA 的平均达标面积增加了 1.69 个百分点。',short?'刻点分散后，分别重新调参，BA 与二阶低通的膜厚误差几乎一样。若能直接测出链速，优先参考编码器。':'7 轴机械臂仿真。有效面积取决于预先设定的膜厚范围。编码器直接测输送链的移动，所有方法都使用相同的位置反馈。')
}
async function optic(f){
 top(short?'02    /    视觉输入':'01    /    视觉输入','为什么一排刻点会让机器人跟错方向？','两幅图来自同一条运动轨迹。固定圆心来观察旋转。白色加号是圆心，红点是相机跟踪的 24 个特征的平均位置。')
 let i=Math.round(f*2/3)
 for(let [j,name] of ['spread','cluster'].entries()){
    let x=513+894*j
    label(x,247,j?'点阵码集中在一侧':'刻点分散在四周',36,white,600)
    let z=alt[name][i],cx=x-118,cy=571,S=530
    c.drawImage(await media(name,i),cx-S/2,cy-S/2,S,S)
    line(cx-13,cy,cx+13,cy,'#fff',3);line(cx,cy-13,cx,cy+13,'#fff',3)
    for(let l=Math.max(1,i-20);l<=i;l++){
        let a=alt[name][l-1].centroid,b=alt[name][l].centroid
        line(cx+a[0]*S/256,cy+a[1]*S/256,cx+b[0]*S/256,cy+b[1]*S/256,'#ff675d',4)
    }
    let [u,v]=z.centroid;dot(cx+u*S/256,cy+v*S/256,9,'#ff675d')
    let ox=x+270,oy=cy+75;label(ox,396,'每帧移动',29,gray)
    line(ox-108,oy,ox+108,oy,'#535558');line(ox,oy-202,ox,oy+40,'#535558')
    let ab=(r,col,w,l)=>arrow(ox,oy,ox+r[0]*45,oy-r[1]*45,col,w,l)
    ab(z.true,'#efefef',8,19);ab(z.avg,red,4,14)
    dot(ox,oy,6,white);label(ox,741,'实际移动',25,white);label(ox,786,'特征均值',25,red)
 }
 foot('当刻点集中时，平均位置也跟着自转。直接取平均，会把自转算进平移。','第 19253 号工件的合成相机图像。两组刻点仅改变角间距，箭头在同一比例下显示平移与观测均值。')
}
async function mechanism(f){
 top('02    /    同一组控制参数','保留总强度，能恢复多少喷涂质量？','左边取消 BA 的响应上限，中间保留各方向的上限。右边先只保留平均运动和方向输入总和，再经过同一回路。')
 for(let [i,n] of ['open','code','energy'].entries()){
    let x=60+i*608
    label(x+292,253,['取消响应上限','16 方向独立饱和','均值与总强度'][i],34,i==1?red:white,600)
    let im=await media(n,f);c.drawImage(im,x,306,584,210)
    if(f==90)c.drawImage(await pic('media/'+n+'_ring.png'),x+148,544,288,288)
    else{
       let a=d.code.angle[f],cx=x+292,cy=685; circ(cx,cy,123,'#474d52',49);circ(cx,cy,123,'#e9c98a',4)
       let parts=d[n].positions
       for(let j=1;j<=f;j++){
        let pt=k=>{let b=-d.code.angle[k],[u,v]=parts[k];return [cx+3*(u*Math.cos(b)-v*Math.sin(b)),cy-3*(u*Math.sin(b)+v*Math.cos(b))]}
        line(...pt(j-1),...pt(j),white,4);if(j===f)dot(...pt(f),7,red)
       }
    }
    label(x+292,872,'平均膜厚误差   '+['10.03%','8.65%','8.64%'][i],29,i===1?red:white,600)
 }
 foot('同时保留平均运动和输入总强度，就能重现这组试验中的大部分收益。','上图展开了环带。下图白线是相对工件的喷点路径，结束后显示厚度图，蓝色代表偏薄。数值为 96 件平均。')
}
let clips=[
 [[processView,5,48],[f=>sideby(f,1),5,155],[f=>rings(false),0,350]],
 [[f=>sideby(f,0),4,150],[f=>sideby(f,2),5,142],[f=>rings(true),0,300]],
 [[optic,5,60],[mechanism,5,245]],
 [[processView,5,48],[optic,5,97],[f=>sideby(f,1),5,162],[f=>rings(false),0,420]] ]
;(async()=>{
 let id=Number(process.argv[2]),test=process.argv[3]=='sample',ff,exit
 if(!test){ff=spawn(process.env.FF,['-loglevel','error','-y','-f','rawvideo','-pixel_format','rgba','-video_size','1920x1080','-framerate','60','-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-threads','4','-crf','16','-g','120','-pix_fmt','yuv420p','-movflags','+faststart',dir+files[id]],{stdio:['pipe','inherit','inherit']});exit=once(ff,'close')}
 for(let [j,[fn,reps,hold]] of clips[id].entries()){
    for(let f of test?[47,90]:reps?Array.from({length:91},(_,n)=>n):[90]){
        await fn(f)
        if(test){fs.writeFileSync('media/preview'+id+j+'_'+f+'.jpg',cv.toBuffer('image/jpeg',93));continue}
        let buf=cv.data()
        for(let n=0;n<(f==90?hold:reps);n++)if(!ff.stdin.write(buf))await once(ff.stdin,'drain')
    }
 }
 if(!test){ff.stdin.end();if((await exit)[0]!==0)throw Error('encode error')}
})().catch(e=>{console.error(e);process.exit(1)})
