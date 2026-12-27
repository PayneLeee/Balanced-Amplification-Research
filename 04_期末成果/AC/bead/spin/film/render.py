"""MuJoCo replay of saved gantry and turntable states, no control input inferred.
Coordinates are metres in the files and millimetres in the scene builder.
The crosshair, red light and white error circle are visual annotations.
"""
import argparse
import json
from pathlib import Path
import time
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image


def numbers(v):
    return ' '.join(str(float(x)) for x in v)


def metres(v):
    return numbers(.001*np.asarray(v))


def add(parent, kind, **kwargs):
    return ET.SubElement(parent, kind, {k: str(v) for k,v in kwargs.items()})


def geom(parent, shape, mat, pos, half, **kw):
    return add(parent, 'geom', type=shape, material=mat, pos=metres(pos),
               size=metres(half), **kw)


def box(parent, mat, x, y, z, w, d, h, **kw):
    return geom(parent,'box',mat,(x,y,z),(w/2,d/2,h/2),**kw)


def cyl(parent, mat, x, y, z, r, h, **kw):
    return geom(parent,'cylinder',mat,(x,y,z),(r,h/2),**kw)


def rod(parent,mat,a,b,r):
    return add(parent,'geom',type='cylinder',material=mat,fromto=metres([*a,*b]),size=r*.001)


def screw(parent, x, y, z, r=1.55, mat='black'):
    cyl(parent,mat,x,y,z+.08,r,.18)
    box(parent,'nickel' if mat=='black' else 'black',x,y,z+.2,1.38*r,.33*r,.11,euler='0 0 -.72')


def ring(asset,parent,name,mat,r,w,z,h=.06):
    # Closed mesh with a circular hole. No occluding disk at its centre.
    verts=[]; faces=[]; n=128
    for j in range(n):
        co=np.cos(2*np.pi*j/n); si=np.sin(2*np.pi*j/n)
        for radius,height in [(r-w/2,0),(r+w/2,0),(r+w/2,h),(r-w/2,h)]:
            verts.extend([co*radius,si*radius,height])
        for k in range(4):
            a=4*j+k; b=4*j+(k+1)%4
            c=(b+4)%(4*n); d=(a+4)%(4*n)
            faces.extend([a,d,c, a,c,b])
    add(asset,'mesh',name=name,vertex=metres(verts),face=' '.join(map(str,faces)))
    add(parent,'geom',type='mesh',mesh=name,material=mat,pos=metres([0,0,z]))


def build(w,h,local,tol,close,span):
    root=ET.Element('mujoco',model='XY optical inspection')
    add(root,'compiler',angle='radian')
    add(add(root,'default'),'geom',contype=0,conaffinity=0)
    asset=add(root,'asset')
    scene=add(root,'worldbody')
    def material(name,rgb,sp=.36,sh=.58,em=.05,alpha=1.):
        if isinstance(rgb,(float,int)): rgb=[rgb]*3
        add(asset,'material',name=name,rgba=numbers([*rgb,alpha]),
            specular=sp,shininess=sh,emission=em)
    material('floor',[.037,.041,.047],.03)
    material('black',[.042,.045,.05],.1)
    material('anodized',[.102,.114,.126],.28)
    material('plate',[.195,.215,.233],.31)
    material('cast',[.335,.35,.36],.42)
    material('metal',[.432,.45,.463],.35,.58,.08)
    material('nickel',[.61,.616,.628],.53,.68)
    material('chrome',[.76,.77,.78],.58,.61)
    material('ivory',[.84,.85,.856],.34,.57)
    material('grid',[.062,.068,.075],.025)
    material('inner',[.24,.255,.267],.1)
    material('fiducial',.019,.02)
    material('bright',.92,.14,.55,.21)
    material('ring',.97,.1,.52,.56)
    material('red',[.68,.044,.04],.34,.51,.17)
    material('laser',[.97,.039,.01],.15,.40,.58)
    material('glow',[.93,.02,.005],.13,.42,.28,.21)
    material('ray',[.91,.035,.018],.13,.42,.34,.36)

    # Rigid instrument base and kinematic slide. The slides are updated from
    # the recorded centre, avoiding any extrapolation of the surface motion.
    geom(scene,'plane','floor',(0,0,-47),(0,0,10))
    for j in range(-15,16):
        box(scene,'grid',40*j,0,-46.97,.27,1500,.05)
        box(scene,'grid',0,40*j,-46.97,1500,.27,.05)
    for s in (-1,1):
        for q in (-1,1):
            cyl(scene,'black',s*119,q*79,-42,11,10)
            cyl(scene,'metal',s*119,q*79,-39,10,3.5)
    box(scene,'anodized',0,0,-31,288,202,16)
    box(scene,'cast',0,0,-23,288,202,2)
    box(scene,'black',0,0,-21.5,285,198,1.8)
    box(scene,'anodized',0,0,-20,216,192,2)
    for j in range(-9,10):
        box(scene,'plate',j*10,0,-18.96,.25,182,.08)
        box(scene,'plate',0,j*10,-18.96,190,.25,.08)
    for s in (-1,1):
        for q in (-1,1):
            screw(scene,s*98,q*87,-18.99,1.75,'nickel')
        x=s*123
        box(scene,'plate',x,0,-15,34,190,12)
        for side in (-1,1):
            box(scene,'black',x+side*11.5,0,-8,4,178,1.9)
            box(scene,'metal',x+side*11.5,0,-7,1.35,178,.7)
        box(scene,'black',x,0,-7.8,14,177,2.5)
        box(scene,'nickel',x,0,-4.8,12,177,4)
        for j in range(-5,6):
            cyl(scene,'black',x,j*15,-2.72,1.32,.2)
        for q in (-1,1):
            box(scene,'anodized',x,q*87,-3,32,14,13)
            box(scene,'red',x,q*87,3.6,14,4,.4)
            for side in (-1,1): screw(scene,x+side*12,q*87,3.5,1.5,'nickel')
        box(scene,'metal',s*98,0,-18.88,2.7,161,.13)
        for j in range(-16,17):
            box(scene,'black',s*98,5*j,-18.75,2.6 if j%4==0 else 1.38,.33,.16)

    platform=add(scene,'body',name='platen',mocap='true')
    cyl(platform,'black',0,0,-17,43,4)
    cyl(platform,'plate',0,0,-14.7,44.5,2)
    cyl(platform,'nickel',0,0,-13.65,43.5,.95)
    cyl(platform,'black',0,0,-12.6,42.5,1.3)
    disc=add(scene,'body',name='part',mocap='true')
    cyl(disc,'cast',0,0,-6.1,39.93,11.8)
    cyl(disc,'chrome',0,0,-1.1,40.,1.23)
    cyl(disc,'metal',0,0,-.25,39.72,.5)
    ring(asset,disc,'edge','nickel',39.38,.45,.02)
    ring(asset,disc,'scribe','plate',38.68,.22,.02)
    ring(asset,disc,'fine','cast',37.4,.11,.02)
    for j in range(36):
        theta=2*np.pi*j/36
        box(disc,'plate',38*np.cos(theta),38*np.sin(theta),.105,
            .84 if j%3==0 else .45,.29,.04,euler=numbers([0,0,theta]))
    # Pair of concentric squares. The full diagonal is under 3.5 mm.
    for j,(x,y) in enumerate(1000*local):
        box(disc,'bright',x,y,.108,2.45,2.45,.084,name=f'marker{j}')
        box(disc,'fiducial',x,y,.195,1.72,1.72,.085)
    # The true tolerance is measured to the centre of the white line.
    radius=tol*1000
    ring(asset,platform,'guide','fiducial',radius,.86,.18)
    ring(asset,platform,'tolerance','ring',radius,.44,.26)
    cyl(platform,'bright',0,0,.13,.255,.24)
    # Four short inwards-facing white sight marks outside the allowable radius.
    for i in (-1,1):
        p=i*(radius+1.14)
        for m,z,a,d in [('black',.11,1.26,.60),('bright',.194,1.1,.32)]:
            box(platform,m,p,0,z,a,d,.063)
            box(platform,m,0,p,z,d,a,.063)
    aim=add(scene,'body',name='spot',mocap='true')
    cyl(aim,'glow',0,0,.46,1.36,.093)
    cyl(aim,'laser',0,0,.56,.67,.08)
    if close:
        for s in (-1,1):
            for mat,z,a,d in [('black',.58,3.1,.61),('laser',.66,2.95,.37)]:
                box(aim,mat,2.61*s,0,z,a,d,.069)
                box(aim,mat,0,2.61*s,z,d,a,.069)
    else:
        # Moving Y bridge; horizontal beam is behind the optical axis.
        bridge=add(scene,'body',name='bridge',mocap='true')
        for s in (-1,1):
            x=s*123
            box(bridge,'anodized',x,19,2,27,42,9)
            box(bridge,'nickel',x,19,7,28,40,1.8)
            box(bridge,'ivory',x,19,12,31,42,8)
            box(bridge,'ivory',x,26,52,27,25,75.8)
            box(bridge,'anodized',x,26,92,28,25,4)
            box(bridge,'metal',x,26,95,27,24,2)
            box(bridge,'plate',x,13.42,50,15,.4,47)
            box(bridge,'anodized',x,13.15,50,12,.27,44)
            for p in (-1,1):
                screw(bridge,x+8.3*p,5.2,16.05,1.48)
                screw(bridge,x+8.3*p,27,96,1.6)
            box(bridge,'red',x,13.15,80,14,.7,2.3)
        box(bridge,'anodized',0,26,78,220,20,24)
        box(bridge,'metal',0,26,89.85,220,20,.94)
        for ys in (20,26,32): box(bridge,'black',0,ys,90.5,220,2,.5)
        box(bridge,'cast',0,15.1,78,220,1.8,20)
        box(bridge,'black',0,13.85,78,220,.84,7)
        for s in (-1,1):
            box(bridge,'chrome',0,12.85,78+s*7,220,3.48,3.42)
        for j in range(-12,13):
            rod(bridge,'metal',(8*j,13.4,78),(8*j,13.28,78),.75)
        box(bridge,'plate',135,26,78,16,19,23)
        rod(bridge,'black',(141,26,78),(156,26,78),8.6)
        rod(bridge,'red',(151,26,78),(152,26,78),8.72)

        head=add(scene,'body',name='sensor',mocap='true')
        box(head,'anodized',0,12,78,30,7,28)
        box(head,'nickel',0,8,78,30,1.9,28)
        box(head,'ivory',0,0,72,23,20,36)
        box(head,'plate',0,0,90.7,22,19,1.8)
        box(head,'black',0,-10.16,73,15,1.02,12)
        box(head,'red',0,-10.82,73,9,.46,1.7)
        for s in (-1,1):
            for q in (-1,1):
                rod(head,'cast',(8*s,-10,72+q*13),(8*s,-10.43,72+q*13),1.02)
                screw(head,8*s,6*q,91.6,1.1)
        # Lens barrel, aperture and coaxial red alignment light.
        for mat,r,z0,z1 in [('black',10.9,50,54.1),('nickel',10,48,50),
                            ('anodized',9,42,48),('red',9.3,40.3,42),
                            ('black',8.7,35.6,40.3),('metal',9.1,34.7,35.6),
                            ('anodized',7.8,25,34.7),('black',6.3,23.2,25),
                            ('laser',2.6,23,23.2)]:
            cyl(head,mat,0,0,(z0+z1)/2,r,z1-z0)
        for j in range(28):
            t=2*np.pi*j/28
            cyl(head,'black',8.95*np.cos(t),8.95*np.sin(t),45,.41,5.5)
        cyl(head,'ray',0,0,11.8,.39,22.4)
        cyl(head,'glow',0,0,11.8,.78,22.4)
        cyl(head,'black',0,0,94,4.4,5)
        cyl(head,'nickel',0,0,97.8,3.7,2.6)
        # Short optical head cable fixed to the same carriage.
        pts=[(0,0,99.1),(0,0,103.3),(0,1.96,107.5),(0,5.7,110.1),
             (0,10.8,110.5),(0,15,108.7),(0,18,104.55),(0,18,90.46)]
        for a,b in zip(pts,pts[1:]):
            rod(head,'black',a,b,1.94)
            geom(head,'sphere','black',b,(1.94,))
        box(head,'black',0,18,93,15,8,5)

    add(scene,'light',type='spot',pos='-.09 -.28 .49',dir='.12 .5 -1',cutoff=35,
        attenuation='1 0 0',exponent=1,castshadow='true',diffuse='.50 .50 .5',specular='.38 .38 .38')
    add(scene,'light',type='directional',pos='.23 -.14 .24',dir='-.69 .32 -.8',castshadow='false',
        diffuse='.349 .35 .355',specular='.43 .43 .43')
    add(scene,'light',type='directional',pos='-.1 .24 .32',dir='.37 -.7 -.5',castshadow='false',
        diffuse='.29 .29 .29',specular='.32 .32 .32')
    vis=add(root,'visual')
    add(vis,'global',offwidth=w,offheight=h)
    add(vis,'quality',offsamples=4,shadowsize=4096,numslices=128)
    add(vis,'map',znear=.06,zfar=4,shadowscale=1.05)
    add(vis,'headlight',ambient='.215 .215 .215',diffuse='.17 .17 .17',specular='.05 .05 .05')
    if close:
        add(scene,'camera',name='view',pos='0 0 .38',orthographic='true',fovy=span*.001)
    else:
        target=np.array([0.,0.,.007])
        offset=np.array([.186,-.49,.335])
        h_world=max(.294, .421*h/w)
        z=offset/np.linalg.norm(offset)
        x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x)
        y=np.cross(z,x)
        fov=np.degrees(2*np.arctan(h_world/2/np.linalg.norm(offset)))
        add(scene,'camera',name='view',pos=numbers(target+offset),xyaxes=numbers([*x,*y]),fovy=fov)
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))


def render(args):
    with np.load(args.src) as state:
        t=state['t']; center=state['center']; tip=state['tip']
        angle=state['angle'].reshape(-1); local=state['local']; tol=float(np.ravel(state['tol'])[0])
    assert np.all(np.diff(t)>0) and center.shape==tip.shape==(len(t),2)
    assert len(angle)==len(t) and local.shape==(16,2)
    assert 0.0005<tol<.007 and np.max(np.linalg.norm(local,axis=1))<=.038
    assert not args.follow or args.close
    span=args.span_mm or (96 if args.follow else 152)
    w,h=args.width*args.ss,args.height*args.ss
    m=build(w,h,local,tol,args.close,span)
    d=mj.MjData(m)
    marker_ids=[m.geom(f'marker{j}').id for j in range(len(local))]
    body_ids={name:m.body(name).mocapid[0] for name in
              (['part','platen','spot'] if args.close else ['part','platen','spot','bridge','sensor'])}
    args.out.mkdir(parents=True,exist_ok=True)
    meta=[]; begin=time.monotonic()
    with mj.Renderer(m,h,w,max_geom=2400) as renderer:
        for j in (args.frame if args.frame else range(round(args.fps*args.duration)+1)):
            i=int(np.argmin(abs(t-j/args.fps)))
            assert abs(t[i]-j/args.fps)<=.0011
            for key in ['part','platen']:d.mocap_pos[body_ids[key],:2]=center[i]
            d.mocap_quat[body_ids['part']]=[np.cos(angle[i]/2),0.,0.,np.sin(angle[i]/2)]
            d.mocap_pos[body_ids['spot'],:2]=tip[i]
            if args.close:
                if args.follow: m.cam_pos[0,:2]=center[i]
            else:
                d.mocap_pos[body_ids['bridge'],1]=tip[i,1]
                d.mocap_pos[body_ids['sensor'],:2]=tip[i]
            mj.mj_forward(m,d)
            points=center[i]+np.cos(angle[i])*local+np.sin(angle[i])*np.stack([-local[:,1],local[:,0]],axis=1)
            marker_err=float(np.max(np.linalg.norm(d.geom_xpos[marker_ids,:2]-points,axis=1)))
            assert marker_err<1.e-8
            assert np.linalg.norm(d.body('spot').xpos[:2]-tip[i])<1.e-10
            if args.close:
                assert np.max(np.abs(center[i]-d.cam_xpos[0,:2])*[h/w,1])+.040<=span*.0005
            else:
                assert np.linalg.norm(d.body('sensor').xpos[:2]-tip[i])<1.e-10
            renderer.update_scene(d,camera='view')
            frame=Image.fromarray(renderer.render())
            if args.ss>1:frame=frame.resize((args.width,args.height), Image.Resampling.LANCZOS)
            frame.save(args.out/f'{j:04d}.jpg',quality=97,subsampling=0)
            meta.append(dict(frame=j,k=i,time_s=float(t[i]),marker_error_m=marker_err,
                             error_mm=float(1000*np.linalg.norm(tip[i]-center[i])),tol_mm=1000*tol,
                             view_height_mm=span if args.close else None,
                             camera_xy_m=d.cam_xpos[0,:2].tolist()))
    (args.out/'frames.json').write_text(json.dumps(meta))
    print(args.out,len(meta),'frames',round(time.monotonic()-begin,2),'s, maximum marker error (m)',
          max(row['marker_error_m'] for row in meta))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--width',type=int,default=1920)
    ap.add_argument('--height',type=int,default=1080)
    ap.add_argument('--fps',type=int,default=30)
    ap.add_argument('--duration',type=float,default=6.)
    ap.add_argument('--ss',type=int,default=2)
    ap.add_argument('--frame',type=int,nargs='+')
    ap.add_argument('--close',action='store_true')
    ap.add_argument('--follow',action='store_true')
    ap.add_argument('--span-mm',type=float)
    render(ap.parse_args())
