"""Offline Panda scene. No control or deposition feedback is performed here.
The trace is stored in workpiece coordinates. Its width and color are display
annotations, not a fluid model or measured physical bead dimensions."""
from pathlib import Path
import argparse, json, time, os
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from PIL import Image

ASSETS=Path(os.environ.get('ROBOSUITE_ASSETS',Path(__file__).resolve().parents[2]/'physics/_setup/lib/robosuite/models/assets'))
def vec(a):return ' '.join(str(float(x)) for x in a)
def add(r,k,**kw):return ET.SubElement(r,k,{a:str(b) for a,b in kw.items()})
def geom(b,typ,pos,size,material,**kw):
    return add(b,'geom',type=typ,pos=vec(pos),size=vec(size),material=material,contype=0,conaffinity=0,**kw)
def box(b,mat,x,y,z,a,d,h,**kw):return geom(b,'box',(x,y,z),(a*.5,d*.5,h*.5),mat,**kw)
def cyl(b,mat,x,y,z,r,h):return geom(b,'cylinder',(x,y,z),(r,h*.5),mat)
def scene(w,h,close,tol):
    folder=ASSETS/'robots/panda'
    root=ET.parse(folder/'robot.xml').getroot()
    add(root,'compiler',angle='radian')
    for mesh in root.iter('mesh'):mesh.set('file',str(folder/mesh.get('file')))
    for b in root.iter('body'):
        for g in list(b.findall('geom')):
            if g.get('group','0')=='0':b.remove(g)
    asset=root.find('asset');world=root.find('worldbody')
    for mat in root.iter('material'):
        v=float(mat.get('rgba','1').split()[0])
        v=.094 if v<.55 else .858
        mat.set('rgba',f'{v} {v} {v} 1')
        mat.set('specular','.35');mat.set('shininess','.56')
    def mat(n,rgb,em=.04,sp=.33,sh=.64):
        add(asset,'material',name=n,rgba=vec([*rgb,1]),emission=em,specular=sp,shininess=sh)
    mat('gunmetal',[.13,.14,.15])
    mat('plate',[.34,.36,.37],.09,.27)
    mat('black',[.034,.038,.042],.06,.19)
    mat('bench',[.049,.055,.064],.09,.08)
    mat('ruler',[.105,.111,.119],.1,.05)
    mat('aluminum',[.61,.62,.64],.13,.5)
    mat('nozzle',[.83,.85,.86],.10,.71)
    mat('white',[.92,.92,.92],.38,.09)
    mat('crimson',[.75,.043,.029],.21,.37)
    # Workbench and base
    geom(world,'plane',(0,0,-.012),(0,0,.1),'bench')
    for i in range(-10,15):
        box(world,'ruler',.1*i,0,-.01195,.00055,2,.0001)
        box(world,'ruler',.3,.1*i,-.01195,2,.00055,.0001)
    cyl(world,'gunmetal',0,0,-.006,.125,.012);cyl(world,'black',0,0,-.002,.112,.01)
    for j in range(6):
        th=j*np.pi/3
        cyl(world,'aluminum',.113*np.cos(th),.113*np.sin(th),.0001,.004,.0015)
    # Cross-slide including linear rails, carriage and adjustable hard stops
    box(world,'gunmetal',.49,0,.004,.316,.432,.032)
    box(world,'black',.49,0,.022,.302,.416,.011)
    box(world,'plate',.49,0,.028,.038,.409,.004)
    for s in [-1,1]:
        x=.49+s*.096
        box(world,'gunmetal',x,0,.033,.041,.408,.014)
        box(world,'aluminum',x,0,.042,.023,.409,.011)
        box(world,'black',.49+s*.146,0,.03,.013,.425,.012)
        box(world,'aluminum',.49+s*.146,0,.037,.006,.420,.002)
        box(world,'gunmetal',.49,s*.206,.035,.307,.017,.038)
        box(world,'plate',.49,s*.206,.055,.302,.014,.003)
        for r in [-1,1]:
            box(world,'crimson',.49+r*.096,s*.206,.057,.032,.014,.002)
            cyl(world,'black',.49+r*.14,s*.206,.057,.0035,.002)
        for i in range(-6,7):
            cyl(world,'black',x,i*.03,.0475,.0018,.0003)
    part=add(world,'body',name='panel',mocap='true',pos='.49 0 0')
    for s in [-1,1]:
        box(part,'gunmetal',s*.096,0,.055,.049,.115,.016)
        box(part,'aluminum',s*.096,0,.064,.048,.114,.003)
    box(part,'gunmetal',0,0,.071,.280,.157,.016)
    box(part,'aluminum',0,0,.079,.278,.155,.002)
    box(part,'black',0,0,.083,.268,.144,.007)
    box(part,'aluminum',0,0,.089,.260,.135,.007)
    box(part,'plate',0,0,.0955,.259,.134,.009)
    for s in [-1,1]:
        for r in [-1,1]:
            x=s*.115;y=r*.052
            cyl(part,'black',x,y,.1001,.0042,.00035)
            cyl(part,'aluminum',x,y,.1004,.0033,.00048)
            geom(part,'box',(x,y,.10065),(.0024,.00055,.00018),'black',euler='0 0 .77')
        box(part,'gunmetal',0,.052*s,.1001,.181,.001,.0002)
        for i in range(-9,10):
            half=.005 if i%3==0 else .0023
            box(part,'aluminum',i*.01,s*(.052-half*.5),.1001,.00056,half,.00022)
    # Registration mark, and fiducials at the ends of the desired strip
    x=-.113
    box(part,'white',x,0,.10011,.019,.019,.00022)
    box(part,'black',x,0,.1003,.016,.016,.00024)
    # Same 6x6 binary pattern as sensor.py. Camera image +x is world +Y.
    pattern=('110011','101110','010101','111001','100110','011100')
    for j,row in enumerate(pattern):
        for l,bit in enumerate(row):
            if bit=='1': box(part,'white',x+.002*(j-2.5),.002*(l-2.5),.10047,.002,.002,.0002)
    box(part,'black',0,0,.1001,.1805,2*tol+.0024,.0002)
    box(part,'white',0,0,.1003,.18,2*tol,.00027)
    for s in [-1,1]:
        box(part,'white',.09*s,0,.10039,.00085,.018,.00025)
    hand=root.find('.//body[@name="right_hand"]')
    for ma,j,z0,z1 in [('black',39,-7,8),('aluminum',35,8,15),('gunmetal',28,15,37),
                       ('crimson',28.6,21,27),('black',18,37,44),('nozzle',16,44,99),
                       ('gunmetal',17,51,54),('gunmetal',17,90,94),('black',14,99,107),
                       ('crimson',12,107,112),('aluminum',9,112,118),('nozzle',6,118,124),
                       ('gunmetal',3.1,124,130),('nozzle',1.25,130,145)]:
        cyl(hand,ma,0,0,(z0+z1)*.0005,j*.001,(z1-z0)*.001)
    add(hand,'site',name='tip_exact',pos='0 0 .145',size='.00001',rgba='0 0 0 0')
    add(world,'light',pos='.22 -.8 1.06',dir='.16 .8 -.92',directional='false',cutoff='34',attenuation='1 0 0',exponent=1,castshadow='true',diffuse='.48 .49 .50',specular='.56 .56 .56')
    add(world,'light',pos='1.0 .73 1',dir='-.48 -.8 -.66',directional='true',castshadow='false',diffuse='.4 .4 .4',specular='.48 .48 .48')
    add(world,'light',pos='-.5 .4 .7',dir='.8 -.34 -.41',directional='true',castshadow='false',diffuse='.31 .31 .31',specular='.32 .32 .32')
    vis=add(root,'visual')
    add(vis,'global',offwidth=w,offheight=h)
    add(vis,'quality',offsamples=4,shadowsize=(4096 if close else 2048),numslices=48)
    add(vis,'map',znear='.0025',zfar=14,shadowscale=1.02)
    add(vis,'headlight',ambient='.24 .24 .24',diffuse='.17 .17 .17',specular='.06 .06 .06')
    if close:
        look=np.array([.49,0,.120]); offset=np.array([.0,-.85,.664]); size=max(.211,.303*h/w)
    else:
        look=np.array([.266,0,.283]); offset=np.array([1.04,-1.59,1.02]); size=max(1.018,1.08*h/w)
    z=offset/np.linalg.norm(offset)
    x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x)
    y=np.cross(z,x)
    fov=np.degrees(2*np.arctan(size/2/np.linalg.norm(offset)))
    add(world,'camera',name='observer',pos=vec(look+offset),xyaxes=vec([*x,*y]),fovy=fov)
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))

def beadseg(sc,a,b,width):
    if np.linalg.norm(a-b)<1.e-10:return
    g=sc.geoms[sc.ngeom]
    mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),a,np.eye(3).ravel(),np.array([.82,.039,.026,1.],dtype=np.float32))
    mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,width,a,b)
    g.emission=.22;g.specular=.21;g.shininess=.42
    sc.ngeom+=1

def trace(tip, board_y, start, stop):
    # Plot only past tip positions, transformed to the current plate frame.
    # Keep both end samples. Limit lateral interpolation error to 2 microns.
    p = tip[start:stop+1].copy()
    p[:, 1] += board_y[stop] - board_y[start:stop+1]
    p[:, 2] = .10072
    if len(p) > 1 and np.all(np.diff(p[:, 0]) > 0):
        for step in (6, 5, 4, 3, 2):
            path = p[np.r_[0:len(p)-1:step, len(p)-1]]
            err = abs(p[:, 1]-np.interp(p[:, 0], path[:, 0], path[:, 1])).max()
            if err <= 2e-6:
                return path, float(err)
    return p, 0.

def run(args):
    a=np.load(args.src);t=a['t'].reshape(-1);q=a['q'];tip=a['tip'];y=a['board_y'].reshape(-1)
    assert np.all(np.diff(t)>0) and args.tol_mm > 0
    first = int(np.searchsorted(t, -1e-8))
    assert len(t)==len(q)==len(tip)==len(y)
    w,h=args.width*args.ss,args.height*args.ss
    m=scene(w,h,args.close,args.tol_mm*.001)
    d=mj.MjData(m)
    args.out.mkdir(exist_ok=True,parents=True)
    meta=[];n=round(args.fps*args.duration);begin=time.monotonic()
    with mj.Renderer(m,h,w,max_geom=4800) as r:
        for i in range(n) if args.frame is None else [args.frame]:
            k=np.argmin(abs(t-i/args.fps))
            assert k>=first and abs(t[k]-i/args.fps)<=.0011
            d.qpos[:]=q[k];d.mocap_pos[0]=[.49,y[k],0]
            mj.mj_forward(m,d)
            err=np.linalg.norm(d.site('tip_exact').xpos-tip[k]);assert err<.00025,err
            r.update_scene(d,camera='observer')
            coords, path_err = trace(tip, y, first, k)
            rad=.00068
            for p1,p2 in zip(coords[:-1],coords[1:]):beadseg(r.scene,p1,p2,rad)
            if len(coords):beadseg(r.scene,coords[-1],tip[k],rad*.72)
            img=Image.fromarray(r.render())
            if args.ss>1:
                img=img.resize((args.width,args.height),Image.Resampling.LANCZOS)
            meta.append(dict(frame=i,k=int(k),time_s=float(t[k]),fk_m=float(err),
                             interpolation_m=path_err,segments=int(len(coords))))
            img.save(args.out/f'{i:04}.jpg',quality=97,subsampling=0)
    (args.out/'frames.json').write_text(json.dumps(meta))
    print(args.out,len(meta),'frames',round(time.monotonic()-begin,2),'seconds',
          'max FK deviation (m)',max(o['fk_m']for o in meta),
          'max lateral interpolation error (m)',max(o['interpolation_m'] for o in meta))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--src',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--width',type=int,default=1280)
    ap.add_argument('--height',type=int,default=720)
    ap.add_argument('--ss',type=int,default=2,choices=[1,2,3],help='Supersample factor')
    ap.add_argument('--fps',type=int,default=30)
    ap.add_argument('--duration',type=float,default=6.)
    ap.add_argument('--frame',type=int)
    ap.add_argument('--close',action='store_true')
    ap.add_argument('--tol-mm',type=float,default=1.5)
    run(ap.parse_args())
