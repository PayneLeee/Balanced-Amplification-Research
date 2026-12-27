"""Physical-state replay for a conveyor-mounted rotary flange and Panda sprayer.
The texture is sampled from the supplied cumulative film map in the part frame.
The visible aerosol is illustrative. It never contributes to the map or scores.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import time
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

ASSETS=Path(os.environ.get('ROBOSUITE_ASSETS',Path(__file__).resolve().parents[3]/'physics/_setup/lib/robosuite/models/assets'))
SIZE=512

def vec(a):
    return ' '.join(str(float(x)) for x in a)

def mm(a):
    return vec(.001*np.asarray(a))

def add(r,k,**kw):
    return ET.SubElement(r,k,{a:str(b) for a,b in kw.items()})

def geom(p,kind,mat,xyz,dims,**kw):
    return add(p,'geom',type=kind,pos=mm(xyz),size=mm(dims),material=mat,contype=0,conaffinity=0,**kw)

def box(p,mat,x,y,z,w,d,h,**kw):
    return geom(p,'box',mat,(x,y,z),(w*.5,d*.5,h*.5),**kw)

def cyl(p,mat,x,y,z,r,h,**kw):
    return geom(p,'cylinder',mat,(x,y,z),(r,h*.5),**kw)

def rod(p,mat,a,b,r):
    return add(p,'geom',type='cylinder',material=mat,fromto=mm([*a,*b]),size=r*.001,contype=0,conaffinity=0)

def bolt(p,x,y,z,r,mat='chrome'):
    cyl(p,mat,x,y,z+.21,r,.42)
    cyl(p,'black',x,y,z+.44,r*.47,.10)
    box(p,mat,x,y,z+.54,r*.86,r*.2,.1,euler='0 0 .81')

def turned(asset,body,name,mat,path,z=0,uv=False,n=128,**kw):
    """Revolve a counter-clockwise (radius, height) cross section in mm."""
    vs=[];tex=[];faces=[];l=len(path)
    for j in range(n):
        theta=2*np.pi*j/n
        for r,h in path:
            x=r*np.cos(theta);y=r*np.sin(theta)
            vs.extend([x,y,h])
            if uv:tex.extend([.5+x/124.,.5+y/124.])
        for k in range(l):
            a=l*j+k;b=l*j+(k+1)%l;c=(b+l)%(n*l);d=(a+l)%(n*l)
            faces.extend([a,d,c,a,c,b])
    attr=dict(texcoord=vec(tex)) if uv else {}
    add(asset,'mesh',name=name,vertex=mm(vs),face=' '.join(map(str,faces)),**attr)
    add(body,'geom',name=name,type='mesh',pos=mm([0,0,z]),mesh=name,material=mat,
        contype=0,conaffinity=0,**kw)

def ring(asset,body,name,mat,inner,outer,z,h,**kw):
    turned(asset,body,name,mat,[(inner,0),(outer,0),(outer,h),(inner,h)],z,**kw)


def build(w,h,view,local=None):
    folder=ASSETS/'robots/panda'
    root=ET.parse(folder/'robot.xml').getroot()
    add(root,'compiler',angle='radian')
    for mesh in root.iter('mesh'):
        mesh.set('file',str(folder/mesh.get('file')))
    for b in root.iter('body'):
        for g in list(b.findall('geom')):
            if g.get('group','0')=='0':b.remove(g)
    asset=root.find('asset');world=root.find('worldbody')
    for m in root.iter('material'):
        v=float(m.get('rgba','1').split()[0])
        v=.084 if v<.55 else .842
        m.set('rgba',f'{v} {v} {v} 1')
        m.set('specular','.31');m.set('shininess','.53')
    def mat(name,rgb,em=.035,sp=.34,sh=.56,alpha=1.,**kw):
        if isinstance(rgb,(int,float)):rgb=[rgb]*3
        add(asset,'material',name=name,rgba=vec([*rgb,alpha]),emission=em,specular=sp,shininess=sh,**kw)
    mat('floor',[.042,.044,.050],.06,.11)
    mat('grid',[.081,.084,.089],.1,.05)
    mat('black',[.027,.031,.035],.06,.13)
    mat('gunmetal',[.097,.107,.114],.08,.22)
    mat('plate',[.226,.243,.253],.08,.26)
    mat('steel',[.39,.404,.42],.06,.38)
    mat('nickel',[.58,.593,.6],.08,.48,.67)
    mat('chrome',[.753,.766,.77],.09,.65,.67)
    mat('chalk',.93,.32,.12)
    mat('ceramic',[.86,.864,.87],.11,.42)
    mat('oxblood',[.62,.04,.032],.18,.22)
    mat('brass',[.72,.423,.143],.12,.45)
    mat('copper',[.67,.321,.095],.094,.48,.61)
    add(asset,'texture',name='layer',type='2d',builtin='flat',rgb1='.5 .5 .5',width=SIZE,height=SIZE,nchannel=3)
    mat('coatface',.83,.125,.10,.62,texture='layer',texuniform='false')
    # Conveyor frame and chain seats. Units in the layout below are mm.
    geom(world,'plane','floor',(0,0,-31),(0,0,40))
    for j in range(-16,16):
        box(world,'grid',100*j,0,-30.90,.53,3100,.12)
        box(world,'grid',0,100*j,-30.90,3100,.53,.12)
    cyl(world,'plate',0,0,-16.5,124,29)
    cyl(world,'gunmetal',0,0,-1.65,115,3.7)
    for i in range(8):
        t=i*.25*np.pi
        bolt(world,110*np.cos(t),110*np.sin(t),.2,4.1)
    x0=440
    box(world,'black',x0,0,-7,208,792,27)
    chain=add(world,'body',name='chain_links',mocap='true')
    for sign in [-1,1]:
        x=x0+sign*99
        box(world,'gunmetal',x,0,1,26,820,52)
        box(world,'steel',x,0,15.2,26.6,819,3)
        box(world,'plate',x,0,28,26,820,4)
        box(world,'black',x,0,30.5,16,814,2)
        box(world,'nickel',x+7*sign,0,32,3.4,808,2.5)
        box(world,'nickel',x-7*sign,0,32,3.4,808,2.5)
        for j in range(-24,25):
            y=16*j
            box(chain,'steel',x,y,31.68,9,15.2,1.6)
            cyl(chain,'black',x,y,32.7,2.33,.7)
            cyl(chain,'nickel',x,y,33.11,1.2,.19)
            if j%5==0:
                box(world,'chalk',x+sign*11,y,30.25,2.1,6.8,.26)
        for side in [-1,1]:
            y=side*393
            box(world,'plate',x,y,-28,31,34,6)
            box(world,'black',x,y,-22,28,31,6.3)
            box(world,'gunmetal',x,y,36,26,34,6)
            box(world,'oxblood',x,y,39.2,26,8,.7)
            for i in [-1,1]:
                bolt(world,x,y+i*8,39,2)
        for y in [-280,-90,90,280]:
            box(world,'black',x+sign*13.5,y,5,2,18,32)
            rod(world,'nickel',(x+sign*14,y,7),(x+sign*15.6,y,7),3.5)
    for j in range(-13,14):
        y=j*29
        rod(world,'plate',(x0-86,y,18),(x0+86,y,18),12)
        rod(world,'steel',(x0-75,y,18),(x0+75,y,18),12.1)
        for sign in [-1,1]:
            x=x0+sign*76
            rod(world,'black',(x,y,18),(x+sign*2.5,y,18),12.22)
    for sign in [-1,1]:
        box(world,'gunmetal',x0,sign*399,18,174,18,25)
        box(world,'steel',x0,sign*399,30.8,174,16,2)
        for x in [-73,73]:
            bolt(world,x0+x,sign*399,31.8,2.5)

    # The pallet translates; only the spindle and flange rotate.
    base=add(world,'body',name='carrier',mocap='true')
    box(base,'plate',0,0,38,212,133,9.7)
    box(base,'nickel',0,0,43.15,208,131,1.2)
    box(base,'black',0,0,45,192,139,4)
    box(base,'gunmetal',0,0,50,180,145,7)
    box(base,'plate',0,0,53.5,178,143,1)
    for sign in [-1,1]:
        box(base,'black',sign*82,0,54.18,1.2,106,.4)
        box(base,'steel',sign*75,0,54.5,4.1,96,1.)
        for side in [-1,1]:
            x=sign*77;y=side*59
            cyl(base,'black',x,y,54.4,5.3,.8)
            bolt(base,x,y,54.8,3.8)
        box(base,'oxblood',sign*101,0,43.94,5,28,.34)
    cyl(base,'black',0,0,56,69,4)
    cyl(base,'nickel',0,0,59,68,2)
    cyl(base,'gunmetal',0,0,63,65,6.7)
    cyl(base,'plate',0,0,66.8,65,1.2)
    cyl(base,'black',0,0,68.8,62.8,3)
    for j in range(12):
        th=np.pi*j/6
        bolt(base,64.9*np.cos(th),64.9*np.sin(th),67.4,1.6)
    plate=add(world,'body',name='flange',mocap='true')
    cyl(plate,'plate',0,0,73.2,61,5)
    cyl(plate,'black',0,0,76.9,59,3)
    cyl(plate,'steel',0,0,79,57,2)
    ring(asset,plate,'rotor','gunmetal',19,55,80,4.8)
    cyl(plate,'black',0,0,80.12,17,.24)
    cyl(plate,'plate',0,0,80.4,6,.25)
    # Hollow, chamfered metal workpiece. Physical top is z=100 mm.
    turned(asset,plate,'wall','nickel',[(17,0),(59.,0),(60,1),(60,13.6),
                                        (59.35,14.4),(17.62,14.4),(17,13.65)],84.8)
    ring(asset,plate,'groove','plate',59.96,60.03,90,1.4)
    ring(asset,plate,'surface','coatface',17.62,59.35,99.2,.80,uv=True,n=192)
    ring(asset,plate,'inner_cut','chrome',17.72,18.07,100.05,.09)
    ring(asset,plate,'outer_cut','chrome',58.7,59.2,100.05,.09)
    for i,r in enumerate([33.,49.]):
        ring(asset,plate,'border_'+str(i),'gunmetal',r-.64,r+.64,100.04,.08)
        ring(asset,plate,'line_'+str(i),'chalk',r-.31,r+.31,100.13,.067)
    # Machining pattern in workpiece coordinates. The unmarked pilot data
    # precede the synthetic camera, so display eight standard holes there.
    if local is None:
        theta=np.arange(8)*np.pi/4
        local=.054*np.column_stack([np.cos(theta),np.sin(theta)])
    for i,(x,y) in enumerate(local*1000):
        if i<8:
            cyl(plate,'chrome',x,y,100.10,3.65,.2)
            cyl(plate,'gunmetal',x,y,100.25,3.15,.15,name=f'mark{i}')
            cyl(plate,'black',x+.27,y,100.39,2.81,.15)
        else:
            cyl(plate,'chrome',x,y,100.10,1.84,.2)
            cyl(plate,'black',x,y,100.25,1.60,.15,name=f'mark{i}')
    # Orientation marker on the outside wall at local +x.
    box(plate,'black',60,0,93,.5,6,10.4)
    box(plate,'oxblood',60.35,0,93,.36,3,9.8)

    hand=root.find('.//body[@name="right_hand"]')
    # Body of a noncontact spray head with metal air cap.
    for ma,r,start,end in [('black',39,-8,8),('nickel',35,8,15),('gunmetal',28,15,36),
                           ('oxblood',28.6,20,26),('black',20,36,43),('steel',19,43,47),
                           ('ceramic',17,47,84),('gunmetal',17.7,51,54),('black',17.7,78,81),
                           ('nickel',17,84,92),('brass',15.5,92,99),('black',15.5,99,111),
                           ('gunmetal',13,111,118),('brass',12,118,124),('plate',11,124,131),
                           ('nickel',10.2,131,136),('brass',6.1,136,141),('copper',3.45,141,145)]:
        cyl(hand,ma,0,0,(start+end)/2,r,end-start)
    for i in range(22):
        a=i*np.pi/11
        cyl(hand,'plate',15.42*np.cos(a),15.42*np.sin(a),105,.84,10)
    for side in [-1,1]:
        box(hand,'brass',8.85*side,0,138,3.2,5.4,6.45)
    add(hand,'site',name='tip_exact',pos='0 0 .145',size='.00001',rgba='0 0 0 0')
    # Spray shell opacity can be toggled in the scene from the recorded valve state.
    for j,(r,alpha) in enumerate([(5.8,.082),(10.5,.071),(15,.051),(21,.038)]):
        nm=f'mist{j}'
        mat(nm,[1.,.79,.54],.16,.035,.4,alpha)
        turned(asset,hand,nm,nm,[(.075,.05),(1.15,.05),(r,149.25),(.075,149.25)],145,n=24)
    # Broad fill keeps the thin translucent aerosol from casting an opaque
    # hard shadow across the target band in MuJoCo's fixed-pipeline renderer.
    for cast,intensity in [('true',.132),('false',.398)]:
        add(world,'light',type='spot',pos='.29 -.86 1.34',dir='.03 .69 -1',cutoff='37',
            attenuation='1 0 0',exponent=1,castshadow=cast,diffuse=vec([intensity]*3),
            specular=vec([intensity*.96]*3))
    add(world,'light',type='directional',pos='.9 .82 .8',dir='-.65 -.75 -.73',
        castshadow='false',diffuse='.358 .358 .358',specular='.43 .43 .43')
    add(world,'light',type='directional',pos='-.5 .3 .72',dir='.79 -.36 -.62',
        castshadow='false',diffuse='.33 .33 .33',specular='.53 .53 .53')
    vis=add(root,'visual')
    add(vis,'global',offwidth=w,offheight=h)
    add(vis,'quality',offsamples=4,shadowsize=4096,numslices=56)
    add(vis,'map',znear='.02',zfar=9,shadowscale=1.02)
    add(vis,'headlight',ambient='.219 .219 .219',diffuse='.16 .16 .16',specular='.04 .04 .04')
    if view=='map':
        for g in root.find('.//body[@name="right_hand"]').iter('geom'):
            g.set('group','5')
        add(world,'camera',name='observer',pos='.44 0 .47',orthographic='true',fovy=.145)
    else:
        if view=='close':
            center=np.array([.46,0.,.178]);delta=np.array([.55,-.405,.63]);span=max(.295,.355*h/w)
        else:
            center=np.array([.23,0.,.225]);delta=np.array([1.31,-1.64,1.20]);span=max(1.23,1.35*h/w)
        z=delta/np.linalg.norm(delta)
        x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x)
        y=np.cross(z,x)
        fov=np.degrees(2*np.arctan(span/2/np.linalg.norm(delta)))
        add(world,'camera',name='observer',pos=vec(center+delta),xyaxes=vec([*x,*y]),fovy=fov)
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))

class Coat:
    """Project the polar thickness mesh at cell centres onto the flange's UV grid."""
    def __init__(self,m):
        self.model=m
        self.id=m.texture('layer').id
        self.tex=m.tex_data[m.tex_adr[self.id]:][:SIZE*SIZE*3].reshape(SIZE,SIZE,3)
        axis=(np.arange(SIZE)+.5-SIZE*.5)*(124./SIZE)
        x,y=np.meshgrid(axis,axis)
        radius=np.hypot(x,y)
        theta=np.arctan2(y,x)%(np.pi*2)
        self.sample=(np.clip(radius/.75-.5,0,79),theta/(np.pi/90)+.5)
        # Brushed metal and a visible machining boundary 33 to 49 mm.
        grain=2.3*np.sin(radius*5.2)+1.2*np.sin(radius*9.8)
        raw=np.where((radius>=33)&(radius<=49),109.,152.)
        self.bare=(raw+grain)[...,None]+np.array([-5.,0.,3.])
        self.pigment=np.array([179.,94.,31.])+grain[...,None]
    def upload(self,renderer,field):
        assert field.shape==(80,180)
        # Wrap the two neighbouring sectors around zero before interpolation.
        wrapped=np.concatenate([field[:,-1:],field,field[:,:1]],axis=1)
        dose=map_coordinates(wrapped,self.sample,order=1,mode='nearest')
        coverage=1.-np.exp(-1.85*np.maximum(dose,0.))
        self.tex[:]=self.bare+coverage[...,None]*(self.pigment-self.bare)
        mj.mjr_uploadTexture(self.model,renderer._mjr_context,self.id)


class Aerosol:
    """Illustrative spray stalk and particles aligned with the measured tool axis."""
    def __init__(self):
        rng=np.random.default_rng(17559)
        count=300
        self.phase=rng.uniform(0,1,count)
        self.speed=rng.uniform(5,9,count)
        self.radial=np.clip(rng.standard_normal((count,2)),-2.55,2.55)
        self.r=rng.uniform(.00012,.00025,count)
        self.rgba=np.tile(np.array([1.,.814,.601,.45],np.float32),(count,1))
        self.rgba[:,3]=rng.uniform(.16,.47,count)
    def apply(self,scene,tip,R,t):
        u=(self.phase+t*self.speed)%1.
        axis=R[:,2]
        distance=(.1-tip[2])/axis[2]
        axis_l=np.column_stack((self.radial*.0105, np.full(len(u),distance)))@R.T
        points=tip+axis_l*u[:,None]
        for k,p in enumerate(points):
            if p[2]<=.101: continue
            g=scene.geoms[scene.ngeom]
            mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),p,np.eye(3).ravel(),self.rgba[k])
            mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,self.r[k],p,p+.007*axis_l[k])
            g.emission=.19
            scene.ngeom+=1


def render(args):
    with np.load(args.src) as a:
        t=a['t'].reshape(-1);q=a['q'];tip=a['tip'];center=a['center']
        angle=a['angle'].reshape(-1);spray=a['spray'].reshape(-1)
        ft=a['ft'].reshape(-1);coat=a['coat']
        chain=a['chain'] if 'chain' in a else center
        hits=a['hit'] if 'hit' in a else None
        local=a['local'] if 'local' in a and a['local'].shape==(24,2) else None
    if local is not None:
        assert np.max(abs(np.linalg.norm(local[:8],axis=1)-.054))<.0005
    assert np.all(np.diff(t)>0) and len(t)==len(q)==len(tip)==len(center)==len(angle)==len(spray)
    assert coat.shape==(len(ft),80,180) and np.all(np.isfinite(coat))
    assert abs(ft[0])<=.0011 and np.max(np.abs(ft-np.arange(len(ft))/args.fps))<.0011
    assert np.min(coat)>=-1e-6 and np.min(np.diff(coat,axis=0))>=-1e-6
    view='map' if args.map else 'close' if args.close else 'wide'
    w,h=args.width*args.ss,args.height*args.ss
    m=build(w,h,view,local);d=mj.MjData(m)
    coat_tex=Coat(m);mist=Aerosol()
    args.out.mkdir(parents=True,exist_ok=True)
    meta=[];begin=time.monotonic()
    carrier=int(m.body('carrier').mocapid[0]);part=int(m.body('flange').mocapid[0])
    belt=int(m.body('chain_links').mocapid[0])
    fog=[m.geom(f'mist{j}').id for j in range(4)]
    marks=[m.geom(f'mark{j}').id for j in range(24 if local is not None else 8)]
    cam_orig=m.cam_pos[0].copy()
    with mj.Renderer(m,h,w,max_geom=2600) as renderer:
        for i in (args.frame if args.frame else range(len(ft))):
            k=int(np.argmin(np.abs(t-ft[i])))
            assert abs(t[k]-ft[i])<=.0011
            d.qpos[:]=q[k]
            d.mocap_pos[carrier,:2]=chain[k,:2]
            d.mocap_pos[belt,1]=(chain[k,1]+.008)%.016-.008
            d.mocap_pos[part,:2]=center[k,:2]
            d.mocap_quat[part]=[np.cos(angle[k]/2),0.,0.,np.sin(angle[k]/2)]
            if view!='wide':
                m.cam_pos[0,:2]=cam_orig[:2]+center[k,:2]-[.44,0.]
            m.geom_group[fog]=0 if spray[k] and view!='map' else 5
            mj.mj_forward(m,d)
            p=d.site('tip_exact').xpos.copy(); R=d.site('tip_exact').xmat.reshape(3,3)
            err=np.linalg.norm(p-tip[k]);assert err<1.e-7,err
            hit=p[:2]+R[:2,2]*(.1-p[2])/R[2,2]
            if hits is not None:assert np.linalg.norm(hit-hits[k,:2])<1.e-7
            marker_err=None
            if local is not None:
                points=center[k,:2]+np.cos(angle[k])*local+np.sin(angle[k])*np.stack([-local[:,1],local[:,0]],axis=1)
                marker_err=float(np.max(np.linalg.norm(d.geom_xpos[marks,:2]-points,axis=1)))
                assert marker_err<1.e-8
            coat_tex.upload(renderer,coat[i])
            renderer.update_scene(d,camera='observer')
            if spray[k] and view!='map':mist.apply(renderer.scene,p,R,t[k])
            out=Image.fromarray(renderer.render())
            if args.ss>1:out=out.resize((args.width,args.height),Image.Resampling.LANCZOS)
            out.save(args.out/f'{i:04d}.jpg',quality=97,subsampling=0)
            meta.append(dict(frame=int(i),k=k,time_s=float(t[k]),coat_s=float(ft[i]),fk_m=float(err),
                             center_m=center[k,:2].tolist(),angle_rad=float(angle[k]),spray=bool(spray[k]),
                             hit_m=hit.tolist(),mean_layer=float(np.mean(coat[i])),
                             n_marks=len(marks),marker_err_m=marker_err))
    (args.out/'frames.json').write_text(json.dumps(meta))
    print(args.out,len(meta),'frames',round(time.monotonic()-begin,2),'seconds',
          'max FK deviation (m)',max(o['fk_m']for o in meta))


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--src',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--width',type=int,default=1920)
    ap.add_argument('--height',type=int,default=1080)
    ap.add_argument('--fps',type=int,default=30)
    ap.add_argument('--ss',type=int,default=2)
    ap.add_argument('--frame',type=int,nargs='+')
    ap.add_argument('--close',action='store_true')
    ap.add_argument('--map',action='store_true')
    render(ap.parse_args())
