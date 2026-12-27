"""Image-only observations of a translating and rotating machined flange.

Only the renderer sees the simulated pose and material pattern. FrameReader
takes one uint8 image at a time. No ground truth, hidden fiducial locations,
known angular speed or future images enter its measurement.
"""
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

PX_MM=2.0
WIDTH,HEIGHT=640,1280
X0=440.0
N_HOLES=8
N_MARKS=16
N_POINTS=N_HOLES+N_MARKS
FRAME_CENTER=np.array([WIDTH/2,HEIGHT/2])
TOP_LEFT=np.array([X0,0.0])
CANVAS_SCALE=8.0
HALF=64.0
SIDE=int(2*HALF*PX_MM)
ANGLE_LIMIT=np.deg2rad(41.)
BASIS=np.array([1.,-1.])
READ_NOISE_SIGMA=2.0
DEFAULT_JITTER_MM=.10

def _pattern(rng):
    """A nominal machined part. Feature centres are not passed to FrameReader."""
    holes=np.arange(N_HOLES)*np.pi/4
    start=rng.uniform(0,2*np.pi)
    holes=54.0*np.c_[np.cos(holes+start),np.sin(holes+start)]
    # Thin dark engraving marks inside the flange and between the outer bolts.
    # No antipodal pairing, centring of the point set, or sorting by its residual.
    out=[tuple(q) for q in holes];dims=[3.15]*8
    for inner in [True]*10+[False]*6:
        for _ in range(1000):
            angle=rng.uniform(0,2*np.pi)
            low,high=(21.5,28.6) if inner else (52.3,55.1)
            r=rng.uniform(low,high)
            p=r*np.array([np.cos(angle),np.sin(angle)])
            margin=np.linalg.norm(np.asarray(out)-p,axis=1)-np.asarray(dims)
            if np.min(margin)>4.15:break
        else:raise RuntimeError('not enough room for simulated punch marks')
        out.append(tuple(p));dims.append(rng.uniform(1.45,1.78))
    return np.array(out),np.array(dims)

def _manufacture(rng):
    n=int(2*HALF*CANVAS_SCALE)
    coord=(np.arange(n,dtype=np.float32)-n/2)/CANVAS_SCALE
    x=coord[None,:];y=-coord[:,None]
    radius=np.hypot(x,y)
    theta=np.arctan2(y,x)
    # Local brightness stays on the light side of the segmentation threshold.
    texture=178+7*np.cos(10*radius+.08*theta)+3*np.sin(22*radius)+4*np.sin(8*theta)
    texture+=rng.normal(0,3,texture.shape).astype('f')
    for _ in range(40):
        ang=rng.uniform(-np.pi,np.pi);a=rng.uniform(20,57)
        p=np.array([np.cos(ang),-np.sin(ang)])*a
        q=p+rng.uniform(-8,8,2)
        cv.line(texture,tuple(np.rint(p*CANVAS_SCALE+n/2).astype(int)),
                tuple(np.rint(q*CANVAS_SCALE+n/2).astype(int)),rng.uniform(142,210),1,cv.LINE_AA)
    for r,v,w in [(59.,206,.3),(58.5,145,.18),(32.4,146,.13),(49.6,150,.13),(17.6,202,.3),(18.0,145,.18)]:
        texture[np.abs(radius-r)<w]=v
    texture[radius>=59.4]=178.
    texture[radius>60]=42.
    texture[radius<17]=29.
    points,dims=_pattern(rng)
    for i,((a,b),r) in enumerate(zip(points,dims)):
        xc,yc=np.rint([a*CANVAS_SCALE+n/2,-b*CANVAS_SCALE+n/2]).astype(int)
        h=int(np.ceil((r+1.25)*CANVAS_SCALE))
        ix,iy=np.s_[xc-h:xc+h+1],np.s_[yc-h:yc+h+1]
        xx=x[:,ix]-a;yy=y[iy,:]-b;d=np.hypot(xx,yy)
        patch=texture[iy,ix]
        if i<N_HOLES:
            rim=np.abs(d-r-.25)<.40
            patch[rim]=(175+44*np.cos(np.arctan2(yy,xx)-.6))[rim]
            patch[d<r]=27.
        else:
            patch[d<r+.24]=195.
            patch[d<r]=rng.uniform(29,48)
    return np.clip(texture,0,255).astype(np.uint8)

class Camera:
    """Renderer with fixed laboratory calibration. World units mm and rad."""
    def __init__(self,seed,jitter_mm=DEFAULT_JITTER_MM):
        self.jitter=float(jitter_mm)
        if not np.isfinite(self.jitter) or self.jitter<0:raise ValueError('bad jitter_mm')
        gr,nr,sr=[np.random.default_rng(s) for s in np.random.SeedSequence([int(seed),140314]).spawn(3)]
        self.face=_manufacture(gr)
        # Correlated low-amplitude conveyor texture and a fixed illumination ramp.
        self.bkg=np.broadcast_to((42+3*np.sin(.13*np.arange(WIDTH))).astype('uint8'),(HEIGHT,WIDTH)).copy()
        self.bkg[:,::86]=51
        self.nrng=nr;self.srng=sr
        self.noise=nr.normal(0,READ_NOISE_SIGMA,(HEIGHT+317,WIDTH+317)).round().astype(np.int16)
        self.light=np.broadcast_to(np.linspace(-3,3,num=SIDE).round().astype(np.int16),(SIDE,SIDE)).copy()
    def frame(self,center_mm,angle):
        center=np.asarray(center_mm,dtype=float)
        j=self.srng.normal(0,self.jitter,size=2)
        target=FRAME_CENTER+(center+j-TOP_LEFT)*PX_MM*BASIS
        left,top=np.rint(target-SIDE/2).astype(int)
        if not (0<=left<=WIDTH-SIDE and 0<=top<=HEIGHT-SIDE):
            raise ValueError('flange outside rectified camera field')
        # Draw a subpixel-aligned 2x image, then area-sample the sensor.
        src=self.face.shape[0]/2
        M=cv.getRotationMatrix2D((src,src),np.degrees(angle),2*PX_MM/CANVAS_SCALE)
        M[:,2]+=2*(target-[left,top])+.5-src
        image=cv.warpAffine(self.face,M,(2*SIDE,2*SIDE),flags=cv.INTER_LINEAR,borderValue=42.)
        image=cv.resize(image,(SIDE,SIDE),interpolation=cv.INTER_AREA)
        image=cv.GaussianBlur(image,(5,5),.66,borderType=cv.BORDER_REPLICATE)
        image=cv.add(image,self.light,dtype=cv.CV_8U)
        raw=self.bkg.copy();raw[top:top+SIDE,left:left+SIDE]=image
        s,t=self.nrng.integers(0,317,2)
        cv.add(raw,self.noise[s:s+HEIGHT,t:t+WIDTH],dst=raw,dtype=cv.CV_8U)
        return raw

def render(center_mm,angle,seed,*,jitter_mm=DEFAULT_JITTER_MM):
    """Yield one complete synthetic image for each pose."""
    c=np.asarray(center_mm,float);a=np.asarray(angle,float)
    if c.ndim!=2 or c.shape[1]!=2 or a.shape!=(len(c),) or len(c)==0 or not np.all(np.isfinite(c)) or not np.all(np.isfinite(a)):
        raise ValueError('Expected nonempty finite arrays (T,2) and (T,).')
    camera=Camera(seed,jitter_mm)
    for p,theta in zip(c,a):yield camera.frame(p,theta)

_phi=np.arange(512)*2*np.pi/512
_D=np.c_[np.cos(_phi),np.sin(_phi)].astype(np.float32)
_r=PX_MM*60.0+np.arange(-3.,3.1,.5,dtype=np.float32)
_radial=_D[:,None,:]*_r[None,:,None]
def _center(img):
    # Find the circular exterior independently of all bolt/mark data.
    mask=cv.threshold(img,105,255,cv.THRESH_BINARY)[1]
    contours=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_NONE)[0]
    if not contours:raise ValueError('no flange contour')
    c=max(contours,key=cv.contourArea)
    if not .95*np.pi*(60*PX_MM)**2<cv.contourArea(c)<1.05*np.pi*(60*PX_MM)**2:
        raise ValueError('incomplete flange contour')
    p=np.asarray(cv.fitEllipse(c)[0],np.float32)
    # Subpixel crossing of a half-contrast isophote around the detected rim.
    samp=cv.remap(img,_radial+p,None,cv.INTER_LINEAR).astype(np.float32)
    edge=np.argmax(samp<108,axis=1)
    if np.any(edge<1):raise ValueError('exterior gradient outside search region')
    ii=np.arange(len(samp));a=samp[ii,edge-1];b=samp[ii,edge]
    r=_r[edge-1]+.5*(a-108)/(a-b)
    xy=p.astype(float)+2*np.mean((r-r.mean())[:,None]*_D,axis=0)
    return xy,float(r.mean()/PX_MM)

def _features(frame,p):
    x,y=np.rint(p).astype(int)-SIDE//2
    roi=frame[y:y+SIDE,x:x+SIDE]
    binary=cv.threshold(roi,100,255,cv.THRESH_BINARY_INV)[1]
    contours=cv.findContours(binary,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
    obs=[];size=[]
    for cnt in contours:
        area=cv.contourArea(cnt)
        if not 11<=area<=160:continue
        u,v,w,h=cv.boundingRect(cnt)
        # Intensity-weighted centroid of a *detected* dark component.
        q=roi[v-1:v+h+1,u-1:u+w+1]
        m=cv.moments(cv.subtract(125,q))
        loc=np.array([x+u-1+m['m10']/m['m00'],y+v-1+m['m01']/m['m00']])
        if 19.*PX_MM<np.linalg.norm(loc-p)<57.2*PX_MM:
            obs.append(loc);size.append(area)
    if len(obs)!=N_POINTS:
        raise ValueError(f'Expected {N_POINTS} visible features, got {len(obs)}')
    ids=np.argsort(size)[::-1]
    if np.sort(size)[-N_HOLES]<70 or np.sort(size)[-N_HOLES-1]>50:raise ValueError('unclear hole/mark size')
    # IDs are arbitrary at the start, first 8 are bolt holes.
    return np.asarray(obs)[ids]

def _rot(theta):
    a,b=np.cos(theta),np.sin(theta)
    return np.array([[a,b],[-b,a]])

def _advance(old,new):
    # Ring of eight bolt holes gives relative angle modulo 45 degrees.
    # Irregular manufacturing marks resolve the sector ambiguity.
    a=np.angle(np.mean(np.exp(8j*np.arctan2(old[:8,1],old[:8,0]))))
    b=np.angle(np.mean(np.exp(8j*np.arctan2(new[:8,1],new[:8,0]))))
    best=None
    for candidate in (b-a)/8+np.arange(-2,3)*np.pi/4:
        if abs(candidate)>ANGLE_LIMIT:continue
        residual=(old@_rot(candidate))[:,None,:]-new[None,:,:]
        cost=np.sum(residual**2,axis=-1)
        cost[:8,8:]+=1.e6;cost[8:,:8]+=1.e6
        row,col=linear_sum_assignment(cost)
        score=float(cost[row,col].mean())
        if best is None or score<best[0]:best=(score,col)
    if best is None:raise RuntimeError('no candidate for angular registration')
    q=new[best[1]]
    s=(old[:,0]*q[:,1]-old[:,1]*q[:,0]).sum()
    t=(old*q).sum()
    theta=np.arctan2(s,t)
    err=np.linalg.norm(old@_rot(theta)-q,axis=1)
    if err.max()>1.0:raise RuntimeError('ambiguous or failed association')
    return best[1],theta,err.max()

class FrameReader:
    """Measurement: calibration, visible size and frame-to-frame geometry only."""
    def __init__(self):
        self.prev_pos=None;self.prev_points=None
    def read(self,frame):
        if frame.dtype!=np.uint8 or frame.shape!=(HEIGHT,WIDTH):raise ValueError('expected uint8 rectified image')
        p,r=_center(frame)
        pos=TOP_LEFT+(p-FRAME_CENTER)*BASIS/PX_MM
        points=TOP_LEFT+(_features(frame,p)-FRAME_CENTER)*BASIS/PX_MM
        if self.prev_points is None:
            theta=0.;err=0.;flow=np.zeros_like(points)
        else:
            col,theta,err=_advance(self.prev_points-self.prev_pos,points-pos)
            points=points[col];flow=points-self.prev_points
        self.prev_pos=pos.copy();self.prev_points=points.copy()
        return pos,flow,points,theta,err,r

def measurements(frames):
    """Image extraction. This interface takes no simulated poses or seed."""
    obs=FrameReader()
    values=[obs.read(image) for image in frames]
    if not values:raise ValueError('no images supplied')
    pos,flow,points,dtheta,rms,radius=[np.array(e) for e in zip(*values)]
    return pos,flow,dict(points_mm=points,relative_angle_rad=dtheta,registration_max_mm=rms,
            radius_mm=radius,bolt_flow_mm=flow[:,:8].copy(),engraving_flow_mm=flow[:,8:].copy(),
            n_points=N_POINTS,px_per_mm=PX_MM)

def measure(center_mm,angle,seed,*,jitter_mm=DEFAULT_JITTER_MM):
    """Return centre [T,2], directly observed point displacements [T,24,2], details.

    Units are mm, radians, 20 Hz. Positive y is above the image centre.
    First displacement is zero. No fitting of the displacements to a uniform ring.
    """
    return measurements(render(center_mm,angle,seed,jitter_mm=jitter_mm))
