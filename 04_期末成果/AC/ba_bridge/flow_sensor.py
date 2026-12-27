"""Local grayscale camera for lateral part compensation.

The camera sees a textured fiducial on the fixture outside the tool path.
The calibrated, rectified image is 128 x 28 mm. World +Y maps to image +x.
Only render() accepts simulator motion; extract() consumes pixels alone.
"""
from __future__ import annotations
import numpy as np
import cv2

MM_PER_PX = .5
HEIGHT, WIDTH = 56, 256
SIZE = 40
TOP, ZERO = (HEIGHT-SIZE)//2, (WIDTH-SIZE)//2
DIRECTIONS = np.column_stack((np.cos(np.arange(16)*np.pi/8),
                              np.sin(np.arange(16)*np.pi/8)))
NOISE_DN = 1.5
BG = 104.

def _pattern():
    # 20 mm high-contrast registration label, with 6x6 interior texture.
    bits = np.array([[1,1,0,0,1,1],
                     [1,0,1,1,1,0],
                     [0,1,0,1,0,1],
                     [1,1,1,0,0,1],
                     [1,0,0,1,1,0],
                     [0,1,1,1,0,0]], dtype=np.float32)
    p = np.pad(np.pad(27+201*bits.repeat(4,0).repeat(4,1),4,constant_values=27),
               3,constant_values=228)
    return cv2.GaussianBlur(np.pad(p,1,constant_values=BG),(5,5),.88,
                            borderType=cv2.BORDER_CONSTANT)

LABEL = _pattern()
REFERENCE = np.rint(LABEL).astype(np.uint8)
# Track salient points in the marker texture rather than the surrounding plate.
_MASK = np.zeros_like(REFERENCE)
_MASK[8:-8,8:-8] = 255
_POINTS = cv2.goodFeaturesToTrack(REFERENCE, 24, .05, 3., mask=_MASK)

def render(y_m,seed,jitter_mm):
    """Synthetic image formation only; no arm, pose or segmentation metadata."""
    y = np.asarray(y_m,dtype=float)
    if y.ndim!=1 or not len(y) or not np.all(np.isfinite(y)):
        raise ValueError('Expected a nonempty 1-D finite trajectory in metres.')
    if jitter_mm < 0 or not np.isfinite(jitter_mm):
        raise ValueError('Camera jitter must be nonnegative.')
    streams = np.random.SeedSequence([int(seed),81403]).spawn(2)
    shake = np.random.default_rng(streams[0]).standard_normal(len(y))
    shifts = (1000*y + shake*jitter_mm)/MM_PER_PX
    noise = np.random.default_rng(streams[1])
    images = noise.standard_normal((len(y),HEIGHT,WIDTH),dtype=np.float32)
    images *= NOISE_DN
    images += BG
    texture = LABEL - BG
    for image,x in zip(images,shifts+ZERO):
        left = int(np.floor(x))
        if not (1<=left<WIDTH-SIZE-1):
            raise ValueError('Fiducial extends beyond the calibrated view.')
        frac = np.float32(x-left)
        strip = image[TOP:TOP+SIZE]
        strip[:,left:left+SIZE] += (1-frac)*texture
        strip[:,left+1:left+SIZE+1] += frac*texture
    return np.rint(images.clip(0,255)).astype(np.uint8)

def extract(frames):
    """Position via template matching; motion via local Lucas–Kanade flow on aligned crops."""
    a=np.asarray(frames)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[1:]!=(HEIGHT,WIDTH):
        raise ValueError('Input must be N x 56 x 256 grayscale uint8 images.')
    n=len(a)
    pos=np.empty(n,float)
    U=np.zeros((n,16),float)
    counts=np.zeros(n,np.int16)
    scores=np.empty(n,float)
    flows=[np.empty((0,2),float)]
    prev=None
    for i,image in enumerate(a):
        strip=image[TOP:TOP+SIZE]
        cc=cv2.matchTemplate(strip,REFERENCE,cv2.TM_CCOEFF_NORMED)[0]
        left=int(cc.argmax())
        scores[i]=cc[left]
        if not (0<left<len(cc)-1 and scores[i]>.8):
            raise ValueError(f'Unreliable registration at frame {i}.')
        l,c,r=cc[left-1:left+2].astype(float)
        sub=.5*(l-r)/(l+r-2*c) if l+r<2*c else 0.
        pos[i]=(left+sub-ZERO)*MM_PER_PX*.001
        patch=strip[:,left:left+SIZE]
        if prev is not None:
            # Coarse shift is measured from the two template peaks. LK solves
            # the residual motion in the two 40x40 pixel neighbourhoods.
            p,ok,err=cv2.calcOpticalFlowPyrLK(prev,patch,_POINTS,None,
                    winSize=(13,13),maxLevel=0,
                    criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,12,.001))
            flow=(p-_POINTS).reshape(-1,2).astype(float)
            valid=(ok[:,0]!=0)&(err[:,0]<30)&np.isfinite(flow).all(1)
            counts[i]=valid.sum()
            if counts[i]<6:
                raise ValueError(f'Insufficient visible texture at frame {i}.')
            flow=flow[valid]
            flow[:,0] += left-previous_left
            flows.append(flow.copy())
            U[i]=np.maximum(flow@DIRECTIONS.T,0).mean(0)
        prev,previous_left=patch,left
    return dict(pos=pos,U=U,mm_per_px=MM_PER_PX,
                valid_points=counts,match_score=scores,flows=flows)

def measure(y_m,seed,jitter_mm,return_frames=False):
    """y_m in metres, jitter_mm is per-frame Gaussian standard deviation in mm."""
    frames=render(y_m,seed,jitter_mm)
    result=extract(frames)
    if return_frames:
        result['frames']=frames
    return result
