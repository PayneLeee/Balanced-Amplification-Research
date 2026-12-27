"""Exact copy of sensor.extract with vecs retained for the direction-count comparison."""
from sensor import *
from sensor import _POINTS
def extract_flow(frames):
    """Position via template matching; motion via local Lucas–Kanade flow on aligned crops."""
    a=np.asarray(frames)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[1:]!=(HEIGHT,WIDTH):
        raise ValueError('Input must be N x 56 x 256 grayscale uint8 images.')
    n=len(a)
    pos=np.empty(n,float)
    U=np.zeros((n,16),float)
    counts=np.zeros(n,np.int16)
    scores=np.empty(n,float)
    prev=None
    vecs=[np.zeros((1,2))]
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
            vecs.append(flow.copy())
            U[i]=np.maximum(flow@DIRECTIONS.T,0).mean(0)
        prev,previous_left=patch,left
    return vecs,dict(pos=pos,U=U,mm_per_px=MM_PER_PX,
                valid_points=counts,match_score=scores)
