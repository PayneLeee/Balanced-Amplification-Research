"""Extract local optical flows from re-rendered MuJoCo videos. No motion values from annotations."""
from pathlib import Path
import cv2 as cv, numpy as np, json, hashlib,sys
cv.setNumThreads(1)
HERE=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parents[1]/'ba_movies/raw'
videos=sorted(src.glob('[MT]-*.mp4'))
assert len(videos)==8
hashes={};out={};h=64
for f in videos:
 meta=f.with_suffix('.json')
 for k in (f,meta):hashes[k.name]=hashlib.sha256(k.read_bytes()).hexdigest()
 pos=np.array(json.loads(meta.read_text())['pos'])[:,0]
 cap=cv.VideoCapture(str(f));assert cap.get(5)==20 and len(pos)==171
 data=[]
 for j in range(len(pos)):
    ok,img=cap.read();assert ok
    gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    if j:
        # Centre the common ROI on previous can. Only pixels determine the motion.
        x,y=np.rint(pos[j-1]).astype(int); assert h<=min(x,719-x,y,719-y)
        get=lambda im: im[y-h:y+h,x-h:x+h]
        v=cv.calcOpticalFlowFarneback(get(old),get(gray),None,.5,3,9,3,5,1.1,0)
        data.append(v[h-15:h+16:3,h-15:h+16:3].reshape(-1,2))
    old=gray
 cap.release()
 out[f.stem]=np.stack(data); print(f.stem,out[f.stem].shape,flush=True)
np.savez_compressed(HERE/'optical_flow.npz',**out)
(HERE/'recordings.json').write_text(json.dumps(dict(opencv=cv.__version__,sha256=hashes),indent=2))
