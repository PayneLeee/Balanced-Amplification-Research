"""Check replay timestamps and geometry against source, plus rendered orthographic pixel locations."""
from argparse import ArgumentParser
from pathlib import Path
import json
from PIL import Image
import numpy as np


def verify(src, folder, fps, size, count):
    with np.load(src) as a:
        t=a['t']; tip=a['tip']; center=a['center']; tol=float(np.ravel(a['tol'])[0])
    records=json.loads((folder/'frames.json').read_text())
    if count:
        assert len(records)==count
        assert sorted(p.name for p in folder.glob('*.jpg'))==[f'{j:04d}.jpg' for j in range(count)]
    max_delta=0.
    for n,row in enumerate(records):
        j=row['frame']; k=row['k']
        if count:assert j==n
        assert k==int(np.argmin(abs(t-j/fps)))
        assert row['time_s']==float(t[k])
        assert np.isclose(1000*np.linalg.norm(tip[k]-center[k]),row['error_mm'])
        assert np.isclose(row['tol_mm'],tol*1000)
        assert row['marker_error_m']<1e-9
        with Image.open(folder/f'{j:04d}.jpg') as im:
            im.load()
            if size:assert im.size==tuple(size)
            height_mm=row['view_height_mm']
            if height_mm is not None:
                # Locate the red reticle from pixels alone, then compare it to
                # the orthographic projection of the recorded probe position.
                h,w=im.height,im.width
                expected=np.array([w/2,h/2])+(tip[k]-row['camera_xy_m'])*[1.,-1.]*1000*h/height_mm
                rgb=np.asarray(im)
                # Integrate red chroma rather than counting thresholded
                # edge pixels. This preserves subpixel antialiasing weights.
                chroma=rgb[:,:,0].astype(float)-rgb[:,:,1]
                y,x=np.where(chroma>120)
                assert len(x)>0
                weight=chroma[y,x]
                found=np.array([np.average(x+.5,weights=weight),
                                np.average(y+.5,weights=weight)])
                delta=np.linalg.norm(expected-found)
                assert delta<1.0,(folder,j,delta,expected,found)
                max_delta=max(max_delta,delta)
    print(folder,len(records),'frames, maximum marker projection error in metres',
          max(r['marker_error_m'] for r in records))
    if height_mm is not None: print('Maximum reticle centroid error in pixels',round(max_delta,4))


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--src',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--fps',type=int,default=30)
    ap.add_argument('--size',type=int,nargs=2)
    ap.add_argument('--count',type=int,default=181)
    args=ap.parse_args()
    verify(args.src,args.out,args.fps,args.size,args.count)
