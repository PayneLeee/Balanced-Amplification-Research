from optics.sector import render as cluster
from optics.sector.spread import render as spread
from optics import measurements
import numpy as np, cv2, json
a=np.load('examples/new_BA16.npz');seed=int(a['seed']);c=1000*a['center'][::25];q=a['angle'][::25];v={}
for f,n in [(cluster,'cluster'),(spread,'spread')]:
    frames=list(f(c,q,seed))
    pos,flow,extra=measurements(frames)
    screen=[]
    for i in range(24,85):
        p=extra['points_mm'][i]
        xy=np.rint((c[i]-[440,0])*[2,-2])+[320,640];X,Y=xy.astype(int)
        img=frames[i][Y-128:Y+128,X-128:X+128]
        cv2.imwrite('media/%s_%03d.png'%(n,i-24),img)
        screen.append(dict(centroid=((p.mean(0)-pos[i])*[2,-2]).round(4).tolist(),bias=(flow[i].mean(0)-pos[i]+pos[i-1]).round(5).tolist(),avg=flow[i].mean(0).round(4).tolist(),true=(c[i]-c[i-1]).round(4).tolist()))
    v[n]=screen
    if n=='cluster':assert np.allclose(flow,a['flow']*1000)
json.dump(v,open('media/layout.json','w'))
