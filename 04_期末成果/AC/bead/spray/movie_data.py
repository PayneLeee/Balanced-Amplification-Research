from paint import *
from optics.sector import render
import cv2
from scipy.ndimage import map_coordinates
import json
FOLDER=Path('media')
def coating_fields(name,a):
    # Evaluate material doses on the nominal 33–49 mm annulus at each video frame.
    # Same pose samples as the independent 500 Hz reference integrator.
    diff=(a['hit']-a['center'])*1000;th=a['angle']
    src=np.column_stack((diff[:,0]*np.cos(th)+diff[:,1]*np.sin(th),diff[:,1]*np.cos(th)-diff[:,0]*np.sin(th)))[600:]
    x,y,r=surface(48,240);H=np.zeros_like(x)
    for j in range(91):
        if j>0:
            f=int(round((j-1)*500/30));l=int(round(j*500/30))
            H+=field(x,y,(src[f:l]+src[f+1:l+1])*.5)/1500
        V=H.reshape(48,240)
        # Copper at target, blue too thin, orange too thick. Zero not yet sprayed.
        if j==90 or name in ('code','lp','side','front','linear','open','energy'):
            E=np.array([0,.12,.45,.79,.80,.99,1.20,1.21,1.45,1.95])
            rgb=np.array([[18,23,30],[23,40,67],[35,88,148],[76,162,243],[214,205,179],[255,246,221],[237,214,154],[239,133,57],[189,65,32],[255,105,48]])
            img=np.stack([np.interp(V,E,c) for c in rgb.T],-1)[::-1].astype('uint8')
            cv2.imwrite('media/'+name+'_%03d.png'%j,img[:,:,::-1])
    # A high-resolution plan view for the result freeze-frame. The score is from the original test table.
    d=770;cy,cx=np.indices((d,d));x0=cx+.5-d/2;y0=d/2-cy-.5
    R=np.hypot(x0,y0)*102/d;A=np.arctan2(y0,x0)%(2*np.pi)
    B=map_coordinates(np.pad(V,((0,0),(1,1)),mode='wrap'),[np.clip((R-33)*3-.5,0,47),A*120/np.pi+.5],order=1)
    img=np.stack([np.interp(B,E,c) for c in rgb.T],-1).astype('uint8')
    img[(R<33)|(R>49)]=[15,17,20]
    cv2.imwrite('media/'+name+'_ring.png',img[:,:,::-1])
    tr=((a['hit']-a['center'])*1000)[600:]
    motion=tr[np.rint(np.arange(91)*500/30).astype(int)]
    return dict(positions=motion.round(5).tolist(),angle=th[600:][np.rint(np.arange(91)*500/30).astype(int)].round(5).tolist())
def camera(f):
    t=np.load(f);seed=int(t['seed']);c=t['center'][::25]*1000
    for i,frame in enumerate(render(c,t['angle'][::25],seed)):
        if i<24:continue
        cx=int(np.rint(320+(c[i,0]-440)*2));cy=int(np.rint(640-2*c[i,1]))
        cv2.imwrite('media/gray_%03d.png'%(i-24),frame[cy-128:cy+128,cx-128:cx+128])
    flow=t['flow'][24:]*1e3
    return dict(mean=np.mean(flow,1).round(6).tolist(),actual=np.diff(c,axis=0)[23:].round(6).tolist())
if __name__=='__main__':
 fn=dict(code='new_BA16',lp='new_LP',side='side_fixed_BA16',front='same_fixed_BA16',linear='side_fixed_BA4',ema='new_EMA',four='new_BA4',enc='new_Encoder',open='new_Open',energy='new_Energy',mean='new_MeanSat')
 data={}
 for n,k in fn.items():
    a=np.load('examples/'+k+'.npz');data[n]=coating_fields(n,a)
 data['camera']=camera('examples/new_BA16.npz')
 Path('media/motion.json').write_text(json.dumps(data,allow_nan=False))
