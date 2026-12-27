"""Verify saved JPEG sequences and the registration of the applied texture."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.special import i0e


def verify_dose(a):
    """Recompute all 91 cumulative maps directly from the ray surface hits."""
    sigma=10.5
    aim=41.+sigma**2/82.
    radii=33.+(np.arange(5000)+.5)*16./5000
    # Mean of the unnormalised Gaussian weight along an ideal circle.
    scale=1/np.average(np.exp(-.5*((radii-aim)/sigma)**2)*i0e(radii*aim/sigma**2),
                       weights=radii)
    hz=a['t']; times=a['ft']; fields=a['coat']
    assert np.allclose(np.diff(hz),.002)
    assert np.allclose(times,np.arange(91)/30.)
    assert np.array_equal(a['spray'].astype(bool),(hz>=0.) & (hz<3.))
    rel=(a['hit'][:,:2]-a['center'][:,:2])*1000
    points=(rel[:,0]+1j*rel[:,1])*np.exp(-1j*a['angle'])
    centres=.5*(points[1:]+points[:-1])
    radius=(np.arange(80)+.5)*.75
    grid=radius[:,None]*np.exp(1j*(np.arange(180)+.5)*np.pi/90)
    expected=np.zeros_like(grid.real)
    previous=int(np.argmin(abs(hz)))
    worst=0.
    for j,time in enumerate(times):
        now=int(np.argmin(abs(hz-time)))
        if now>previous:
            u=centres[previous:now,None,None]
            diff=(u.real-grid.real)**2+(u.imag-grid.imag)**2
            expected+=np.exp(-.5*diff/sigma**2).sum(0)*(scale/1500)
            expected[radius<17,:]=0.
        previous=now
        worst=max(worst,float(np.max(abs(expected-fields[j]))))
    assert worst<3.e-7,worst
    return worst


def map_check(rgb, angle, layer):
    # Orthographic pixel positions in the world frame, camera follows centre.
    h,w=rgb.shape[:2]
    y,x=np.mgrid[0:h,0:w]
    x=(x+.5-w/2)*145/h
    y=(h/2-y-.5)*145/h
    radius=np.hypot(x,y)
    inside=(radius>34.5)&(radius<47.5)
    # Reverse the rotor rotation to recover material coordinates.
    theta=(np.arctan2(y[inside],x[inside])-angle)%(2*np.pi)
    grid=(radius[inside]/.75-.5,theta/(np.pi/90)+.5)
    dose=map_coordinates(np.c_[layer[:,-1:],layer,layer[:,:1]],grid,order=1,mode='nearest')
    opacity=1-np.exp(-1.85*dose)
    color=rgb[inside].astype(float)
    # A nearly uniform texture carries too little contrast to identify orientation.
    if opacity.std()>.075:
        return float(np.corrcoef(opacity,color[:,0]-color[:,2])[0,1])


def check(src, folder, size, sample, overhead, dose=False):
    meta=json.loads((folder/'frames.json').read_text())
    with np.load(src) as a:
        t=a['t'];ft=a['ft'];layer=a['coat'];center=a['center']
        angle=a['angle'];spray=a['spray'];hit=a['hit']
        if not sample:
            assert len(meta)==len(ft)
            assert sorted(p.name for p in folder.glob('*.jpg'))==[f'{i:04d}.jpg' for i in range(len(ft))]
        assert a['local'].shape==(24,2)
        if dose:
            print('Maximum cumulative thickness error',verify_dose(a))
    coeff=[]
    for j,row in enumerate(meta):
        i=row['frame'];k=row['k']
        assert sample or j==i
        assert np.argmin(abs(t-ft[i]))==k
        assert row['fk_m']<1.e-7 and row['time_s']==t[k] and row['coat_s']==ft[i]
        assert np.allclose(row['center_m'],center[k,:2]) and abs(row['angle_rad']-angle[k])<1.e-9
        assert row['spray']==bool(spray[k]) and np.linalg.norm(row['hit_m']-hit[k,:2])<1.e-7
        assert row['marker_err_m']<1.e-8 and row['n_marks']==24
        assert np.isclose(row['mean_layer'],layer[i].mean())
        with Image.open(folder/f'{i:04d}.jpg') as im:
            im.load()
            if size: assert im.size==tuple(size)
            if overhead:
                c=map_check(np.asarray(im),angle[k],layer[i])
                if c is not None:
                    assert c>.94, (i,c)
                    coeff.append(c)
    if overhead:
        assert coeff, 'No frame with a sufficiently uneven coating to verify registration'
    print(folder,len(meta),'JPEGs; max FK error (m)',max(r['fk_m'] for r in meta),
          'max feature error (m)',max(r['marker_err_m'] for r in meta))
    if coeff: print('Top view: min coating/color correlation',min(coeff),'over',len(coeff),'frames')


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--src',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--size',nargs=2,type=int)
    ap.add_argument('--sample',action='store_true')
    ap.add_argument('--map',action='store_true')
    ap.add_argument('--dose',action='store_true')
    args=ap.parse_args()
    check(args.src,args.out,args.size,args.sample,args.map,args.dose)
