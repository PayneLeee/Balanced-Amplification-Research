"""Standalone validation of the image-only sensor. No methods or controller compared here."""
from pathlib import Path
import csv, json, time
import numpy as np
import cv2 as cv
try:
    from .sensor import measure, measurements, render, FrameReader
except ImportError:
    from sensor import measure, measurements, render, FrameReader

def rms(a):
    return float(np.sqrt(np.mean(np.sum(a*a,axis=-1))))

def trial(seed,v,rpm,sign,jitter,frames=85):
    rng=np.random.default_rng([seed,911])
    t=np.arange(frames)/20.
    c=np.c_[440+1.5*np.sin(2*np.pi*.76*t+rng.uniform(-np.pi,np.pi)),sign*(-220+v*t)]
    theta=rng.uniform(-np.pi,np.pi)+sign*rpm*t*np.pi/30.
    a=(theta+np.pi)%(2*np.pi)-np.pi
    started=time.perf_counter()
    pos,flow,diag=measure(c,a,seed,jitter_mm=jitter)
    elapsed=time.perf_counter()-started
    pts=diag['points_mm']
    assert pts.shape==flow.shape==(frames,24,2)
    assert not np.any(flow[0]) and np.array_equal(flow[1:],np.diff(pts,axis=0))
    rel=theta-theta[0]
    # This test alone uses the known change of pose, after image processing.
    # Predict later material locations from the observed first frame. A swap of
    # similar-looking features would violate this check even if tracking recovers.
    x0,y0=(pts[0]-pos[0]).T
    ca=np.cos(rel)[:,None];sa=np.sin(rel)[:,None]
    pred=np.stack([x0*ca-y0*sa,x0*sa+y0*ca],axis=2)
    err=np.linalg.norm(pred-(pts-pos[:,None]),axis=2)
    dpos=np.diff(pos,axis=0)
    spin_deviation=flow[1:].mean(axis=1)-dpos
    bolt_deviation=flow[1:,:8].mean(axis=1)-dpos
    # Inspect segmentation alone as well, independent of known camera shake.
    # A Gaussian disturbance has no hard bound, especially on a 4-frame burst.
    jrng=np.random.default_rng(np.random.SeedSequence([seed,140314]).spawn(3)[2])
    j=jrng.normal(0,jitter,(frames,2))
    contour_err=np.linalg.norm(pos-c-j,axis=1)
    row=dict(seed=seed,speed_mm_s=v,rpm=rpm,sign=sign,jitter_mm=jitter,frames=frames,
        center_rmse_mm=rms(pos-c),contour_peak_mm=float(contour_err.max()),radius_mean_mm=float(diag['radius_mm'].mean()),
        rotation_max_deg=float(np.max(np.abs(np.rad2deg(diag['relative_angle_rad'][1:]-np.diff(theta))))),
        registration_max_mm=float(diag['registration_max_mm'].max()),
        rotation_of_initial_points_max_mm=float(err.max()),
        mean_flow_minus_center_rms_mm=rms(spin_deviation),
        bolts_only_minus_center_rms_mm=rms(bolt_deviation),
        elapsed_ms=elapsed*1000)
    assert row['rotation_max_deg']<.1 and err.max()<.4 and row['contour_peak_mm']<.05,row
    return row

def check_causality():
    seed=511
    c=np.array([[436,0],[436,2],[435,4],[435,6],[435,8]],float)
    a=np.deg2rad([170,-154,-118,-154,170])
    full=measure(c,a,seed)
    prefix=measure(c[:3],a[:3],seed)
    isolated=measurements(list(render(c,a,seed)))
    for v,w,u in zip(full[:2],prefix[:2],isolated[:2]):
        assert np.array_equal(v[:3],w)
        assert np.array_equal(v,u)
    for key,v in full[2].items():
        assert np.array_equal(v,isolated[2][key])
        if isinstance(v,np.ndarray):assert np.array_equal(v[:3],prefix[2][key])
    try:
        FrameReader().read(np.zeros((1280,640),np.uint8))
    except ValueError:
        pass
    else:
        raise AssertionError('invalid image accepted')

def main():
    cv.setNumThreads(1)
    check_causality()
    rows=[]
    for v in [20,50,80]:
        for rpm in [0,20,40,60,80,120]:
            for sign in [-1,1]:
                for jitter in [0.,.1]:
                    rows.append(trial(860100+len(rows),v,rpm,sign,jitter))
    for sign in [-1,1]:
        rows.append(trial(868000+sign,80,133,sign,.1))
    out=Path(__file__).resolve().parent
    with (out/'image_validation.csv').open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    summary={}
    for name,subset in [('nominal',[r for r in rows if r['rpm']<=120]),('extra_39.9deg',[r for r in rows if r['rpm']>120])]:
        def val(k,where=lambda r:True):
            return np.array([r[k] for r in subset if where(r)])
        results=dict(trials=len(subset),frames=int(sum(r['frames'] for r in subset)),
            center_rmse_nojitter_mm=float(val('center_rmse_mm',lambda r:r['jitter_mm']==0.).mean()) if any(r['jitter_mm']==0. for r in subset) else None,
            center_rmse_jitter_mm=float(val('center_rmse_mm',lambda r:r['jitter_mm']==.1).mean()),
            max_contour_error_mm=float(val('contour_peak_mm').max()),
            max_rotation_error_deg=float(val('rotation_max_deg').max()),
            max_registration_residual_mm=float(val('registration_max_mm').max()),
            max_error_relative_to_initial_feature_mm=float(val('rotation_of_initial_points_max_mm').max()),
            median_85frame_ms=float(np.median(val('elapsed_ms'))))
        results['by_rpm']={str(rpm):dict(all24_rms_median_mm=float(np.median(val('mean_flow_minus_center_rms_mm',lambda r:r['rpm']==rpm))),
                            bolts8_rms_median_mm=float(np.median(val('bolts_only_minus_center_rms_mm',lambda r:r['rpm']==rpm))))
                            for rpm in sorted(set(x['rpm'] for x in subset))}
        summary[name]=results
    text=json.dumps(summary,indent=2,allow_nan=False)
    print(text)
    (out/'image_validation.json').write_text(text+'\n')

if __name__=='__main__':main()
