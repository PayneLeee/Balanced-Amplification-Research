"""Run inside spray with python -m optics.sector.validate. No robot simulation."""
import csv,json,time
from pathlib import Path
import numpy as np
import cv2 as cv
from .. import measure as ordinary
from . import measure,render,measurements

OUT=Path(__file__).resolve().parent
SEEDS=range(880000,880128)
RPMS=(40,20,0)
SPEED=20.
JITTER=.10

def rms(d):
    return float(np.sqrt(np.mean(np.sum(d*d,axis=-1))))

def record(fn,seed,rpm):
    g=np.random.default_rng([seed,654])
    t=np.arange(85)/20.
    sign=1 if seed%2==0 else -1
    c=np.column_stack((440+np.zeros_like(t),SPEED*(t-2.1)))
    theta=g.uniform(-np.pi,np.pi)+sign*rpm*t*np.pi/30.
    a=(theta+np.pi)%(2*np.pi)-np.pi
    started=time.perf_counter()
    p,v,d=fn(c,a,seed,jitter_mm=JITTER)
    elapsed_ms=1000*(time.perf_counter()-started)
    assert v.shape==(85,24,2) and np.array_equal(v[1:],np.diff(d['points_mm'],axis=0)) and not np.any(v[0])
    delta=d['points_mm']-p[:,None]
    x0,y0=delta[0].T
    ca=np.cos(theta-theta[0])[:,None];sa=np.sin(theta-theta[0])[:,None]
    expected=np.stack([x0*ca-y0*sa,x0*sa+y0*ca],axis=2)
    feature_err=float(np.max(np.linalg.norm(delta-expected,axis=2)))
    angle_err=float(np.max(np.abs(np.rad2deg(d['relative_angle_rad'][1:]-np.diff(theta)))))
    assert feature_err<.4 and angle_err<.1,(seed,rpm,feature_err,angle_err)
    dc=np.diff(c,axis=0)
    dp=np.diff(p,axis=0)
    all24=v[1:].mean(axis=1)
    bolts=v[1:,:8].mean(axis=1)
    marks=v[1:,8:].mean(axis=1)
    # Measured rigid registration can remove spin from the observed local motion.
    da=d['relative_angle_rad'][1:]
    x,y=delta[:-1].mean(axis=1).T
    rigid=all24-np.c_[(np.cos(da)-1)*x-np.sin(da)*y,np.sin(da)*x+(np.cos(da)-1)*y]
    off=np.linalg.norm(delta.mean(axis=1),axis=1)
    return dict(layout='sector' if fn is measure else 'ordinary',seed=seed,speed_mm_s=SPEED,rpm=rpm,sign=sign,
                frames=len(t),jitter_mm=JITTER,offset_mm=float(off.mean()),
                predicted_spin_mm=2*float(off.mean())*np.sin(rpm*np.pi/1200),
                all24_minus_contour_mm=rms(all24-dp),bolts_minus_contour_mm=rms(bolts-dp),
                marks_minus_contour_mm=rms(marks-dp),rigid_minus_contour_mm=rms(rigid-dp),
                all24_minus_true_mm=rms(all24-dc),bolts_minus_true_mm=rms(bolts-dc),
                contour_minus_true_mm=rms(dp-dc),rigid_minus_true_mm=rms(rigid-dc),
                center_rmse_mm=rms(p-c),angle_max_deg=angle_err,material_residual_max_mm=feature_err,
                registration_max_mm=float(np.max(d['registration_max_mm'])),elapsed_ms=elapsed_ms)

def check_parallel_camera():
    seed=880414
    c=np.c_[np.full(7,440.),np.arange(7)]
    a=np.arange(7)*np.pi/12.
    p0,v0,_=ordinary(c,a,seed)
    p,v,d=measure(c,a,seed)
    p1,v1,_=ordinary(c,a,seed)
    assert np.array_equal(p0,p1) and np.array_equal(v0,v1)
    assert not np.array_equal(v0,v)
    assert np.array_equal(p0,p)
    p2,v2,_=measurements(render(c[:3],a[:3],seed))
    assert np.array_equal(p2,p[:3]) and np.array_equal(v2,v[:3])

def main():
    cv.setNumThreads(1)
    check_parallel_camera()
    rows=[];summary={}
    for rpm in RPMS:
        for fn in [measure,ordinary]:
            subset=[record(fn,seed,rpm) for seed in SEEDS]
            rows.extend(subset)
            name=f"{subset[0]['layout']}_{rpm}"
            summary[name]=dict(n=len(subset))
            for key in list(subset[0].keys())[7:]:
                values=np.array([r[key] for r in subset])
                summary[name][key]=float(np.max(values) if 'max_' in key else np.median(values))
            print(name,summary[name],flush=True)
        paired=np.array([[r['all24_minus_contour_mm'] for r in rows if r['layout']==layout and r['rpm']==rpm] for layout in ['sector','ordinary']])
        summary[f'paired_{rpm}']=dict(n_larger_sector=int(np.sum(paired[0]>paired[1])),
                                     median_difference_mm=float(np.median(paired[0]-paired[1])))
    with (OUT/'sector_measurements.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (OUT/'sector_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
