"""Independent deposition audit on ten deterministic pilot trajectories.

Run from the spray folder: python3 -B audit/verify.py
Uses the same compiled libraries as recipes.py. No search or test data needed.
Writes only in audit/. Run with one process and one BLAS thread.
"""
import os
from pathlib import Path
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import ncx2
from recipes import job
import cell, paint, sense, tune

# A fixed engineering smoke test. No pilot parameters are fitted here.
# seed, mode, rpm, simulated optics, aim angle, estimator, b, z, dispersion scale, gain
JOBS=[
    (0,'line',40,'image',0,'BA16',.072,0.,0.,1.),
    (1,'line',40,'image',90,'BA16',.072,0.,0.,1.),
    (2,'line',40,'image',90,'EMA',.29,0.,0.,1.),
    (3,'start',20,'image',90,'LP',20.,1.1,0.,1.),
    (4,'index',40,'image',0,'BA4',.072,0.,0.,1.),
    (5,'continuous',40,'image',90,'Encoder',0.,0.,0.,1.),
    (6,'line',40,'sector',90,'BA16',.072,0.,0.,1.),
    (7,'line',20,'sector',0,'G_EMA',.29,0.,5.,.75),
    (8,'start',20,'image',90,'Pos',0.,0.,0.,1.),
    (9,'line',40,'sector',90,'Rigid',.072,0.,0.,1.),
]
S=10.5
INNER,OUTER,TRACK=33.,49.,41.
R=TRACK+S*S/(2*TRACK)
AREA=np.pi*(OUTER**2-INNER**2)
def mass_in_band(radius):
    # For two independent normal coordinates, squared normalized radius is noncentral chi-square.
    nc=(radius/S)**2
    return ncx2.cdf((OUTER/S)**2,2,nc)-ncx2.cdf((INNER/S)**2,2,nc)
DOSE=AREA/mass_in_band(R)
KEYS=['rmse','eff','ok20','low','high','ok10','ok15','ok25','ok30','cv','mean']
def midpoint(a):return .5*(a[1:]+a[:-1])
def hits(p,r):
    # Compute intersections anew from site origin and normal. Interpolate geometry
    # through each 2 ms interval, then map the midway ray into the moving workpiece.
    xy=r['tip'][600:]*1e3
    ray=r['rotv'][600:]
    assert np.min(-ray[:,2])>.99
    where=xy[:,:2]+((100-xy[:,2])/ray[:,2])[:,None]*ray[:,:2]
    assert np.max(abs(where-r['hit'][600:]*1e3))<1.e-10
    pos=midpoint(xy)
    normal=midpoint(ray)
    point=pos[:,:2]+((100-pos[:,2])/normal[:,2])[:,None]*normal[:,:2]
    delta=point-midpoint(p.c[600:])
    heading=midpoint(np.unwrap(p.angle[600:]))
    local=(delta[:,0]+1j*delta[:,1])*np.exp(-1j*heading)
    assert len(local)==1500
    return np.stack((local.real,local.imag),axis=-1)

def dense_map(local,nr=160,na=576):
    # Direct squared distances, no exponent lookup, dose recalculated from a probability integral.
    # 160 radial edges-to-edges spans, 576 angular samples. Use an offset grid, not the main grid.
    rad=np.linspace(INNER,OUTER,nr+1)
    th=(np.arange(na)+.25)*(2*np.pi/na)
    pts=(rad[:,None]*np.exp(1j*th)).ravel()
    xy=np.stack([pts.real,pts.imag],axis=1)
    V=np.empty(len(xy))
    for j in range(0,len(xy),960):
        d=cdist(xy[j:j+960],local,'sqeuclidean')
        d*=(-.5/S**2)
        np.exp(d,out=d)
        V[j:j+960]=np.mean(d,axis=1)*(DOSE/(2*np.pi*S*S))
    return rad,V.reshape(len(rad),na)

def dense_metrics(rad,H):
    # Composite Simpson integration in radius with polar area weighting.
    # Locate crossings by linear interpolation, then measure exact sector area.
    coeff=np.ones_like(rad)
    coeff[1:-1:2]=4.
    coeff[2:-1:2]=2.
    w=(rad*coeff)[:,None]
    w/=w.sum()*H.shape[1]
    mu=(w*H).sum()
    rmse=100*np.sqrt(np.sum(w*(H-1)**2))
    cv=100*np.sqrt(np.sum(w*(H-mu)**2))/mu
    left,right=rad[:-1,None],rad[1:,None]
    def lower(c):
        start=H[:-1]<c
        end=H[1:]<c
        crossing=start!=end
        r_cross=left+(right-left)*np.divide(c-H[:-1],H[1:]-H[:-1],
                                           out=np.zeros_like(H[:-1]),where=crossing)
        area=np.where(start,r_cross**2-left**2, right**2-r_cross**2)
        cells=np.where(crossing,area,(right**2-left**2)*start)
        return 100.*cells.sum()/(H.shape[1]*(OUTER**2-INNER**2))
    return dict(rmse=rmse,cv=cv,mean=mu,eff=100.*AREA*mu/DOSE,
                low=lower(.80),high=100.-lower(1.20),
                **{f'ok{z}':lower(1+z/100.)-lower(1-z/100.) for z in [10,15,20,25,30]})

def one(case):
    seed,mode,rpm,plugin,az,m,b,z,gate,gain=case
    p=job(seed,mode,rpm,plugin)
    p.aim=R*np.array([np.cos(np.deg2rad(az)),np.sin(np.deg2rad(az))])
    u,_=sense.est_motion(p,m,gain=gain,tau=b,z=z,gate=gate)
    traj=cell.dynamics(p,u)
    ref=hits(p,traj)
    radius=np.hypot(ref[:,0],ref[:,1])
    exact=100.*mass_in_band(radius).mean()
    rad,V=dense_map(ref)
    dense=dense_metrics(rad,V)
    coarse=dense_metrics(rad[::2],V[::2,::2])
    final=paint.evaluate(p,traj)
    loc=paint.local_hit(p,traj['hit'])
    film=paint.metrics(*paint.coating(loc,48,240,2))
    large=paint.metrics(*paint.coating(loc,96,480,2))
    assert abs(dense['ok20']+dense['low']+dense['high']-100)<1e-9
    assert abs(exact-dense['eff'])<.000001
    # Cross-check the rapid development surrogate, using exactly one candidate.
    fast=tune.gridrow(p,m,[(b,z,gate)],gains=np.array([gain]),azs=(az,)).iloc[0]
    assert abs(fast.gain-gain)<1.e-12
    row=dict(seed=seed,mode=mode,rpm=rpm,plugin=plugin,az=az,method=m,b=b,z=z,gate=gate,gain=gain,
             exact_eff=exact,max_abs_tilt_deg=np.rad2deg(np.arccos(np.clip(-traj['rotv'][600:,2],-1,1))).max(),
             max_z_mm=final['maxz'],dev_rmse=100*np.sqrt(fast.loss),dev_jerk=np.sqrt(fast.jsq),
             tip_jerk=final['jerk'],joint_limit_margin_rad=traj['margin'],torque_ratio=traj['ratio'])
    for key in KEYS:
        for label,metrics in [('main',final),('film',film),('large',large),('ref',dense),('halfref',coarse)]:
            row[label+'_'+key]=metrics[key]
    row['ref_eff']=exact # Prefer the exact analytic radial mass over polar quadrature.
    row['ref_simpson_eff']=dense['eff']
    return row

def main():
    assert np.isclose(cell.dt,.002) and np.isclose(cell.F,.05)
    assert np.allclose([cell.Rin,cell.Rout,cell.AIM,cell.WIDTH],[INNER,OUTER,R,S])
    assert np.allclose(paint.Q,DOSE,rtol=1.e-7)
    print('Dose (analytic vs main)',DOSE,paint.Q,'relative difference',paint.Q/DOSE-1,flush=True)
    rows=[]
    for case in JOBS:
        result=one(case)
        rows.append(result)
        print(result['seed'],result['method'],*(round(result[v],6) for v in
              ['main_rmse','ref_rmse','main_eff','ref_eff','main_ok20','ref_ok20']),flush=True)
    table=pd.DataFrame(rows)
    assert np.isfinite(table.select_dtypes('number')).all().all()
    table.to_csv(HERE/'pilot.csv',index=False)
    delta=[]
    for label in ['main','film','large','halfref','dev']:
        for key in (KEYS if label!='dev' else ['rmse']):
            e=table[label+'_'+key]-table['ref_'+key]
            delta.append(dict(method=label,metric=key,mean_signed=e.mean(),mae=abs(e).mean(),
                              max_abs=abs(e).max(),worst_seed=table.seed.iloc[abs(e).argmax()]))
    out=pd.DataFrame(delta)
    out.to_csv(HERE/'gaps.csv',index=False)
    print(out.query('metric in ["rmse","eff","ok20"]').round(7).to_string(index=False))
    print('Max dev vs simulated jerk gap',abs(table.dev_jerk-table.tip_jerk).max())
    print('Max tilt (deg), vertical gap (mm), torque ratio',table.max_abs_tilt_deg.max(),
           table.max_z_mm.max(),table.torque_ratio.max())

if __name__=='__main__':main()
