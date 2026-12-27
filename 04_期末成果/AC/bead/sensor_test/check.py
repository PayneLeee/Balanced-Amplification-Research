"""Standalone checks for the dispensing sensor; Python 3, numpy and opencv."""
from pathlib import Path
import sys,csv,time
import numpy as np
sys.dont_write_bytecode=True
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from sensor import DIRECTIONS,measure,render,extract
t=np.arange(141)/20
ysets={
    'fixed':np.full_like(t,.000251),
    'sinusoid':.03*np.sin(2*np.pi*.37*t+.22),
    'sweep':np.linspace(-.04,.04,len(t)),
    'back_and_forth':.04-abs((.07*t)%.16-.08),
}
assert all(np.max(np.abs(y))<.04000001 and np.max(abs(np.diff(y))) <=.00350001 for y in ysets.values())
def rmse(d):return float(np.mean(np.square(d))**.5)

# Pixel-only observations. Future frames do not alter earlier estimates.
y=ysets['sinusoid']
obs=measure(y,118,.4,True)
independent=extract(obs['frames'])
again=measure(y,118,.4,True)
changed=measure(np.r_[y[:71],-y[71:]],118,.4)
for k in ('pos','U','valid_points','match_score'):
    np.testing.assert_array_equal(obs[k],independent[k])
    np.testing.assert_array_equal(obs[k],again[k])
    np.testing.assert_array_equal(obs[k][:71],changed[k][:71])
assert not np.allclose(changed['pos'][71:],obs['pos'][71:])
assert np.all(obs['U'][0]==0) and np.all(obs['U']>=0)
assert np.allclose(DIRECTIONS.T@DIRECTIONS,8*np.eye(2))
# Any 2-D flow projected onto positive half-waves returns the original 2-D vector.
vec=np.array([[.17,-2.1],[4.3,.6],[-1.7,-2.4]])
np.testing.assert_allclose(np.maximum(vec@DIRECTIONS.T,0)@DIRECTIONS/4,vec)
rows=[]
print('Jitter mm, RMS position mm, RMS horizontal motion mm/frame, RMS vertical motion mm/frame, minimum score, median ms')
for level in [0,.05,.125,.25,.50,1.]:
    all_pos=[];all_x=[];all_y=[];cost=[];score=[];points=[]
    for name,y in ysets.items():
        for seed in range(8):
            tic=time.perf_counter()
            a=measure(y,seed,level)
            ms=(time.perf_counter()-tic)*1000
            xy=a['U'][1:]@DIRECTIONS/4*a['mm_per_px']
            ex=xy[:,0]-np.diff(y)*1000
            ey=xy[:,1]
            ep=(a['pos']-y)*1000
            all_pos.extend(ep);all_x.extend(ex);all_y.extend(ey);cost.append(ms)
            score.append(a['match_score'].min());points.append(a['valid_points'][1:].min())
            assert np.isfinite(a['pos']).all() and np.isfinite(a['U']).all()
    row=[level,rmse(all_pos),rmse(all_x),rmse(all_y),min(score),np.median(cost),min(points)]
    print(' '.join(f'{x:.5f}' for x in row))
    rows.append(row)
    assert abs(rmse(all_pos)-level)<.03+.05*level
    assert abs(rmse(all_x)-level*2**.5)<.015+.08*level
    assert rmse(all_y)<.005 and min(score)>.90 and min(points)>=6
with (out/'validation.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['camera_jitter_mm','position_rmse_mm','horizontal_motion_rmse_mm_frame','vertical_motion_rmse_mm_frame','min_match_score','ms_per_141_frames_median','min_tracked_corners'])
    w.writerows(rows)
