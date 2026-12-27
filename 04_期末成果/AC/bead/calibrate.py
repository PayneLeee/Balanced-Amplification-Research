"""Full MuJoCo calibration on the development trajectories only."""
from bench import *
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from concurrent.futures import ProcessPoolExecutor
DEV=range(16)
BUDGETS=[.8,.9,1.,1.1,1.2]
KP=.48
def calib(seed):
    rows=[]
    for m in MODELS:
        for x in (np.arange(.24,1.001,.04) if m=='Pos' else np.arange(0,1.601,.10)):
            r=run('weave',seed,.2,m,0. if m=='Pos' else x,x if m=='Pos' else KP)
            rows.append(dict(**r,x=x))
    return rows
def fit(df):
    mean=df.groupby(['model','x']).mean(numeric_only=True).reset_index()
    mean.to_csv('results/calib.csv',index=False)
    weights={}
    for m in MODELS:
        u=mean.query("model==@m")
        assert np.all(np.diff(u.jerk)>0)
        j=PchipInterpolator(u.x,u.jerk)
        for b in BUDGETS:
            x=brentq(lambda x: j(x)-b,u.x.min(),u.x.max())
            weights.setdefault('b%02d'%round(b*10),{})[m]=[0.,x] if m=='Pos' else [x,KP]
    weights['fixed']={m:[0. if m=='Pos' else 1.,KP] for m in MODELS}
    return weights
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6) as pool:
        df=pd.DataFrame([r for chunk in pool.map(calib,DEV) for r in chunk])
    df.to_csv('results/calib_all.csv',index=False)
    weights=fit(df)
    Path('results/lock.json').write_text(json.dumps(weights,indent=2))
    print(weights)
