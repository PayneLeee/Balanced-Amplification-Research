"""Fast, non-destructive verification. Run from the directory containing this script."""
from bench import *
from heldout import sha
import pandas as pd
def verify():
    for name in ('manifest','reverse_manifest','time_manifest','high_manifest'):
        for p,h in json.load(open('results/'+name+'.json')).items():assert sha(p)==h,p
    z=np.load('results/paths.npz');a=pd.read_csv('results/main.csv')
    for j,m in enumerate(z['model']):
        q=a[a.model==m].sort_values('seed')
        assert np.allclose(q.cover,(np.abs(z['error_mm'][:,j])<=1.5).mean(axis=1)*100)
    s=int(Path('results/example.txt').read_text())
    w=json.load(open('results/lock.json'))['b10']
    b,c,p=scenario('weave',s,.2)
    for m in MODELS:
        r=run('weave',s,.2,m,*w[m])
        y=a[(a.model==m)&(a.seed==s)].iloc[0]
        print('synchronous',s,m,r['rmse'],r['cover'],r['jerk'])
        assert abs(y.rmse-r['rmse'])<.002 and abs(y.cover-r['cover'])<.15 and abs(y.jerk-r['jerk'])<.002
    r1=control(c['pos'],p['BA'],*w['BA'],ref=b)
    r2=control(c['pos'],p['BA'],*w['BA'])
    assert np.array_equal(r1['tip'],r2['tip'])
    tab=pd.read_csv('results/high_test.csv')
    for _,r in tab[(tab.grid==25)&(tab.budget==12)&(tab.seed==4049)].iterrows():
        y=run('weave',4049,.2,r.model,r.gain,.48,lag=1,tune=r.speed)
        assert abs(y['cover']-r.cover)<.15 and abs(y['jerk500']-r.jerk500)<.02
        print('asynchronous 4049',r.model,y['rmse'],y['cover'],y['jerk500'])
    print('PASS - manifests, paths, main outcome, feedback isolation, and physical-rate example.')
if __name__=='__main__':verify()
