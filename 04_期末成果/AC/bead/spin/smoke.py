from run import *
from stats import check
def runcheck():
    check()
    data=pd.read_csv('data/part0.csv')
    a=pd.read_csv('data/summary.csv')
    b=pd.read_csv('data/verify_test.csv')
    assert len(data)==1088 and len(a)==289 and b.seed.nunique()==64
    assert np.isfinite(data[['rmse','in2','jerk500']]).all().all()
    n=0
    for seed in sorted({int(p.stem.split('_')[0]) for p in Path('raw').glob('*.npz')}):
        dc=data[data.seed==seed];assert len(dc)==17
        for r in dc.itertuples():
            with np.load('raw/%s_%s.npz'%(seed,r.name)) as z:
                sc=score(z['center']*1e3,z['tip']*1e3)
                assert all(np.isclose(getattr(r,k),v,atol=1e-7) for k,v in sc.items())
                n+=1
    assert n>0
    seed=int(Path('data/example.txt').read_text())
    z=get_scene(seed,'index');xx=prep(z);c,a,l,o,p,v,s=z
    for name,(m,t1,t2,t3,gain) in grids()['index','tuned'].items():
        y,_=est(xx,m,t1,t2,t3)
        tip,force=simulate(c,a,p,y,gain)
        with np.load(f'raw/{seed}_{name}.npz') as file:
            assert np.max(abs(file['tip']*1000-tip))<1e-7
    from verify import one
    rr=one(9000)
    for r in rr:
        q=b[(b.seed==9000)&(b.method==r['method'])].iloc[0]
        assert abs(q.rmse-r['rmse'])<1e-7 and abs(q.jerk500-r['jerk500'])<1e-6
    print('PASS. Seed',seed,'17 configurations,',len(rr),'replication cases,',n,'raw records.')
if __name__=='__main__':runcheck()
