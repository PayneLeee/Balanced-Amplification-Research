"""Read-only replay and integrity check, from AC/bead/sat_glue."""
from extra import *
def check():
    for f in ['results/hash.json','more/lock.json']:
        for p,h in json.load(open(f)).items():assert hashfile(p)==h,p
    t=pd.read_csv('results/test.csv')
    assert len(t)==4320
    for case in ('normal','gain4','local'):
        b,pos,y,e,a=scenario(case,7118)
        for m in ('BA4','BA16','BA16_open','BA512','BA4_clip','BA4_median'):
            st=sim(case,7118,m,1.)
            q=t[(t.case==case)&(t.seed==7118)&(t['mode']=='fixed')&(t.model==m)].iloc[0]
            with np.load(f'examples/{case}_fixed_7118/{m}.npz') as z:
                assert np.max(abs(y[m][:,0]*.0005-z['disp']))<1.e-5
                assert np.array_equal(z['board_y'],b)
            assert abs(st['rmse']-q.rmse)<.003 and abs(st['cover']-q.cover)<.25 and abs(st['jerk500']-q.jerk500)<.1
    a=pd.read_csv('more/rows.csv');limits=json.load(open('more/limits.json'))
    assert len(a)==4576
    for st in panel('base',7200,limits):
        q=a[(a.case=='base')&(a.seed==7200)&(a.model==st['model'])].iloc[0]
        assert abs(st['rmse']-q.rmse)<.003 and abs(st['cover']-q.cover)<.25 and abs(st['jerk500']-q.jerk500)<.1
    print('PASS. Locked files, 18 representative runs, 11 additional ablations.')
if __name__=='__main__':check()
