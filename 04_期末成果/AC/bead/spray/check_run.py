"""In a clean release, verify the locks and reproduce MuJoCo results for the two video parts."""
from confirm import confirm
from study import *
def eq(aa,bb,idx):
    cols=['rmse','ok20','track','radial','eff','jerk']
    x=aa.set_index(idx).sort_index()[cols]
    y=bb.set_index(idx).sort_index()[cols]
    assert x.index.equals(y.index)
    print('Checked', len(x),'rows. Maximum absolute differences', (x-y).abs().max().to_dict())
    np.testing.assert_allclose(x.values,y.values,rtol=1.e-6,atol=1.e-6)
if __name__=='__main__':
    assert json.load(open('results/frozen.json'))==froze()
    for file,h in json.load(open('results/confirm_sha.json')).items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==h
    r=pd.read_csv('results/replicate.csv')
    a=pd.concat([pd.read_csv(f) for f in Path('results').glob('trials_*.csv')])
    assert a.shape[0]==16512 and r.shape[0]==2496
    assert a.groupby(KEYS+['name']).seed.nunique().eq(64).all() and r.groupby(['pattern','name']).seed.nunique().eq(96).all()
    assert set(a.seed)==set(range(17500,17564)) and set(r.seed)==set(range(19200,19296))
    eq(pd.DataFrame(process((17527,'line',40,'image',[0,90]))),a.query('seed==17527 and mode=="line" and plugin=="image" and rpm==40'),KEYS+['name'])
    eq(pd.DataFrame(confirm(19253)),r[r.seed==19253],['pattern','name'])
    print('Verified all locks, trial counts, and two MuJoCo examples.')
