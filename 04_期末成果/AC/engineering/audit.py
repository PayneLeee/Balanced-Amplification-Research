from summarize import *
from common7 import sha,GAIN,DIR
from filters import Filter
from paths_c import seeds
from itertools import product
def audit(task):
    prev=pd.read_csv(task+'_raw.csv').set_index('key').sort_index()
    source={k:sha(k)for k in ['verify.py','verify_env.py','common7.py','official_preview.py','filters.py','frontend.py','params.json','velocity_feedforward.py']}
    items=[];starts={};cmp=[];repeat=[]
    for key,r in prev.iterrows():
        path=Path('runs',key)
        items.append(score(path/'result.json'))
        result=json.loads((path/'result.json').read_text())
        assert source==result['source7b_sha256']
        assert r.kp==1.4 and (task!='T' or r.kv==4.2)
        with np.load(path/'trajectory.npz')as a:
            group=(r.profile,r.seed)
            if group not in starts:
                starts[group]={k:a[k][:30]for k in ('target','U','action','eef')}
            for name,x in starts[group].items():np.testing.assert_allclose(a[name][:30],x,atol=1e-8)
            if r.model not in ('BA','BA60'):continue
            model='Linear' if r.model=='BA' else 'Lin60'
            filter=Filter('Linear',.072 if r.model=='BA' else .06)
            ff=np.array([filter.step(o@DIR/4)for o in a['U']])
            delta=np.linalg.norm(ff-a['flow'],axis=1)
            rec=dict(task=task,seed=r.seed,profile=r.profile,kv=r.kv,model=r.model,replay_mean_px=delta.mean(),replay_max_px=delta.max())
            alt=path.parent/key.replace('-'+r.model,'-'+model)
            if alt.is_dir():
                with np.load(alt/'trajectory.npz')as b:
                    for field,unit in [('flow',1),('ff',1000),('eef',1000)]:
                        rec[field+'_diff']=np.linalg.norm(a[field]-b[field],axis=1).max()*unit
                rec['rmse_diff']=abs(r.rmse-prev.loc[alt.name,'rmse'])
            cmp.append(rec)
            if task=='T' and r.model=='BA60' and r.profile=='variable':
                old=Path('../supplement/runs')/f'C-{r.seed}-variable-common-BA'/'trajectory.npz'
                if old.exists():
                    with np.load(old)as b:repeat.append(np.abs(a['eef']-b['eef']).max())
    t=pd.DataFrame(items).set_index('key').sort_index()
    pd.testing.assert_frame_equal(t,prev,check_exact=False,atol=1e-8,rtol=1e-9)
    assert t.seed.nunique()==(8 if task=='D' else 12)
    if task!='D':assert sorted(t.seed.unique())==seeds
    assert len(t)=={'D':216,'T':264,'M':12*len(json.load(open('match.json'))) if Path('match.json').exists() else 0}[task]
    if task=='M':
        for m,v in json.load(open('match.json')).items():np.testing.assert_allclose(t[t.model==m].kv,v)
    d=pd.DataFrame(cmp)
    d.to_csv(task+'_equivalence.csv',index=False)
    print(task,len(t),'OK',len(starts),'warm starts. Old archive recheck',len(repeat),max(repeat,default=None))
    if len(d):print(d.groupby(['profile','model'])[['replay_max_px','flow_diff','ff_diff','eef_diff','rmse_diff']].max().to_string())
if __name__=='__main__':
    for t in ['D','T','M']:
        if Path(t+'_raw.csv').exists():audit(t)
