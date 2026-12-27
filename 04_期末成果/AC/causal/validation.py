from analysis import *
import hashlib
def independent(a):
    longest=cur=0
    for tipx,tipy,tipz,px,py,pz,f,n in a[100:]:
        if f>=.5 and n>=.8 and tipz>pz:cur+=1
        else:cur=0
        longest=max(longest,cur)
    return longest
def measure(file):
    raw=np.load(file);ref=np.load(D/'raw'/file.name)
    assert np.array_equal(ref['warm'],raw['warm'])
    seed=int(raw['seed']);rep=int(raw['rep'])
    rows=[]
    for src in [ref,raw]:
        for i,(key,rad) in enumerate(zip(src['code'],src['rad'])):
            if src is ref and (src['start'][i]!=100 or key not in ['BB','AA','KK','BD','BH','AH','KH']):continue
            a=src['a'][i];b=src['b'][i]
            assert np.isfinite(a).all() and not a[:100,6].any()
            goal=b[10:20,3:5]-[.10,0.]
            distances=np.linalg.norm(b[10:20,:2]-goal,axis=1)*1000
            maxsteps=independent(a)
            def gap(t):return ((a[t,:2]-a[t,3:5])@raw['axis'])*1000
            rows.append(dict(seed=seed,rep=rep,code=key,radius=rad,hit=int(maxsteps>=3),strict=int(maxsteps>=5),gap_0=gap(50),gap_turn=gap(60),gap_100=gap(100),track_rmse=np.sqrt(np.mean(distances**2)),dist_open=np.linalg.norm(a[100,:2]-a[100,3:5])*1000))
    return pd.DataFrame(rows)
def main():
    paths=sorted((D/'constant').glob('i??_?.npz'))
    assert len(paths)==84
    ds=pd.concat([measure(f) for f in paths],ignore_index=True)
    assert set(ds.rep)=={0,1} and set(ds.seed)==set(SEEDS) and len(ds)==84*2*13
    ds.to_csv(D/'constant_episodes.csv',index=False,float_format='%.9g')
    records=[]
    for radius,sub in ds.groupby('radius'):
        def table(k):return sub.pivot(index=['seed','rep'],columns='code',values=k)
        hit=table('hit');assert not hit.isna().any().any()
        for name in hit.columns:
            x=pair(hit,'BB',name)
            add={}
            for v in ['gap_0','gap_turn','gap_100','dist_open','track_rmse']:
                y=table(v)
                add[v]=y[name].mean()
                add[v+'_vs_BA']=(y[name]-y.BB).mean()
            records.append(dict(radius=radius,**x,**add))
    results=pd.DataFrame(records)
    results.to_csv(D/'constant_comparisons.csv',index=False,float_format='%.9g')
    print(results.pivot(index='right',columns='radius',values='right_hits'))
    print(results.query("radius==12")[['right','gap_0_vs_BA','gap_turn_vs_BA','gap_100_vs_BA','dist_open_vs_BA','track_rmse_vs_BA','diff_pp','lo','hi']].round(3).to_string(index=False))
    # Verify all registered attempts with an independent consecutive-step counter.
    episodes=pd.read_csv(D/'episodes.csv').set_index(['seed','rep','start','radius','code'])
    total=0
    for path in sorted((D/'raw').glob('i??_?.npz')):
        z=np.load(path)
        s,r=int(z['seed']),int(z['rep'])
        for aa,t,rad,code in zip(z['a'],z['start'],z['rad'],z['code']):
            n=independent(aa); assert episodes.loc[(s,r,t,rad,code),'hold_ms']==n*2
            total+=1
    assert total==14280
    print('Verified',total,'primary and diagnostic outcomes by counting again')
    for lock in ('locked.sha256','constant.sha256'):
        for line in (D/lock).read_text().splitlines():
            sha,p=line.split()
            fp=D/Path(p).name
            if not fp.exists():fp=D.parent/'engineering'/Path(p).name
            assert hashlib.sha256(fp.read_bytes()).hexdigest()==sha
    print('Source hashes verified')
if __name__=='__main__':main()
