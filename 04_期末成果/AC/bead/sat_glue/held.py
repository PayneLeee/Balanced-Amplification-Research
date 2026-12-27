from run import *
import json
def work(item):
    k,s,settings=item
    out=[]
    for m,row in settings.items():
        cache={}
        for mode,g in [('fixed',1.),('cap',row['kv']),('equal',row['kv_equal'])]:
            if mode=='equal' and not row['targetable']:continue
            if g not in cache:cache[g]=sim(k,s,m,g)
            out.append(dict(**cache[g],mode=mode,dev_cap=row['cap']))
    return out,scenario(k,s)[-1]
def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
    tic=perf_counter()
    lock=pd.read_csv('results/lock.csv')
    files=['sat.py','extract_flow.py','ring.c','run.py','held.py','results/lock.csv','../bench.py','../arm.py','../sensor.py','../../engineering/params.json','../../engineering/filters.py','prereg.md']
    checksum={p:hashfile(p) for p in files};Path('results/hash.json').write_text(json.dumps(checksum,indent=2))
    assert hashfile('ring.c')==hashfile('../../../tmp/ba_modes/experiment/ring.c')
    per=[];channels=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for k in KINDS:
            settings=lock[lock.case==k].set_index('model').to_dict('index')
            rows=[];ch=[]
            for x,y in pool.map(work,[(k,s,settings) for s in TEST]):
                rows.extend(x);ch.append(y)
            a=pd.DataFrame(rows);b=pd.DataFrame(ch)
            a.to_csv(f'results/{k}_runs.csv',index=False);b.to_csv(f'results/{k}_sensor.csv',index=False)
            per.append(a);channels.append(b)
            print(k,'elapsed',perf_counter()-tic,'cap%',b.cap_pct.mean(),flush=True)
            print(a.groupby(['mode','model'])[['rmse','cover','jerk500']].mean().unstack(0).round(3).to_string(),flush=True)
    t=pd.concat(per,ignore_index=True)
    assert not t.duplicated(['case','seed','model','mode']).any()
    assert t[['cover','rmse','jerk500','longest']].notna().all().all()
    assert np.all(t.groupby(['case','model','mode']).size()==32)
    t.to_csv('results/test.csv',index=False)
    z=pd.concat(channels,ignore_index=True);z.to_csv('results/sensor.csv',index=False)
    assert all(hashfile(p)==h for p,h in checksum.items())
    print('finished',len(t))
