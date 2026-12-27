from calibrate import *
import hashlib
PLAN=['b10','fixed','b08','b09','b11','b12','drift','adjust','noisy','delay','tuned']
TEST=range(1000,1064)
def trial(args):
    name,seed=args
    k=name if name in ('drift','adjust') else 'weave'
    jit=.4 if name=='noisy' else .2
    rows=[]
    w=json.loads(Path('results/lock.json').read_text())
    if name=='tuned':settings=json.loads(Path('results/tuned.json').read_text())
    else:settings=w.get(name,w['b10'])
    b,cam,pred=scenario(k,seed,jit)
    for m,val in settings.items():
        g,kp=val[:2];tune=val[2] if len(val)>2 else None
        out=Path(f'out/test/{seed}_{m}.npz') if name=='b10' else None
        row=run(k,seed,jit,m,g,kp,save=out,lag=int(name=='delay'),tune=tune)
        row['phase']=name
        if name=='b10':
            row['poserr']=rms(cam['pos']-b[::SUB])*1000
            row['disperr']=rms(pred[m][20:]-np.diff(b[::SUB])[19:])*1000
            if m=='BA':row['equiv_mm']=check_full(cam['U'])*cam['mm_per_px']
        rows.append(row)
    return rows
def choose(z):
    a=z[z.model!='Pos'].pivot(index='seed',columns='model',values=['cover','rmse','jerk'])
    ex=(((a-a.mean())/a.std())**2).sum(axis=1)
    ex.to_csv('results/representative.csv')
    return int(ex.idxmin())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
    Path('out/test').mkdir(parents=True,exist_ok=True)
    lock={f:sha(f) for f in ('arm.py','bench.py','sensor.py','calibrate.py','tune.py','protocol.md','heldout.py','results/lock.json','results/tuned.json')}
    Path('results/manifest.json').write_text(json.dumps(lock,indent=2))
    allrows=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name in PLAN:
            a=pd.DataFrame([r for chunk in pool.map(trial,[(name,s) for s in TEST]) for r in chunk])
            allrows.append(a)
            if name=='b10':
                chosen=choose(a)
                Path('results/example.txt').write_text(str(chosen))
                print('representative',chosen,flush=True)
                a.to_csv('results/main.csv',index=False)
            print(name,len(a),flush=True)
    df=pd.concat(allrows,ignore_index=True)
    assert len(df)==64*43 and not df.duplicated(['phase','seed','model']).any()
    df.to_csv('results/test.csv',index=False)
    assert all(sha(p)==h for p,h in lock.items())
    print('All done',len(df))
