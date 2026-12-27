from calibrate import *
import hashlib
from time import monotonic
TEST=list(range(8600,8664))
def grids():
    a=pd.read_csv('data/lock.csv')
    out=OrderedDict()
    for k in scenes:
        for m in NAMES:
            out.setdefault((k,'fixed'),{})[m]=(m,*common(m),1.)
    for (kind,rule),grp in a.groupby(['kind','rule']):
        d={u.model:(u.model,u.b,u.z,u.ceiling,u.gain) for u in grp.itertuples()}
        if rule in ['matched','tuned']:
            for key in ['BA8','BA512','Open','RingMean','Energy','BA4']:
                name={'BA4':'same4','Energy':'sameE','RingMean':'sameMean'}.get(key,key)
                d[name]=(key,*d['BA16'][1:])
        out[kind,rule]=d
    tune=out['index','tuned']
    for cap in (5.,7.5,10.,15.,20.):
        out['index',f'cap{cap:g}']={'BA16':('BA16',tune['BA16'][1],0.,cap,tune['BA16'][-1])}
    for k in ['half','x15','double','index90','index180','index360','balancedindex','const','grid_8_0.1','grid_32_0.1','grid_16_0.05','grid_16_0.2']:
        out[k,'transfer']={j:tune[j] for j in ['BA16','BA4','EMA','IIR2','VarGate','Clip','Energy','Rigid']}
    return out
def calc(seed,part):
    rows=[];cases=grids()
    for (k,rule),cfg in cases.items():
        if (part==0)!=((k,rule)==('index','tuned')):continue
        if part==1 and (rule=='transfer' or rule.startswith('cap')):continue
        if part==2 and not (rule=='transfer' or rule.startswith('cap')):continue
        d=get_scene(seed,k);c,a,l,o,p,v,sc=d;z=prep(d)
        pred={}
        for key,(m,b,w,lim,gain) in cfg.items():
            y,diag=est(z,m,b,w,lim)
            tip,force=simulate(c,a,p,y,gain)
            score1=score(c,tip)
            pred[key]=(y,tip)
            err=rms((tip-c)[500:-1])
            row=dict(seed=seed,kind=k,rule=rule,name=key,filter=m,timepar=b,damping_or_clip=w,cap=lim,gain=gain,scale=sc,maxforce=np.max(abs(force)),sat=np.mean(diag[20:-1,1]>0)*100,maxdrive=diag[20:-1,0].max(),satratio=100*diag[20:-1,1].mean()/(2*40*(512 if m=='BA512' else 8 if m=='BA8' else 16)),**score1)
            if part==0:
                assert np.max(abs(basis(.48*p+gain*y,p[0])-tip))<1.e-7
                np.savez_compressed(f'raw/{seed}_{key}.npz',t=t,center=c*.001,angle=a,local=l*.001,tip=tip*.001,tol=.002,obs=o*.001,pos=p*.001,disp=y*.001,force=force,counts=diag,kv=gain)
            rows.append(row)
        if 'BA512' in pred:
            for row in rows[-len(cfg):]:
                key=row['name']
                for ref in ['BA16','BA512','BA4']:
                    row['disp_vs_'+ref]=rms(pred[key][0][20:]-pred[ref][0][20:])
                    row['tip_vs_'+ref]=rms(pred[key][1][500:]-pred[ref][1][500:])
    return rows
def main():
    Path('raw').mkdir(exist_ok=True)
    manifest={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['data/lock.csv','plan.md','ring.c','ringstat.c','core.py','engine.py','banks.py','calibrate.py','run.py']}
    Path('data/manifest.json').write_text(json.dumps(manifest,indent=2))
    tm=monotonic()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for part in (0,1,2):
            jobs=[pool.submit(calc,s,part) for s in TEST]
            df=pd.DataFrame([r for j in jobs for r in j.result()])
            assert not df.duplicated(['seed','kind','rule','name']).any()
            assert np.isfinite(df[['jerk500','in2','rmse']]).all().all()
            df.to_csv('data/part%d.csv'%part,index=False)
            if not part:
                z=df[df.name.isin(['BA16','BA4','EMA','IIR2'])].pivot(index='seed',columns='name',values=['rmse','jerk500','in2'])
                ex=int((((z-z.mean())/z.std())**2).sum(axis=1).idxmin())
                Path('data/example.txt').write_text(str(ex));print('example',ex,flush=True)
                print(df.groupby('name')[['rmse','jerk500','in2','sat','tip_vs_BA16']].mean().round(5).to_string(),flush=True)
            print('part',part,len(df),monotonic()-tm,flush=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in manifest.items())
if __name__=='__main__':main()
