from recipes import *
import hashlib
from functools import lru_cache
from pathlib import Path
SEEDS=range(17500,17564)
MAINS=['BA16','EMA','BA4','LP']
FIXED=MAINS+['Encoder','Pos','Rigid','G_EMA','Open','Contour']
KEYS=['mode','rpm','plugin','az','rule']
@lru_cache(None)
def locked():
    a=pd.concat([pd.read_csv('results/'+q+'_lock.csv') for q in ['mark','recipe']])
    out={}
    for r in a.itertuples():
        k=(r.mode,r.rpm,r.plugin,int(r.az),r.factor)
        out.setdefault(k,{})[r.name]=dict(tau=r.b,z=r.z,gain=r.gain,cap=(r.gate if r.name=='Adaptive' else 10.),gate=(r.gate if r.name=='G_EMA' else 5.))
    for L in out.values():
        if 'BA16' in L:
            L.setdefault('Encoder',dict(gain=1.))
    # Extra candidate: allow cap 10 together with all alternate caps.
    for key,grp in a.groupby(['mode','rpm','plugin','az','factor']):
        pick=grp[grp.name.isin(['BA16','Adaptive'])].sort_values('loss').iloc[0]
        out[key]['Range']=out[key][pick['name']].copy()
    return out
def setting(k,r,pl,az,rule):
    best=locked()[k,r,pl,az,1.2]
    if rule=='fixed':
        return {m:(m,dict(gain=1.)) for m in FIXED}
    if rule in ('equal','tight','loose','free'):
        table=locked()[k,r,pl,az,dict(equal=1.2,tight=1.1,loose=1.5,free=100.)[rule]]
        keep=MAINS+['Encoder','Rigid','G_EMA','Pos','Contour','Range'] if rule=='equal' else MAINS
        return {m:('BA16' if m=='Range' else m,table[m]) for m in keep}
    if rule=='same':
        return {m:(m,best['BA16']) for m in ['BA16','BA4','Open','MeanSat','Energy','BA512']}
    raise ValueError(rule)
def scenes():
    return [('line',40,'image',[0,90]),('line',20,'image',[0,90]),('continuous',40,'image',[0,90]),('index',40,'image',[0,90]),('start',20,'image',[90]),('start',40,'image',[90]),('line',20,'sector',[90,0]),('line',40,'sector',[90]),('start',20,'sector',[90]),('start',40,'sector',[90])]
def primary(k,r,pl,az):
    return (k,r,pl,az) in [('line',40,'image',0),('line',20,'sector',90)]
def process(tup):
    seed,k,r,pl,azs=tup
    p=job(seed,k,r,pl)
    rows=[]
    ds=np.mean(np.linalg.norm(p.flow[24:-1].mean(1)-np.diff(p.pos,axis=0,prepend=p.pos[:1])[24:-1],axis=-1))
    for az in azs:
        p.aim=AIM*rot(np.deg2rad(az))
        cache={}
        for rule in (['fixed','equal','same','tight','loose','free'] if primary(k,r,pl,az) else ['fixed','equal']):
            dd=setting(k,r,pl,az,rule)
            if not primary(k,r,pl,az) and rule=='fixed':dd={m:dd[m] for m in MAINS}
            for name,(m,kw) in dd.items():
                key=m,tuple(kw.items())
                if key not in cache:
                    cache[key]=sim(p,m,**kw)
                x=cache[key].copy()
                x.update(name=name,mode=k,rpm=r,plugin=pl,az=az,rule=rule,offset=ds,**kw)
                for label,val in [('tau',.072 if m not in ['LP','EMA','G_EMA'] else 20. if m=='LP' else .29),('cap',10.),('gate',5.),('z',1.1 if m=='LP' else 0.)]:
                    x.setdefault(label,val)
                rows.append(x)
    return rows
def froze():
    files=['protocol.md','cell.py','sense.py','paint.py','network.py','tune.py','recipes.py','model.xml','ringstat.c','approx.c','optics/sensor.py','optics/sector/__init__.py','study.py','results/recipe_lock.csv','results/mark_lock.csv']
    return {p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}
def main():
    a=froze()
    Path('results/frozen.json').write_text(json.dumps(a,indent=2))
    tm=monotonic()
    with ProcessPoolExecutor(5) as pool:
        for k,r,pl,azs in sorted(scenes(),key=lambda z:not any(primary(*z[:3],az) for az in z[3])):
            tasks=[(s,k,r,pl,azs) for s in SEEDS]
            d=pd.DataFrame([row for rs in pool.map(process,tasks) for row in rs])
            assert not d.duplicated(KEYS+['name','seed']).any() and (d.groupby(KEYS+['name']).size()==64).all()
            assert np.isfinite(d.select_dtypes('number').values).all()
            d.to_csv('results/trials_%s_%d_%s.csv'%(k,r,pl),index=False)
            print(k,r,pl,len(d),round(monotonic()-tm,1),flush=True)
            print(d[d.rule.isin(['fixed','equal'])].groupby(['az','rule','name'])[['rmse','ok20','jerk','eff','track']].mean().round(3).to_string(),flush=True)
    assert froze()==a
if __name__=='__main__':main()
